# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run one simplified SC tree per CUDA thread block."""

from functools import lru_cache

from ._arrays import constant_table


_SSC_SOURCE = r"""
extern "C" __global__ void group7_polar_ssc(
    const signed char* input, const int* steps, int count, int size, unsigned char* output)
{
    extern __shared__ unsigned char scratch[];
    signed char* llr = reinterpret_cast<signed char*>(scratch);
    unsigned char* partial = scratch + 2 * size - 1;
    size_t word = static_cast<size_t>(blockIdx.x) * size;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        llr[size - 1 + i] = input[word + i];
    }
    __syncthreads();

    for (int step = 0; step < count; ++step) {
        int operation = steps[3 * step];
        int width = steps[3 * step + 1];
        int offset = steps[3 * step + 2];
        signed char* parent = llr + width - 1;
        int half = width / 2;
        if (operation < 2) {
            // A frozen node sends zero partial sums. A fully active node
            // sends the hard decisions on its soft inputs.
            for (int i = threadIdx.x; i < width; i += blockDim.x) {
                partial[offset + i] = operation == 1 && parent[i] <= 0;
            }
        } else {
            signed char* child = llr + half - 1;
            for (int i = threadIdx.x; i < half; i += blockDim.x) {
                int left = parent[i];
                int right = parent[i + half];
                if (operation == 2) {
                    // f: signed minimum magnitude.
                    int magnitude = min(abs(left), abs(right));
                    child[i] = (left < 0) != (right < 0) ? -magnitude : magnitude;
                } else if (operation == 3) {
                    // g: apply the decision, then add with srsRAN LLR saturation.
                    left = partial[offset + i] ? -left : left;
                    if (left == -right) {
                        child[i] = 0;
                    } else if (abs(left) == 127) {
                        child[i] = left;
                    } else if (abs(right) == 127) {
                        child[i] = right;
                    } else {
                        child[i] = min(120, max(-120, left + right));
                    }
                } else {
                    partial[offset + i] ^= partial[offset + half + i];
                }
            }
        }
        __syncthreads();
    }

    // The Polar transform is its own inverse. Convert the decisions on
    // the codeword to the decoder's allocated-bit order.
    for (int stride = size / 2; stride > 0; stride /= 2) {
        for (int i = threadIdx.x; i < size / 2; i += blockDim.x) {
            int index = 2 * stride * (i / stride) + i % stride;
            partial[index] ^= partial[index + stride];
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        output[word + i] = partial[i];
    }
}
"""


@lru_cache(maxsize=256)
def _steps(size, information):
    active = set(information)
    operations = []

    def visit(offset, width):
        count = sum(position in active for position in range(offset, offset + width))
        if count in (0, width):
            operations.append((int(count > 0), width, offset))
            return
        half = width // 2
        operations.append((2, width, offset))
        visit(offset, half)
        operations.append((3, width, offset))
        visit(offset + half, half)
        operations.append((4, width, offset))

    visit(0, size)
    return tuple(operations)


@lru_cache(maxsize=1)
def _kernel(xp):
    return xp.RawKernel(_SSC_SOURCE, "group7_polar_ssc")


def ssc_decode(values, information, xp):
    batch, size = values.shape
    output = xp.empty(values.shape, dtype=xp.uint8)
    if batch == 0:
        return output
    steps = constant_table(xp, _steps, size, tuple(sorted(information)), dtype=xp.int32)
    _kernel(xp)(
        (batch,), (64,),
        (xp.ascontiguousarray(values), steps, xp.int32(steps.shape[0]), xp.int32(size), output),
        shared_mem=3 * size - 1,
    )
    return output
