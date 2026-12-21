"""5G NR Gold/pseudo-random sequence generation on NumPy and CuPy.

The recurrence and :math:`N_c=1600` warm-up follow 3GPP TS 38.211
section 5.2.1 and the srsRAN ``release_25_10`` implementation/test:

``tests/unittests/phy/upper/sequence_generators/pseudo_random_generator_test.cpp``

The functional API deliberately keeps CPU and GPU signatures identical.  A
scalar ``c_init`` returns a one-dimensional array; a one-dimensional seed
array returns a ``[batch, length]`` array.  This makes the short, serial LFSR
recurrence useful on a GPU by running independent sequences in parallel.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

import numpy as np


NC = 1600
MAX_C_INIT = (1 << 31) - 1
OutputKind = Literal["bits", "float", "complex"]


def _validate_length_offset(length: int, offset: int) -> tuple[int, int]:
    if isinstance(length, (bool, np.bool_)) or not isinstance(length, (int, np.integer)):
        raise TypeError("length must be an integer")
    if isinstance(offset, (bool, np.bool_)) or not isinstance(offset, (int, np.integer)):
        raise TypeError("offset must be an integer")
    length = int(length)
    offset = int(offset)
    if length < 0:
        raise ValueError("length must be non-negative")
    if offset < 0:
        raise ValueError("offset must be non-negative")
    return length, offset


def _cpu_seeds(c_init: Any) -> tuple[np.ndarray, bool]:
    raw = np.asarray(c_init)
    if raw.ndim > 1:
        raise ValueError("c_init must be a scalar or one-dimensional batch")
    scalar = raw.ndim == 0
    raw = raw.reshape(-1)
    if raw.size == 0:
        raise ValueError("c_init batch must not be empty")
    if not np.issubdtype(raw.dtype, np.integer):
        raise TypeError("c_init must contain integers")
    if np.any(raw < 0) or np.any(raw > MAX_C_INIT):
        raise ValueError(f"c_init must be in [0, {MAX_C_INIT}]")
    return raw.astype(np.uint32, copy=False), scalar


def _require_cupy():
    try:
        import cupy as cp
    except (ImportError, OSError) as exc:
        raise RuntimeError("CuPy is required for the GPU backend") from exc
    return cp


def _gpu_seeds(c_init: Any):
    cupy = _require_cupy()
    raw = cupy.asarray(c_init)
    if raw.ndim > 1:
        raise ValueError("c_init must be a scalar or one-dimensional batch")
    scalar = raw.ndim == 0
    raw = raw.reshape(-1)
    if raw.size == 0:
        raise ValueError("c_init batch must not be empty")
    if raw.dtype.kind not in "iu":
        raise TypeError("c_init must contain integers")
    # Validation intentionally synchronizes once.  Kernel timing should start
    # after this call when measuring compute-only latency.
    if bool(cupy.any(raw < 0).item()) or bool(cupy.any(raw > MAX_C_INIT).item()):
        raise ValueError(f"c_init must be in [0, {MAX_C_INIT}]")
    # RawKernel reads seeds[b] through a flat pointer without array strides.
    return cupy.ascontiguousarray(raw, dtype=cupy.uint32), scalar


def gold_bits_cpu(c_init: Any, length: int, offset: int = 0) -> np.ndarray:
    """Generate unpacked Gold bits with a NumPy CPU baseline.

    Args:
        c_init: TS 38.211 initialization value, or a one-dimensional batch.
        length: Number of output bits per sequence.
        offset: Number of sequence bits skipped after the ``NC`` warm-up.
    """

    length, offset = _validate_length_offset(length, offset)
    seeds, scalar = _cpu_seeds(c_init)
    batch = seeds.size
    out = np.empty((batch, length), dtype=np.uint8)
    if length == 0:
        return out[0] if scalar else out

    # Ring buffers contain x_i[n:n+31].  Updating slot n % 31 writes
    # x_i[n+31] without allocating O(batch * (NC+length)) scratch memory.
    x1 = np.zeros((batch, 31), dtype=np.uint8)
    x2 = np.empty((batch, 31), dtype=np.uint8)
    x1[:, 0] = 1
    bit_index = np.arange(31, dtype=np.uint32)
    x2[:] = ((seeds[:, None] >> bit_index[None, :]) & 1).astype(np.uint8)

    start = NC + offset
    stop = start + length
    for n in range(stop):
        slot = n % 31
        if n >= start:
            out[:, n - start] = x1[:, slot] ^ x2[:, slot]
        next_x1 = x1[:, (n + 3) % 31] ^ x1[:, slot]
        next_x2 = (
            x2[:, (n + 3) % 31]
            ^ x2[:, (n + 2) % 31]
            ^ x2[:, (n + 1) % 31]
            ^ x2[:, slot]
        )
        x1[:, slot] = next_x1
        x2[:, slot] = next_x2

    return out[0] if scalar else out


_GOLD_RAW_KERNEL = r"""
extern "C" __global__
void gold_bits_kernel(const unsigned int* seeds,
                      unsigned char* out,
                      const int batch,
                      const int length,
                      const int offset)
{
    const int b = blockDim.x * blockIdx.x + threadIdx.x;
    if (b >= batch) {
        return;
    }

    unsigned char x1[31];
    unsigned char x2[31];
    #pragma unroll
    for (int i = 0; i < 31; ++i) {
        x1[i] = 0;
        x2[i] = (seeds[b] >> i) & 1U;
    }
    x1[0] = 1;

    const int start = 1600 + offset;
    const int stop  = start + length;
    for (int n = 0; n < stop; ++n) {
        const int slot = n % 31;
        if (n >= start) {
            out[b * length + (n - start)] = x1[slot] ^ x2[slot];
        }

        const unsigned char next_x1 = x1[(n + 3) % 31] ^ x1[slot];
        const unsigned char next_x2 = x2[(n + 3) % 31] ^
                                      x2[(n + 2) % 31] ^
                                      x2[(n + 1) % 31] ^
                                      x2[slot];
        x1[slot] = next_x1;
        x2[slot] = next_x2;
    }
}
"""


@lru_cache(maxsize=1)
def _gold_kernel():
    cupy = _require_cupy()
    return cupy.RawKernel(_GOLD_RAW_KERNEL, "gold_bits_kernel")


def gold_bits_gpu(c_init: Any, length: int, offset: int = 0):
    """Generate unpacked Gold bits on the GPU using one thread per seed."""

    cupy = _require_cupy()
    length, offset = _validate_length_offset(length, offset)
    seeds, scalar = _gpu_seeds(c_init)
    batch = int(seeds.size)
    out = cupy.empty((batch, length), dtype=cupy.uint8)
    if length:
        threads = 128
        blocks = (batch + threads - 1) // threads
        _gold_kernel()(
            (blocks,),
            (threads,),
            (seeds, out, np.int32(batch), np.int32(length), np.int32(offset)),
        )
    return out[0] if scalar else out


def _validate_amplitude(amplitude: float) -> np.float32:
    amplitude = np.float32(amplitude)
    if not np.isfinite(amplitude):
        raise ValueError("amplitude must be finite")
    return amplitude


def gold_float_cpu(c_init: Any, length: int, offset: int = 0, amplitude: float = 1.0) -> np.ndarray:
    """Generate ``+amplitude`` for bit 0 and ``-amplitude`` for bit 1."""

    bits = gold_bits_cpu(c_init, length, offset)
    amp = _validate_amplitude(amplitude)
    return np.where(bits == 0, amp, -amp).astype(np.float32, copy=False)


def gold_float_gpu(c_init: Any, length: int, offset: int = 0, amplitude: float = 1.0):
    cupy = _require_cupy()
    bits = gold_bits_gpu(c_init, length, offset)
    amp = _validate_amplitude(amplitude)
    return cupy.where(bits == 0, amp, -amp).astype(cupy.float32, copy=False)


def gold_complex_cpu(c_init: Any, length: int, offset: int = 0, amplitude: float = 1.0) -> np.ndarray:
    """Generate interleaved complex samples ``(+/-a) + j(+/-a)``.

    ``length`` counts complex samples.  This matches the srsRAN complex
    overload, which fills a complex buffer through its interleaved float view.
    """

    length, offset = _validate_length_offset(length, offset)
    floats = gold_float_cpu(c_init, 2 * length, offset, amplitude)
    result = floats[..., 0::2] + 1j * floats[..., 1::2]
    return result.astype(np.complex64, copy=False)


def gold_complex_gpu(c_init: Any, length: int, offset: int = 0, amplitude: float = 1.0):
    cupy = _require_cupy()
    length, offset = _validate_length_offset(length, offset)
    floats = gold_float_gpu(c_init, 2 * length, offset, amplitude)
    return (floats[..., 0::2] + 1j * floats[..., 1::2]).astype(cupy.complex64, copy=False)


def gold_xor_cpu(data: Any, c_init: Any, offset: int = 0) -> np.ndarray:
    """XOR an unpacked bit array with the generated Gold sequence."""

    values = np.asarray(data)
    if values.ndim == 0:
        raise ValueError("data must have a bit dimension")
    if values.dtype.kind not in "biu":
        raise TypeError("data must contain integer or boolean bits")
    if np.any((values != 0) & (values != 1)):
        raise ValueError("data values must be 0 or 1")
    sequence = gold_bits_cpu(c_init, values.shape[-1], offset)
    return np.bitwise_xor(values.astype(np.uint8, copy=False), sequence)


def gold_xor_gpu(data: Any, c_init: Any, offset: int = 0):
    cupy = _require_cupy()
    values = cupy.asarray(data)
    if values.ndim == 0:
        raise ValueError("data must have a bit dimension")
    if values.dtype.kind not in "biu":
        raise TypeError("data must contain integer or boolean bits")
    if bool(cupy.any((values != 0) & (values != 1)).item()):
        raise ValueError("data values must be 0 or 1")
    sequence = gold_bits_gpu(c_init, values.shape[-1], offset)
    return cupy.bitwise_xor(values.astype(cupy.uint8, copy=False), sequence)


def gold_apply_llr_cpu(llr: Any, c_init: Any, offset: int = 0) -> np.ndarray:
    """Apply Gold bits to LLRs: keep for 0, change sign for 1."""

    values = np.asarray(llr)
    if values.ndim == 0 or values.dtype.kind not in "fi":
        raise TypeError("llr must be a floating-point or signed-integer array with a bit dimension")
    sequence = gold_bits_cpu(c_init, values.shape[-1], offset)
    return np.where(sequence == 0, values, -values).astype(values.dtype, copy=False)


def gold_apply_llr_gpu(llr: Any, c_init: Any, offset: int = 0):
    cupy = _require_cupy()
    values = cupy.asarray(llr)
    if values.ndim == 0 or values.dtype.kind not in "fi":
        raise TypeError("llr must be a floating-point or signed-integer array with a bit dimension")
    sequence = gold_bits_gpu(c_init, values.shape[-1], offset)
    return cupy.where(sequence == 0, values, -values).astype(values.dtype, copy=False)


def gold_generate_cpu(
    c_init: Any,
    length: int,
    offset: int = 0,
    output: OutputKind = "bits",
    amplitude: float = 1.0,
) -> np.ndarray:
    """Unified CPU entry point used by integration code."""

    if output == "bits":
        return gold_bits_cpu(c_init, length, offset)
    if output == "float":
        return gold_float_cpu(c_init, length, offset, amplitude)
    if output == "complex":
        return gold_complex_cpu(c_init, length, offset, amplitude)
    raise ValueError("output must be 'bits', 'float', or 'complex'")


def gold_generate_gpu(
    c_init: Any,
    length: int,
    offset: int = 0,
    output: OutputKind = "bits",
    amplitude: float = 1.0,
):
    """Unified GPU entry point used by integration code."""

    if output == "bits":
        return gold_bits_gpu(c_init, length, offset)
    if output == "float":
        return gold_float_gpu(c_init, length, offset, amplitude)
    if output == "complex":
        return gold_complex_gpu(c_init, length, offset, amplitude)
    raise ValueError("output must be 'bits', 'float', or 'complex'")


__all__ = [
    "NC",
    "MAX_C_INIT",
    "gold_bits_cpu",
    "gold_bits_gpu",
    "gold_float_cpu",
    "gold_float_gpu",
    "gold_complex_cpu",
    "gold_complex_gpu",
    "gold_xor_cpu",
    "gold_xor_gpu",
    "gold_apply_llr_cpu",
    "gold_apply_llr_gpu",
    "gold_generate_cpu",
    "gold_generate_gpu",
]
