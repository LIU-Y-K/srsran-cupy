"""Array and quantized LLR conventions."""

from functools import lru_cache


def array_module(xp):
    if xp is None:
        from srsran_cupy.common import backend

        return backend.xp
    return xp


def rows(values, xp, dtype):
    array = xp.asarray(values, dtype=dtype)
    if array.ndim == 1:
        return array[None, :], True
    if array.ndim == 2:
        return array, False
    raise ValueError("Expected one word or a two-dimensional batch of words")


@lru_cache(maxsize=96)
def _device_table(xp, device, stream, build, args, dtype):
    # Keep the stream alive and reuse async uploads only on their originating stream.
    return xp.asarray(build(*args), dtype=dtype)


def constant_table(xp, build, *args, dtype):
    """Materialize a private read-only table, never a caller's data."""
    if xp.__name__ == "cupy":
        stream = xp.cuda.get_current_stream()
        # The per-thread default stream has the same handle in different threads.
        if stream != xp.cuda.Stream.ptds:
            return _device_table(xp, xp.cuda.runtime.getDevice(), stream, build, args, dtype)
    return xp.asarray(build(*args), dtype=dtype)


@lru_cache(maxsize=1)
def _xor_kernel(xp):
    return xp.ReductionKernel("T x", "T y", "x", "a ^ b", "y = a", "0", "group7_xor_reduce")


def xor_reduce(values, axis, xp):
    if xp.__name__ == "cupy":
        return _xor_kernel(xp)(values, axis=axis)
    return xp.bitwise_xor.reduce(values, axis=axis)


def llr_add(a, b, xp, promote=False):
    """srsRAN scalar saturated/promoting sum, including fixed bits."""
    a = a.astype(xp.int16, copy=False)
    b = b.astype(xp.int16, copy=False)
    total = a + b
    if promote:
        finite = xp.where(xp.abs(total) > 120, xp.where(total > 0, 127, -127), total)
    else:
        finite = xp.clip(total, -120, 120)
    return xp.where(
        a == -b, 0, xp.where(xp.abs(a) == 127, a, xp.where(xp.abs(b) == 127, b, finite))
    ).astype(xp.int8)
