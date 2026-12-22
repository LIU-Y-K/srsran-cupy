# -*- coding: utf-8 -*-
"""
srsRAN release_25_10 MIMO Precoding Constants & Precision Utilities (NumPy / CuPy).

Reference C++ sources (srsRAN_Project release_25_10, AGPL-3.0-or-later):
- include/srsran/ran/precoding/precoding_constants.h
- include/srsran/ran/resource_block.h
- include/srsran/phy/constants.h
- include/srsran/adt/bf16.h
- include/srsran/adt/complex.h
"""

from typing import Any

from srsran_cupy.common.backend import GPU, xp

# 3GPP TS 38.211 / TS 38.331 & srsRAN resource_block.h / phy/constants.h
MAX_NOF_PRBS = 275
NRE = 12
NOF_SUBCARRIERS_PER_RB = 12

# srsRAN precoding_constants.h
MIN_PRG_SIZE = 4
MAX_NOF_PRG = (MAX_NOF_PRBS + MIN_PRG_SIZE - 1) // MIN_PRG_SIZE  # divide_ceil(275, 4) = 69
MAX_NOF_LAYERS = 4
MAX_NOF_PORTS = 4


def divide_ceil(numerator: int, denominator: int) -> int:
    """Integer ceiling division matching srsran::divide_ceil."""
    if denominator <= 0:
        raise ValueError("denominator must be positive, got {}".format(denominator))
    return (numerator + denominator - 1) // denominator


def float32_to_bf16(values: Any) -> Any:
    """Round float32 tensor to bfloat16 (half-to-nearest-even) and expand back to float32.

    Matches srsran::to_bf16(float) + srsran::to_float(bf16_t) in include/srsran/adt/bf16.h:
    - 1 sign bit, 8 exponent bits, 7 mantissa bits
    - Round to nearest even: u32 += 0x7fff + ((u32 >> 16) & 1), then truncate lower 16 bits.
    - Non-finite values (Inf/NaN) preserve their upper 16-bit representation safely.
    """
    f32 = xp.ascontiguousarray(values, dtype=xp.float32)
    if f32.size == 0:
        return f32.copy()

    if GPU:
        from ._gpu_kernels import float32_to_bf16_fused_gpu

        return float32_to_bf16_fused_gpu(f32)

    u32 = f32.view(xp.uint32)
    is_nonfinite = (u32 & xp.uint32(0x7F800000)) == xp.uint32(0x7F800000)
    bias = xp.uint32(0x7FFF) + ((u32 >> xp.uint32(16)) & xp.uint32(1))
    rounded = (u32 + bias) & xp.uint32(0xFFFF0000)
    nonfinite_out = xp.where(
        (u32 & xp.uint32(0x007FFFFF)) != xp.uint32(0),
        u32,
        u32 & xp.uint32(0xFFFF0000),
    )
    out_u32 = xp.where(is_nonfinite, nonfinite_out, rounded)
    return out_u32.view(xp.float32).reshape(f32.shape)


def complex64_to_cbf16(values: Any) -> Any:
    """Quantize a complex64 tensor to srsRAN cbf16_t precision (returned as complex64).

    Matches srsran::to_cbf16(cf_t) + srsran::to_cf(cbf16_t) in include/srsran/adt/complex.h.
    """
    c64 = xp.ascontiguousarray(values, dtype=xp.complex64)
    if c64.size == 0:
        return c64.copy()
    orig_shape = c64.shape
    f32_view = c64.view(xp.float32)
    q_f32 = float32_to_bf16(f32_view)
    return q_f32.view(xp.complex64).reshape(orig_shape)


def pack_complex64_to_cbf16_u16(values: Any) -> Any:
    """Pack complex64 tensor into raw uint16 pairs (..., 2) matching cbf16_t storage layout."""
    c64 = xp.ascontiguousarray(values, dtype=xp.complex64)
    orig_shape = c64.shape
    q_f32 = float32_to_bf16(c64.view(xp.float32))
    u16_hi = (q_f32.view(xp.uint32) >> xp.uint32(16)).astype(xp.uint16)
    return u16_hi.reshape(orig_shape + (2,))


def unpack_cbf16_u16_to_complex64(packed: Any) -> Any:
    """Unpack raw uint16 pairs (..., 2) cbf16_t storage back to complex64 tensor."""
    arr = xp.ascontiguousarray(packed, dtype=xp.uint16)
    if arr.ndim < 1 or arr.shape[-1] != 2:
        raise ValueError("Expected trailing dimension of size 2 for packed cbf16, got {}".format(arr.shape))
    u32 = arr.astype(xp.uint32) << xp.uint32(16)
    return u32.view(xp.float32).reshape(-1).view(xp.complex64).reshape(arr.shape[:-1])


def ci8_to_complex64(values: Any) -> Any:
    """Convert ci8_t representation (int8 pairs shape (..., 2) or complex array) to complex64.

    Matches srsran::to_cf(ci8_t) in include/srsran/adt/complex.h.
    """
    arr = xp.asarray(values)
    if arr.dtype == xp.int8:
        if arr.ndim < 1 or arr.shape[-1] != 2:
            raise ValueError("int8 ci8 array must have shape (..., 2), got {}".format(arr.shape))
        out = arr.astype(xp.float32)
        return (out[..., 0] + xp.complex64(1j) * out[..., 1]).astype(xp.complex64)
    return arr.astype(xp.complex64, copy=False)


# Backward-compatible aliases
float32_to_bf16_gpu = float32_to_bf16
complex64_to_cbf16_gpu = complex64_to_cbf16
pack_complex64_to_cbf16_u16_gpu = pack_complex64_to_cbf16_u16
unpack_cbf16_u16_to_complex64_gpu = unpack_cbf16_u16_to_complex64
ci8_to_complex64_gpu = ci8_to_complex64

__all__ = [
    "MAX_NOF_PRBS",
    "NRE",
    "NOF_SUBCARRIERS_PER_RB",
    "MIN_PRG_SIZE",
    "MAX_NOF_PRG",
    "MAX_NOF_LAYERS",
    "MAX_NOF_PORTS",
    "divide_ceil",
    "float32_to_bf16",
    "complex64_to_cbf16",
    "pack_complex64_to_cbf16_u16",
    "unpack_cbf16_u16_to_complex64",
    "ci8_to_complex64",
    "float32_to_bf16_gpu",
    "complex64_to_cbf16_gpu",
    "pack_complex64_to_cbf16_u16_gpu",
    "unpack_cbf16_u16_to_complex64_gpu",
    "ci8_to_complex64_gpu",
]
