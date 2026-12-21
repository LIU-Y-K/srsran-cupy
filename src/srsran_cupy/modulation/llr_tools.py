from __future__ import annotations

from srsran_cupy.common.backend import xp

from .bit_tools import bit_pack
from .types import HardDecisionResult, LlrSpec


def quantize_llr(values: xp.ndarray, range_limit: float, spec: LlrSpec = LlrSpec()) -> xp.ndarray:
    if not (range_limit > 0.0):
        raise ValueError(f"range_limit must be positive, got {range_limit}")
    arr = xp.asarray(values, dtype=xp.float32)
    range_f = xp.float32(range_limit)
    llr_max_f = xp.float32(spec.max_finite)
    clipped = xp.clip(arr, -range_f, range_f).astype(xp.float32)
    scaled = ((clipped / range_f).astype(xp.float32) * llr_max_f).astype(xp.float32)
    abs_scaled = xp.abs(scaled)
    floor_abs = xp.floor(abs_scaled)
    rounded_abs = floor_abs + ((abs_scaled - floor_abs) >= xp.float32(0.5)).astype(xp.float32)
    rounded = xp.where(scaled < xp.float32(0.0), -rounded_abs, rounded_abs)
    safe = xp.where(xp.isnan(arr) | xp.isnan(rounded), xp.float32(0.0), rounded)
    bounded = xp.clip(safe, xp.float32(spec.min_finite), llr_max_f)
    return bounded.astype(xp.int8)


def hard_decision(soft_bits: xp.ndarray, packed: bool = False, offset: int = 0) -> HardDecisionResult:
    arr = xp.asarray(soft_bits).ravel()
    length_bits = int(arr.size)
    has_no_zeros = bool(xp.all(arr != 0).item()) if length_bits > 0 else True
    unpacked = (arr <= 0).astype(xp.uint8)
    bits = bit_pack(unpacked, offset=offset) if packed else unpacked
    return HardDecisionResult(bits=bits, length_bits=length_bits, has_no_zeros=has_no_zeros)


def llr_sum(lhs: xp.ndarray, rhs: xp.ndarray, spec: LlrSpec = LlrSpec()) -> xp.ndarray:
    a, b = xp.broadcast_arrays(xp.asarray(lhs, dtype=xp.int16), xp.asarray(rhs, dtype=xp.int16))
    is_a_inf = (a > spec.max_finite) | (a < spec.min_finite)
    is_b_inf = (b > spec.max_finite) | (b < spec.min_finite)
    finite_sum = xp.clip(a + b, spec.min_finite, spec.max_finite)
    res = xp.where(is_b_inf, b, finite_sum)
    res = xp.where(is_a_inf, a, res)
    res = xp.where(a == -b, xp.int16(0), res)
    return res.astype(xp.int8)


def llr_promotion_sum(lhs: xp.ndarray, rhs: xp.ndarray, spec: LlrSpec = LlrSpec()) -> xp.ndarray:
    a, b = xp.broadcast_arrays(xp.asarray(lhs, dtype=xp.int16), xp.asarray(rhs, dtype=xp.int16))
    is_a_inf = (a > spec.max_finite) | (a < spec.min_finite)
    is_b_inf = (b > spec.max_finite) | (b < spec.min_finite)
    raw_sum = a + b
    promoted = xp.where(
        raw_sum > spec.max_finite,
        xp.int16(spec.infinity),
        xp.where(raw_sum < spec.min_finite, xp.int16(spec.neg_infinity), raw_sum),
    )
    res = xp.where(is_b_inf, b, promoted)
    res = xp.where(is_a_inf, a, res)
    res = xp.where(a == -b, xp.int16(0), res)
    return res.astype(xp.int8)


def llr_clamp(values: xp.ndarray, low: int, high: int) -> xp.ndarray:
    if low > high:
        raise ValueError(f"low ({low}) must be <= high ({high})")
    arr = xp.asarray(values, dtype=xp.int8)
    return xp.clip(arr, xp.int8(low), xp.int8(high)).astype(xp.int8)


def llr_soft_xor(lhs: xp.ndarray, rhs: xp.ndarray) -> xp.ndarray:
    a, b = xp.broadcast_arrays(xp.asarray(lhs, dtype=xp.int16), xp.asarray(rhs, dtype=xp.int16))
    magnitude = xp.minimum(xp.minimum(xp.abs(a), xp.abs(b)), xp.int16(127))
    res = xp.where((a * b) < 0, -magnitude, magnitude)
    return res.astype(xp.int8)


def llr_norm_squared(values: xp.ndarray) -> int:
    arr = xp.asarray(values, dtype=xp.int64).ravel()
    if int(arr.size) == 0:
        return 0
    return int(xp.sum(arr * arr, dtype=xp.int64).item())


def llr_dot_prod_sign(lhs: xp.ndarray, rhs: xp.ndarray) -> int:
    a = xp.asarray(lhs, dtype=xp.int64).ravel()
    b = xp.asarray(rhs, dtype=xp.int64).ravel()
    if int(a.size) != int(b.size):
        raise ValueError(f"Mismatched lengths: {a.size} vs {b.size}")
    if int(a.size) == 0:
        return 0
    signs = xp.where(b >= 0, xp.int64(1), xp.int64(-1))
    return int(xp.sum(a * signs, dtype=xp.int64).item())
