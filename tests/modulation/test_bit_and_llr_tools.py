from __future__ import annotations

import numpy as np
import pytest

from srsran_cupy.common.backend import to_host
from srsran_cupy.common.backend import xp as cp

from srsran_cupy.modulation import (
    BitBuffer,
    LlrSpec,
    ModulationScheme,
    bit_pack,
    bit_unpack,
    bits_to_uint,
    copy_offset,
    hard_decision,
    llr_clamp,
    llr_dot_prod_sign,
    llr_norm_squared,
    llr_promotion_sum,
    llr_soft_xor,
    llr_sum,
    quantize_llr,
    uint_to_bits,
)


def pack_msb_reference(bits: np.ndarray, offset: int = 0) -> np.ndarray:
    n_bits = int(bits.size)
    total_bits = offset + n_bits
    n_bytes = (total_bits + 7) // 8
    out = np.zeros(n_bytes, dtype=np.uint8)
    for idx in range(n_bits):
        if int(bits[idx]) & 1:
            pos = offset + idx
            out[pos // 8] |= np.uint8(1 << (7 - (pos % 8)))
    return out


def unpack_msb_reference(packed: np.ndarray, length_bits: int, offset: int = 0) -> np.ndarray:
    out = np.zeros(length_bits, dtype=np.uint8)
    for idx in range(length_bits):
        pos = offset + idx
        out[idx] = (int(packed[pos // 8]) >> (7 - (pos % 8))) & 1
    return out


def llr_sum_scalar_reference(lhs: int, rhs: int, spec: LlrSpec) -> int:
    pos_inf = spec.infinity
    neg_inf = spec.neg_infinity
    if lhs == pos_inf:
        return 0 if rhs == neg_inf else pos_inf
    if lhs == neg_inf:
        return 0 if rhs == pos_inf else neg_inf
    if rhs == pos_inf:
        return pos_inf
    if rhs == neg_inf:
        return neg_inf
    total = lhs + rhs
    if total > spec.max_finite:
        return spec.max_finite
    if total < spec.min_finite:
        return spec.min_finite
    return total


def llr_promotion_sum_scalar_reference(lhs: int, rhs: int, spec: LlrSpec) -> int:
    pos_inf = spec.infinity
    neg_inf = spec.neg_infinity
    if lhs == pos_inf:
        return 0 if rhs == neg_inf else pos_inf
    if lhs == neg_inf:
        return 0 if rhs == pos_inf else neg_inf
    if rhs == pos_inf:
        return pos_inf
    if rhs == neg_inf:
        return neg_inf
    total = lhs + rhs
    if total > spec.max_finite:
        return pos_inf
    if total < spec.min_finite:
        return neg_inf
    return total


def test_bit_pack_and_unpack_msb_first_known_patterns() -> None:
    msb_bit = cp.asarray([1, 0, 0, 0, 0, 0, 0, 0], dtype=cp.uint8)
    assert to_host(bit_pack(msb_bit)).tolist() == [0x80]

    lsb_bit = cp.asarray([0, 0, 0, 0, 0, 0, 0, 1], dtype=cp.uint8)
    assert to_host(bit_pack(lsb_bit)).tolist() == [0x01]

    mixed = cp.asarray([1, 0, 1, 1, 0, 1, 0, 0], dtype=cp.uint8)
    assert to_host(bit_pack(mixed)).tolist() == [0xB4]
    assert to_host(bit_unpack(cp.asarray([0xB4], dtype=cp.uint8), 8)).tolist() == [
        1,
        0,
        1,
        1,
        0,
        1,
        0,
        0,
    ]

    short_bits = cp.asarray([1, 0, 1], dtype=cp.uint8)
    packed_short = to_host(bit_pack(short_bits))
    assert packed_short.tolist() == [0xA0]
    assert int(packed_short[0] & 0x1F) == 0


@pytest.mark.parametrize("offset", list(range(16)))
@pytest.mark.parametrize("length_bits", [0, 1, 3, 7, 8, 9, 13, 63, 255, 1003])
def test_bit_pack_unpack_roundtrip_offsets_and_lengths(offset: int, length_bits: int) -> None:
    rng = np.random.default_rng(offset * 10000 + length_bits + 17)
    bits_cpu = rng.integers(0, 2, size=length_bits, dtype=np.uint8)
    bits_gpu = cp.asarray(bits_cpu)

    packed_gpu = bit_pack(bits_gpu, offset=offset)
    expected_packed = pack_msb_reference(bits_cpu, offset=offset)
    assert np.array_equal(to_host(packed_gpu), expected_packed)

    unpacked_gpu = bit_unpack(packed_gpu, length_bits=length_bits, offset=offset)
    assert unpacked_gpu.dtype == cp.uint8
    assert np.array_equal(to_host(unpacked_gpu), bits_cpu)

    if length_bits > 0:
        dirty_packed = expected_packed.copy()
        rem = (offset + length_bits) % 8
        if rem != 0:
            dirty_packed[-1] |= np.uint8((1 << (8 - rem)) - 1)
        unpacked_dirty = bit_unpack(cp.asarray(dirty_packed), length_bits=length_bits, offset=offset)
        assert np.array_equal(to_host(unpacked_dirty), bits_cpu)


@pytest.mark.parametrize("group_size", [1, 2, 4, 6, 8, 12, 16, 24, 31, 32])
def test_bits_to_uint_and_uint_to_bits_msb_first(group_size: int) -> None:
    rng = np.random.default_rng(100 + group_size)
    num_groups = 73
    bits_cpu = rng.integers(0, 2, size=num_groups * group_size, dtype=np.uint8)
    bits_gpu = cp.asarray(bits_cpu)

    uints_gpu = bits_to_uint(bits_gpu, group_size)
    uints_cpu = to_host(uints_gpu)

    expected = np.zeros(num_groups, dtype=np.uint32)
    for g_idx in range(num_groups):
        val = 0
        base = g_idx * group_size
        for bit_pos in range(group_size):
            val = (val << 1) | int(bits_cpu[base + bit_pos])
        expected[g_idx] = val

    assert np.array_equal(uints_cpu.astype(np.uint32), expected)

    roundtrip = uint_to_bits(uints_gpu, group_size)
    assert roundtrip.dtype == cp.uint8
    assert np.array_equal(to_host(roundtrip), bits_cpu)


def test_bits_to_uint_empty_and_invalid_inputs() -> None:
    empty_bits = cp.empty(0, dtype=cp.uint8)
    assert bits_to_uint(empty_bits, 4).size == 0
    assert uint_to_bits(cp.empty(0, dtype=cp.uint32), 4).size == 0

    with pytest.raises(ValueError):
        bits_to_uint(cp.zeros(5, dtype=cp.uint8), 4)
    with pytest.raises(ValueError):
        bits_to_uint(cp.zeros(4, dtype=cp.uint8), 0)
    with pytest.raises(ValueError):
        bits_to_uint(cp.zeros(33, dtype=cp.uint8), 33)


@pytest.mark.parametrize("src_offset", [0, 1, 3, 7, 8, 11, 15])
@pytest.mark.parametrize("dst_offset", [0, 1, 2, 5, 8, 9, 14])
@pytest.mark.parametrize("nof_bits", [0, 1, 3, 7, 8, 9, 13, 63, 129])
def test_copy_offset_preserves_surrounding_bits(
    src_offset: int,
    dst_offset: int,
    nof_bits: int,
) -> None:
    rng = np.random.default_rng(src_offset * 1000 + dst_offset * 100 + nof_bits + 7)
    src_total_bytes = (src_offset + nof_bits + 23) // 8
    dst_total_bytes = (dst_offset + nof_bits + 23) // 8

    src_cpu = rng.integers(0, 256, size=src_total_bytes, dtype=np.uint8)
    dst_init_cpu = rng.integers(0, 256, size=dst_total_bytes, dtype=np.uint8)

    dst_gpu = cp.asarray(dst_init_cpu.copy())
    returned = copy_offset(dst_gpu, dst_offset, cp.asarray(src_cpu), src_offset, nof_bits)
    assert returned is dst_gpu

    dst_after_bits = unpack_msb_reference(to_host(dst_gpu), dst_total_bytes * 8, 0)
    dst_before_bits = unpack_msb_reference(dst_init_cpu, dst_total_bytes * 8, 0)
    src_bits = unpack_msb_reference(src_cpu, src_total_bytes * 8, 0)

    expected_bits = dst_before_bits.copy()
    if nof_bits > 0:
        expected_bits[dst_offset : dst_offset + nof_bits] = src_bits[
            src_offset : src_offset + nof_bits
        ]
    assert np.array_equal(dst_after_bits, expected_bits)


def test_bit_buffer_lifecycle_slice_extract_insert_equals_and_tail_masking() -> None:
    rng = np.random.default_rng(2026)
    length_bits = 131
    raw_bits = rng.integers(0, 2, size=length_bits, dtype=np.uint8)

    buf = BitBuffer.from_unpacked(cp.asarray(raw_bits))
    assert buf.length_bits == length_bits
    assert buf.bit_offset == 0
    assert np.array_equal(to_host(buf.to_unpacked()), raw_bits)

    aligned = buf.to_packed_aligned()
    expected_packed = pack_msb_reference(raw_bits, offset=0)
    assert np.array_equal(to_host(aligned), expected_packed)
    assert int(to_host(aligned)[-1] & ((1 << (8 - (length_bits % 8))) - 1)) == 0

    dirty_bytes = expected_packed.copy()
    dirty_bytes[-1] |= np.uint8((1 << (8 - (length_bits % 8))) - 1)
    dirty_buf = BitBuffer.from_bytes(dirty_bytes, length_bits=length_bits)
    assert buf.equals(dirty_buf)
    assert int(to_host(dirty_buf.to_packed_aligned())[-1] & 0x1F) == 0

    sliced = buf.slice(5, 77)
    assert sliced.length_bits == 77
    assert np.array_equal(to_host(sliced.to_unpacked()), raw_bits[5:82])

    nested = sliced.slice(6, 35)
    assert np.array_equal(to_host(nested.to_unpacked()), raw_bits[11:46])
    fresh_nested = BitBuffer.from_unpacked(cp.asarray(raw_bits[11:46]))
    assert nested.equals(fresh_nested)

    for start, width in [(0, 1), (3, 5), (7, 8), (11, 13), (25, 24), (40, 31)]:
        extracted = buf.extract(start, width)
        expected_val = 0
        for bit_idx in range(width):
            expected_val = (expected_val << 1) | int(raw_bits[start + bit_idx])
        assert extracted == expected_val

    original_snapshot = BitBuffer.from_unpacked(cp.asarray(raw_bits))
    new_val = original_snapshot.extract(9, 10) ^ 0x2A5
    updated = buf.insert(new_val, 9, 10)
    expected_after_insert = raw_bits.copy()
    for bit_idx in range(10):
        expected_after_insert[9 + bit_idx] = (new_val >> (9 - bit_idx)) & 1
    assert np.array_equal(to_host(updated.to_unpacked()), expected_after_insert)
    assert updated.extract(9, 10) == new_val
    assert not updated.equals(original_snapshot)

    zeros_buf = BitBuffer.zeros(19)
    ones_buf = BitBuffer.ones(19)
    assert np.all(to_host(zeros_buf.to_unpacked()) == 0)
    assert np.all(to_host(ones_buf.to_unpacked()) == 1)
    assert int(to_host(ones_buf.to_packed_aligned())[-1] & 0x1F) == 0
    assert not zeros_buf.equals(ones_buf)


def test_llr_spec_and_quantize_llr() -> None:
    spec = LlrSpec()
    assert spec.max_finite == 120
    assert spec.min_finite == -120
    assert spec.infinity == 127
    assert spec.neg_infinity == -127
    assert spec.range_limit_for(ModulationScheme.BPSK) == 24.0
    assert spec.range_limit_for(ModulationScheme.PI_2_BPSK) == 24.0
    assert spec.range_limit_for(ModulationScheme.QPSK) == 24.0
    assert spec.range_limit_for(ModulationScheme.QAM16) == 20.0
    assert spec.range_limit_for(ModulationScheme.QAM64) == 20.0
    assert spec.range_limit_for(ModulationScheme.QAM256) == 20.0

    values = cp.asarray(
        [-100.0, -24.0, -12.0, -0.1, 0.0, 0.1, 12.0, 24.0, 100.0, np.nan, np.inf, -np.inf],
        dtype=cp.float32,
    )
    quantized = quantize_llr(values, range_limit=24.0)
    assert quantized.dtype == cp.int8
    q_cpu = to_host(quantized)
    assert q_cpu.tolist() == [-120, -120, -60, -1, 0, 1, 60, 120, 120, 0, 120, -120]

    values_qam = cp.asarray([-25.0, -20.0, -10.0, 0.0, 10.0, 20.0, 25.0], dtype=cp.float32)
    q_qam = to_host(quantize_llr(values_qam, range_limit=20.0))
    assert q_qam.tolist() == [-120, -120, -60, 0, 60, 120, 120]


def test_hard_decision_exact_srsran_semantics() -> None:
    edge_llrs = cp.asarray([-127, -120, -1, 0, 1, 120, 127], dtype=cp.int8)
    res_unpacked = hard_decision(edge_llrs, packed=False)
    assert res_unpacked.length_bits == 7
    assert res_unpacked.has_no_zeros is False
    assert to_host(res_unpacked.bits).tolist() == [1, 1, 1, 1, 0, 0, 0]

    no_zero_llrs = cp.asarray([-127, -1, 1, 127], dtype=cp.int8)
    res_no_zero = hard_decision(no_zero_llrs, packed=False)
    assert res_no_zero.has_no_zeros is True
    assert to_host(res_no_zero.bits).tolist() == [1, 1, 0, 0]

    rng = np.random.default_rng(1234)
    for rep in range(25):
        soft_cpu = rng.integers(-120, 121, size=1000, dtype=np.int8)
        soft_gpu = cp.asarray(soft_cpu)
        expected_bits = (soft_cpu <= 0).astype(np.uint8)
        expected_no_zeros = bool(np.all(soft_cpu != 0))

        unpacked_res = hard_decision(soft_gpu, packed=False)
        assert unpacked_res.length_bits == 1000
        assert unpacked_res.has_no_zeros is expected_no_zeros
        assert np.array_equal(to_host(unpacked_res.bits), expected_bits)

        offset = rep % 8
        packed_res = hard_decision(soft_gpu, packed=True, offset=offset)
        assert packed_res.length_bits == 1000
        assert packed_res.has_no_zeros is expected_no_zeros
        unpacked_from_packed = bit_unpack(packed_res.bits, length_bits=1000, offset=offset)
        assert np.array_equal(to_host(unpacked_from_packed), expected_bits)


def test_llr_sum_and_promotion_sum_srsran_rules() -> None:
    spec = LlrSpec()
    lhs_cases = cp.asarray([0, 2, 2, -100, 127, 0, 127, -127, -127, 127, 60, -120], dtype=cp.int8)
    rhs_cases = cp.asarray([2, -2, 119, -100, -2, 127, -127, 127, 50, 127, 60, -1], dtype=cp.int8)

    sum_out = to_host(llr_sum(lhs_cases, rhs_cases))
    expected_sum = [
        llr_sum_scalar_reference(int(a), int(b), spec)
        for a, b in zip(to_host(lhs_cases), to_host(rhs_cases))
    ]
    assert sum_out.tolist() == expected_sum

    promo_out = to_host(llr_promotion_sum(lhs_cases, rhs_cases))
    expected_promo = [
        llr_promotion_sum_scalar_reference(int(a), int(b), spec)
        for a, b in zip(to_host(lhs_cases), to_host(rhs_cases))
    ]
    assert promo_out.tolist() == expected_promo
    assert promo_out[2] == 127
    assert promo_out[3] == -127
    assert promo_out[6] == 0
    assert promo_out[10] == 120
    assert promo_out[11] == -127

    rng = np.random.default_rng(777)
    x_cpu = rng.integers(-120, 121, size=1234, dtype=np.int8)
    y_cpu = rng.integers(-120, 121, size=1234, dtype=np.int8)
    x_cpu[0] = 127
    y_cpu[0] = -127
    x_cpu[1] = -127
    y_cpu[1] = 120
    x_cpu[2] = 120
    y_cpu[2] = 120

    vec_sum = to_host(llr_sum(cp.asarray(x_cpu), cp.asarray(y_cpu)))
    expected_vec_sum = np.asarray(
        [llr_sum_scalar_reference(int(a), int(b), spec) for a, b in zip(x_cpu, y_cpu)],
        dtype=np.int8,
    )
    assert np.array_equal(vec_sum, expected_vec_sum)

    vec_promo = to_host(llr_promotion_sum(cp.asarray(x_cpu), cp.asarray(y_cpu)))
    expected_vec_promo = np.asarray(
        [llr_promotion_sum_scalar_reference(int(a), int(b), spec) for a, b in zip(x_cpu, y_cpu)],
        dtype=np.int8,
    )
    assert np.array_equal(vec_promo, expected_vec_promo)


def test_llr_clamp_soft_xor_norm_squared_and_dot_prod_sign() -> None:
    rng = np.random.default_rng(888)
    clamp_in = rng.integers(-120, 121, size=1234, dtype=np.int8)
    clamped = to_host(llr_clamp(cp.asarray(clamp_in), -32, 32))
    assert np.array_equal(clamped, np.clip(clamp_in, -32, 32).astype(np.int8))

    xor_lhs = cp.asarray([10, -10, 10, -10, 0, 50, 127, -127, 120], dtype=cp.int8)
    xor_rhs = cp.asarray([25, 25, -25, -25, 40, 0, -5, -127, 3], dtype=cp.int8)
    xor_out = to_host(llr_soft_xor(xor_lhs, xor_rhs))
    assert xor_out.tolist() == [10, -10, -10, 10, 0, 0, -5, 127, 3]

    seq = cp.asarray([2, -2, 2, -2], dtype=cp.int8)
    assert llr_norm_squared(seq) == 16

    large_seq = cp.full(1000, 120, dtype=cp.int8)
    assert llr_norm_squared(large_seq) == 14400000

    rhs_signs = cp.asarray([-1, -1, 1, 1], dtype=cp.int8)
    assert llr_dot_prod_sign(seq, rhs_signs) == 0

    zero_sign_lhs = cp.asarray([5, -3, 7, 11], dtype=cp.int8)
    zero_sign_rhs = cp.asarray([0, 0, -1, 2], dtype=cp.int8)
    assert llr_dot_prod_sign(zero_sign_lhs, zero_sign_rhs) == (5 - 3 - 7 + 11)
