from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import math

import numpy as np
import pytest

from srsran_cupy.common import backend
from srsran_cupy.common.backend import to_host, xp
from srsran_cupy.modulation import (
    DemodulationMapper,
    Descrambler,
    GoldSequenceGenerator,
    GoldSequenceSpec,
    LlrSpec,
    ModulationMapper,
    ModulationScheme,
    Scrambler,
    hard_decision,
    quantize_llr,
)
from srsran_cupy.sequences import gold_bits


@pytest.mark.parametrize("c_init", [0, 1, 0x12345678, 0x7FFFFFFF])
@pytest.mark.parametrize("offset", [0, 5, 864])
@pytest.mark.parametrize("length", [1, 33, 1000])
def test_scrambler_matches_public_gold_bits(c_init: int, offset: int, length: int) -> None:
    expected = to_host(gold_bits(c_init, length, offset))
    generator = GoldSequenceGenerator()
    assert np.array_equal(to_host(generator.generate_bits(c_init, length, offset)), expected)
    bits = xp.asarray(np.random.default_rng(length + offset).integers(0, 2, length, dtype=np.uint8))
    scrambled = Scrambler(generator).scramble_bits(bits, c_init=c_init, offset=offset)
    assert np.array_equal(to_host(scrambled), to_host(bits) ^ expected)


def test_public_outputs_stay_on_active_backend() -> None:
    rng = np.random.default_rng(7)
    bits = xp.asarray(rng.integers(0, 2, 6 * 64, dtype=np.uint8))
    symbols = ModulationMapper().modulate(bits, ModulationScheme.QAM64)
    llrs = DemodulationMapper().demodulate_soft(symbols, xp.full(64, 0.1, dtype=xp.float32), ModulationScheme.QAM64)
    soft = Descrambler().descramble_soft(llrs, c_init=1234)
    for arr, dtype in ((symbols, xp.complex64), (llrs, xp.int8), (soft, xp.int8)):
        assert isinstance(arr, xp.ndarray)
        assert arr.dtype == dtype
    assert backend.GPU == (xp.__name__ == "cupy")


@pytest.mark.parametrize("scheme", list(ModulationScheme))
def test_soft_demodulation_uses_finite_int8_llr_range(scheme: ModulationScheme) -> None:
    rng = np.random.default_rng(int(scheme))
    nof_symbols = 512
    raw = (rng.standard_normal(nof_symbols) + 1j * rng.standard_normal(nof_symbols)) * 3.0
    noise = rng.uniform(1e-4, 2.0, nof_symbols).astype(np.float32)
    llrs = to_host(DemodulationMapper().demodulate_soft(xp.asarray(raw.astype(np.complex64)), xp.asarray(noise), scheme))
    assert llrs.dtype == np.int8
    assert llrs.size == nof_symbols * scheme.bits_per_symbol
    assert int(np.abs(llrs.astype(np.int16)).max()) <= 120


@pytest.mark.gpu
@pytest.mark.parametrize("scheme", list(ModulationScheme))
def test_gpu_kernels_match_host_reference(scheme: ModulationScheme) -> None:
    rng = np.random.default_rng(100 + int(scheme))
    nof_symbols = 20000
    raw = (rng.standard_normal(nof_symbols) + 1j * rng.standard_normal(nof_symbols)) * 1.5
    raw[:8] = [np.inf, -np.inf, np.nan, 0.0, 1e-12, 1j * np.inf, complex(np.inf, -np.inf), 0.5]
    symbols = raw.astype(np.complex64)
    noise = rng.uniform(1e-3, 1.0, nof_symbols).astype(np.float32)
    noise[:6] = [0.0, -1.0, np.inf, np.nan, 1e-30, 0.25]
    mapper = DemodulationMapper()
    gpu = to_host(mapper.demodulate_soft(xp.asarray(symbols), xp.asarray(noise), scheme))
    host = mapper._demodulate_soft_host(symbols, noise, scheme)
    assert int(np.count_nonzero(gpu != host)) == 0


@pytest.mark.parametrize(
    "field,value",
    [("bits_per_thread", 64), ("bits_per_thread", 16), ("register_bits", 32), ("max_jump_pow2", 0)],
)
def test_gold_generator_rejects_specs_the_kernels_cannot_honour(field: str, value: int) -> None:
    with pytest.raises(ValueError, match=field):
        GoldSequenceGenerator(GoldSequenceSpec(**{field: value}))


def _scrambler_case(length: int):
    rng = np.random.default_rng(length)
    bits = xp.asarray(rng.integers(0, 2, length, dtype=np.uint8))
    soft = xp.asarray(rng.integers(-120, 121, length).astype(np.int8))
    expected = to_host(gold_bits(1, length, 0))
    soft_expected = np.where(expected != 0, -to_host(soft), to_host(soft)).astype(np.int8)
    return bits, soft, expected, to_host(bits) ^ expected, soft_expected


@pytest.mark.parametrize("length", [8192, 8193, 10003])
def test_scrambler_paths_cover_full_length(length: int) -> None:
    bits, soft, expected, bits_expected, soft_expected = _scrambler_case(length)
    generator = GoldSequenceGenerator()
    assert np.array_equal(to_host(generator.generate_bits(1, length)), expected)
    assert np.array_equal(to_host(Scrambler(generator).scramble_bits(bits, c_init=1)), bits_expected)
    assert np.array_equal(to_host(Descrambler(generator).descramble_soft(soft, c_init=1)), soft_expected)


@pytest.mark.gpu
@pytest.mark.parametrize("length", [8192, 8193, 10003])
def test_gpu_scrambler_paths_overwrite_reused_buffers(length: int) -> None:
    import cupy

    bits, soft, expected, bits_expected, soft_expected = _scrambler_case(length)
    generator = GoldSequenceGenerator()
    paths = (
        (lambda: generator.generate_bits(1, length), expected, cupy.uint8),
        (lambda: Scrambler(generator).scramble_bits(bits, c_init=1), bits_expected, cupy.uint8),
        (lambda: Descrambler(generator).descramble_soft(soft, c_init=1), soft_expected, cupy.int8),
    )
    pool = cupy.cuda.MemoryPool()
    with cupy.cuda.using_allocator(pool.malloc):
        for run, want, dtype in paths:
            stale = cupy.full(length, 42, dtype=dtype)
            del stale
            assert np.array_equal(to_host(run()), want)


def _scalar_quantize_reference(values: np.ndarray, range_limit: float, max_finite: int = 120) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).ravel()
    limit_f = np.float32(range_limit)
    max_f = np.float32(max_finite)
    out = np.empty(arr.size, dtype=np.int8)
    for idx, raw in enumerate(arr):
        if np.isnan(raw):
            out[idx] = 0
            continue
        clipped = np.float32(min(max(float(raw), float(-limit_f)), float(limit_f)))
        scaled = np.float32(np.float32(clipped / limit_f) * max_f)
        rounded = int(Decimal.from_float(float(scaled)).to_integral_value(rounding=ROUND_HALF_UP))
        out[idx] = np.int8(max(-max_finite, min(max_finite, rounded)))
    return out.reshape(np.asarray(values, dtype=np.float32).shape)


def _float32_from_bits(bits: int) -> np.float32:
    return np.frombuffer(np.uint32(bits).tobytes(), dtype=np.float32)[0]


def _build_720_boundary_inputs(range_limit: float) -> np.ndarray:
    f32 = np.float32
    scale = f32(120.0 / range_limit)
    pos = (np.arange(120, dtype=f32) + f32(0.5)) / scale
    mids = np.r_[pos, -pos]
    return np.stack(
        (np.nextafter(mids, f32(-np.inf)), mids, np.nextafter(mids, f32(np.inf))),
        axis=1,
    ).ravel()


def _build_d2_edge_inputs(range_limit: float) -> np.ndarray:
    f32 = np.float32
    limit = f32(range_limit)
    return np.array(
        [
            f32(0.0),
            f32(-0.0),
            np.nextafter(f32(0.0), f32(1.0)),
            np.nextafter(f32(0.0), f32(-1.0)),
            _float32_from_bits(0x3DCCCCCC),
            _float32_from_bits(0xBDCCCCCC),
            _float32_from_bits(0x3DCCCCCD),
            _float32_from_bits(0xBDCCCCCD),
            f32(0.9),
            f32(-0.9),
            f32(1.3),
            f32(-1.3),
            limit,
            -limit,
            np.nextafter(limit, f32(-np.inf)),
            np.nextafter(limit, f32(np.inf)),
            np.nextafter(-limit, f32(-np.inf)),
            np.nextafter(-limit, f32(np.inf)),
            f32(30.0),
            f32(-30.0),
            f32(np.inf),
            f32(-np.inf),
            f32(np.nan),
            f32(-np.nan),
        ],
        dtype=np.float32,
    )


def _build_qam_midpoint_symbols(scheme: ModulationScheme) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f32 = np.float32
    targets = _build_720_boundary_inputs(20.0)
    nonzero_mask = np.abs(targets) > f32(0.0)
    targets = targets[nonzero_mask]
    if scheme == ModulationScheme.QAM16:
        slope = f32(f32(4.0) / np.sqrt(f32(10.0)))
        amp = f32(0.25)
    elif scheme == ModulationScheme.QAM64:
        slope = f32(f32(4.0) / np.sqrt(f32(42.0)))
        amp = f32(0.125)
    else:
        slope = f32(f32(4.0) / np.sqrt(f32(170.0)))
        amp = f32(0.0625)
    re = np.where(targets >= f32(0.0), amp, -amp).astype(np.float32)
    first_re = (slope * re).astype(np.float32)
    nvar = np.abs(first_re / targets).astype(np.float32)
    symbols = (re + 1j * np.zeros_like(re)).astype(np.complex64)
    phys_bit0 = (first_re * (f32(1.0) / nvar).astype(np.float32)).astype(np.float32)
    return symbols, nvar, phys_bit0


def test_llr_quantization_rounds_half_away_from_zero() -> None:
    llrs = quantize_llr(xp.asarray(np.array([-0.1, 0.1, -0.9, 0.9], dtype=np.float32)), 24.0)
    assert to_host(llrs).tolist() == [-1, 1, -4, 4]
    sub_half = np.array([_float32_from_bits(0x3DCCCCCC), _float32_from_bits(0xBDCCCCCC)], dtype=np.float32)
    assert to_host(quantize_llr(xp.asarray(sub_half), 24.0)).tolist() == [0, 0]
    symbol = xp.asarray(np.array([0.03535534], dtype=np.complex64))
    soft = DemodulationMapper().demodulate_soft(symbol, xp.ones(1, dtype=xp.float32), ModulationScheme.BPSK)
    assert to_host(soft).tolist() == [1]
    assert to_host(hard_decision(soft).bits).tolist() == [0]


def test_llr_quantization_rounds_half_to_even_pending_issue1_q3() -> None:
    f32 = np.float32
    historical_core_id_compat_range24_inputs = np.array(
        [-0.1, 0.1, -0.9, 0.9, -0.3, 0.3, -0.5, 0.5, -0.7, 0.7, -1.1, 1.1, -1.5, 1.5, -23.9, 23.9],
        dtype=f32,
    )
    d2_half_away_from_zero_range24_expected = [
        -1, 1, -4, 4, -2, 2, -3, 3, -4, 4, -6, 6, -8, 8, -120, 120,
    ]
    assert to_host(quantize_llr(xp.asarray(historical_core_id_compat_range24_inputs), 24.0)).tolist() == (
        d2_half_away_from_zero_range24_expected
    )
    range24_ulp_neighbors = np.stack(
        (
            np.nextafter(historical_core_id_compat_range24_inputs, f32(-np.inf)),
            historical_core_id_compat_range24_inputs,
            np.nextafter(historical_core_id_compat_range24_inputs, f32(np.inf)),
        ),
        axis=1,
    ).ravel()
    assert np.array_equal(
        to_host(quantize_llr(xp.asarray(range24_ulp_neighbors), 24.0)),
        _scalar_quantize_reference(range24_ulp_neighbors, 24.0),
    )

    historical_core_id_compat_range20_inputs = np.array(
        [-0.25, 0.25, -0.75, 0.75, -1.25, 1.25, -1.75, 1.75, -19.916666, 19.916666],
        dtype=f32,
    )
    d2_half_away_from_zero_range20_expected = [-2, 2, -5, 5, -8, 8, -11, 11, -119, 119]
    assert to_host(quantize_llr(xp.asarray(historical_core_id_compat_range20_inputs), 20.0)).tolist() == (
        d2_half_away_from_zero_range20_expected
    )
    range20_ulp_neighbors = np.stack(
        (
            np.nextafter(historical_core_id_compat_range20_inputs, f32(-np.inf)),
            historical_core_id_compat_range20_inputs,
            np.nextafter(historical_core_id_compat_range20_inputs, f32(np.inf)),
        ),
        axis=1,
    ).ravel()
    assert np.array_equal(
        to_host(quantize_llr(xp.asarray(range20_ulp_neighbors), 20.0)),
        _scalar_quantize_reference(range20_ulp_neighbors, 20.0),
    )

    mapper = DemodulationMapper()
    qpsk_gain = f32(f32(2.0) * f32(math.sqrt(2.0)))
    qpsk_re = (range24_ulp_neighbors / qpsk_gain).astype(f32)
    qpsk_im = (-range24_ulp_neighbors / qpsk_gain).astype(f32)
    qpsk_symbols = (qpsk_re + 1j * qpsk_im).astype(np.complex64)
    qpsk_nvar = np.ones(range24_ulp_neighbors.size, dtype=f32)
    qpsk_soft = to_host(
        mapper.demodulate_soft(xp.asarray(qpsk_symbols), xp.asarray(qpsk_nvar), ModulationScheme.QPSK)
    ).reshape(-1, 2)
    qpsk_phys_bit0 = (qpsk_gain * qpsk_re).astype(f32)
    qpsk_phys_bit1 = (qpsk_gain * qpsk_im).astype(f32)
    assert np.array_equal(qpsk_soft[:, 0], to_host(quantize_llr(xp.asarray(qpsk_phys_bit0), 24.0)))
    assert np.array_equal(qpsk_soft[:, 1], to_host(quantize_llr(xp.asarray(qpsk_phys_bit1), 24.0)))

    qam16_slope = f32(f32(4.0) / np.sqrt(f32(10.0)))
    qam16_amp = f32(0.25)
    qam16_re = np.where(range20_ulp_neighbors >= f32(0.0), qam16_amp, -qam16_amp).astype(f32)
    qam16_first_re = (qam16_slope * qam16_re).astype(f32)
    qam16_nvar = np.abs(qam16_first_re / range20_ulp_neighbors).astype(f32)
    qam16_symbols = (qam16_re + 1j * np.zeros_like(qam16_re)).astype(np.complex64)
    qam16_phys_bit0 = (qam16_first_re * (f32(1.0) / qam16_nvar).astype(f32)).astype(f32)
    qam16_soft = to_host(
        mapper.demodulate_soft(xp.asarray(qam16_symbols), xp.asarray(qam16_nvar), ModulationScheme.QAM16)
    ).reshape(-1, 4)
    assert np.array_equal(qam16_soft[:, 0], to_host(quantize_llr(xp.asarray(qam16_phys_bit0), 20.0)))
    assert np.array_equal(qam16_soft[:, 0], _scalar_quantize_reference(qam16_phys_bit0, 20.0))


@pytest.mark.parametrize("range_limit", [24.0, 20.0])
def test_quantize_llr_matches_scalar_reference_on_720_boundaries(range_limit: float) -> None:
    x720 = _build_720_boundary_inputs(range_limit)
    edges = _build_d2_edge_inputs(range_limit)
    combined = np.concatenate([x720, edges])
    expected = _scalar_quantize_reference(combined, range_limit)
    actual = to_host(quantize_llr(xp.asarray(combined), range_limit))
    assert actual.dtype == np.int8
    assert np.array_equal(actual, expected)
    if range_limit == 24.0:
        v_prev = _float32_from_bits(0x3DCCCCCC)
        v_mid = _float32_from_bits(0x3DCCCCCD)
        v_next = np.nextafter(v_mid, np.float32(np.inf))
        pos_triplet = np.array([v_prev, v_mid, v_next], dtype=np.float32)
        neg_triplet = -pos_triplet
        assert to_host(quantize_llr(xp.asarray(pos_triplet), 24.0)).tolist() == [0, 1, 1]
        assert to_host(quantize_llr(xp.asarray(neg_triplet), 24.0)).tolist() == [0, -1, -1]
        assert to_host(quantize_llr(xp.asarray(np.array([0.9, -0.9, 1.3, -1.3], dtype=np.float32)), 24.0)).tolist() == [
            4,
            -4,
            6,
            -6,
        ]
    matrix = combined[:24].reshape(4, 6)
    mat_out = to_host(quantize_llr(xp.asarray(matrix), range_limit))
    assert mat_out.shape == (4, 6)
    assert np.array_equal(mat_out, expected[:24].reshape(4, 6))


def test_demodulate_soft_bpsk_qpsk_720_symbol_boundaries() -> None:
    f32 = np.float32
    x720 = _build_720_boundary_inputs(24.0)
    extra = np.array(
        [
            f32(0.0),
            f32(-0.0),
            f32(24.0),
            f32(-24.0),
            np.nextafter(f32(24.0), f32(-np.inf)),
            np.nextafter(f32(24.0), f32(np.inf)),
            np.nextafter(f32(-24.0), f32(-np.inf)),
            np.nextafter(f32(-24.0), f32(np.inf)),
            f32(30.0),
            f32(-30.0),
        ],
        dtype=np.float32,
    )
    targets = np.concatenate([x720, extra])
    gain = f32(f32(2.0) * f32(math.sqrt(2.0)))
    re = (targets / gain).astype(np.float32)
    syms = (re + 1j * np.zeros_like(re)).astype(np.complex64)
    nvar = np.ones(re.size, dtype=np.float32)
    phys = (gain * re).astype(np.float32)
    expected_soft = _scalar_quantize_reference(phys, 24.0)
    expected_hard = (expected_soft <= 0).astype(np.uint8)
    mapper = DemodulationMapper()

    bpsk_soft = to_host(mapper.demodulate_soft(xp.asarray(syms), xp.asarray(nvar), ModulationScheme.BPSK))
    assert np.array_equal(bpsk_soft, expected_soft)
    assert np.array_equal(bpsk_soft, to_host(quantize_llr(xp.asarray(phys), 24.0)))
    assert np.array_equal(to_host(hard_decision(xp.asarray(bpsk_soft)).bits), expected_hard)

    even_mask = (np.arange(re.size) & 1) == 0
    pi2_syms = np.where(even_mask, re + 0j, 0.0 + 1j * re).astype(np.complex64)
    pi2_soft = to_host(mapper.demodulate_soft(xp.asarray(pi2_syms), xp.asarray(nvar), ModulationScheme.PI_2_BPSK))
    assert np.array_equal(pi2_soft, expected_soft)
    assert np.array_equal(to_host(hard_decision(xp.asarray(pi2_soft)).bits), expected_hard)

    qpsk_soft = to_host(mapper.demodulate_soft(xp.asarray(syms), xp.asarray(nvar), ModulationScheme.QPSK)).reshape(-1, 2)
    assert np.array_equal(qpsk_soft[:, 0], expected_soft)
    assert np.all(qpsk_soft[:, 1] == 0)
    qpsk_hard = to_host(hard_decision(xp.asarray(qpsk_soft.ravel())).bits).reshape(-1, 2)
    assert np.array_equal(qpsk_hard[:, 0], expected_hard)
    assert np.all(qpsk_hard[:, 1] == 1)


@pytest.mark.parametrize("scheme", [ModulationScheme.QAM16, ModulationScheme.QAM64, ModulationScheme.QAM256])
def test_demodulate_soft_qam_midpoint_boundaries(scheme: ModulationScheme) -> None:
    symbols, nvar, phys_bit0 = _build_qam_midpoint_symbols(scheme)
    expected_bit0 = _scalar_quantize_reference(phys_bit0, LlrSpec().range_limit_for(scheme))
    mapper = DemodulationMapper()
    soft = to_host(mapper.demodulate_soft(xp.asarray(symbols), xp.asarray(nvar), scheme)).reshape(
        symbols.size, scheme.bits_per_symbol
    )
    assert np.array_equal(soft[:, 0], expected_bit0)
    assert np.array_equal(soft[:, 0], to_host(quantize_llr(xp.asarray(phys_bit0), 20.0)))
    assert np.all(soft[:, 1::2] == 0)


@pytest.mark.gpu
def test_gpu_quantize_and_demod_match_host_on_d2_boundaries() -> None:
    mapper = DemodulationMapper()
    for range_limit in (24.0, 20.0):
        combined = np.concatenate([_build_720_boundary_inputs(range_limit), _build_d2_edge_inputs(range_limit)])
        gpu_q = to_host(quantize_llr(xp.asarray(combined), range_limit))
        ref_q = _scalar_quantize_reference(combined, range_limit)
        assert np.array_equal(gpu_q, ref_q)

    f32 = np.float32
    gain = f32(f32(2.0) * f32(math.sqrt(2.0)))
    re = (_build_720_boundary_inputs(24.0) / gain).astype(np.float32)
    nvar = np.ones(re.size, dtype=np.float32)
    for scheme in (ModulationScheme.BPSK, ModulationScheme.PI_2_BPSK, ModulationScheme.QPSK):
        syms = (re + 1j * np.zeros_like(re)).astype(np.complex64)
        gpu = to_host(mapper.demodulate_soft(xp.asarray(syms), xp.asarray(nvar), scheme))
        host = mapper._demodulate_soft_host(syms, nvar, scheme)
        assert np.array_equal(gpu, host)

    for scheme in (ModulationScheme.QAM16, ModulationScheme.QAM64, ModulationScheme.QAM256):
        syms, qam_nvar, _ = _build_qam_midpoint_symbols(scheme)
        gpu = to_host(mapper.demodulate_soft(xp.asarray(syms), xp.asarray(qam_nvar), scheme))
        host = mapper._demodulate_soft_host(syms, qam_nvar, scheme)
        assert np.array_equal(gpu, host)
