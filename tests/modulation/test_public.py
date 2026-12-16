from __future__ import annotations

import numpy as np
import pytest

from srsran_cupy.common import backend
from srsran_cupy.common.backend import to_host, xp
from srsran_cupy.modulation import (
    DemodulationMapper,
    Descrambler,
    GoldSequenceGenerator,
    GoldSequenceSpec,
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


def test_llr_quantization_rounds_half_to_even_pending_issue1_q3() -> None:
    llrs = quantize_llr(xp.asarray(np.array([-0.1, 0.1], dtype=np.float32)), 24.0)
    assert to_host(llrs).tolist() == [0, 0]
    symbol = xp.asarray(np.array([0.03535534], dtype=np.complex64))
    soft = DemodulationMapper().demodulate_soft(symbol, xp.ones(1, dtype=xp.float32), ModulationScheme.BPSK)
    assert to_host(soft).tolist() == [0]
    assert to_host(hard_decision(soft).bits).tolist() == [1]
