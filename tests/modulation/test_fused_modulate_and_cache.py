from __future__ import annotations

import numpy as np
import pytest

from srsran_cupy.common import backend
from srsran_cupy.common.backend import to_host, xp
from srsran_cupy.modulation import (
    BitBuffer,
    ChannelModulationConfig,
    DemodulationMapper,
    Descrambler,
    EvmCalculator,
    GoldSequenceGenerator,
    GoldSequenceSpec,
    LlrSpec,
    ModulationMapper,
    ModulationScheme,
    Scrambler,
    calculate_evm,
    demodulate_hard,
    demodulate_soft,
    descramble_bits,
    descramble_packed,
    descramble_soft,
    gold_sequence,
    modulate,
    modulate_ci8,
    scramble_bits,
    scramble_packed,
)
from srsran_cupy.modulation._cache import cache_registry
from srsran_cupy.modulation.modulation import _build_all_host_tables, _default_modulation_mapper
from srsran_cupy.modulation.scrambler import _default_gold_generator


def _numpy_reference_modulate(bits_host: np.ndarray, scheme: ModulationScheme) -> tuple[np.ndarray, np.ndarray, float]:
    tables = _build_all_host_tables()
    cf_table, ci8_table, scaling = tables[scheme]
    flat = np.asarray(bits_host, dtype=np.uint8).ravel()
    qm = scheme.bits_per_symbol
    nof_symbols = flat.size // qm
    if nof_symbols == 0:
        return np.empty(0, dtype=np.complex64), np.empty((0, 2), dtype=np.int8), scaling
    if scheme == ModulationScheme.PI_2_BPSK:
        indices = ((np.arange(nof_symbols, dtype=np.int32) & 1) << 1) | (flat.astype(np.int32) & 1)
    elif scheme == ModulationScheme.BPSK:
        indices = flat.astype(np.int32) & 1
    else:
        grouped = (flat & np.uint8(1)).reshape(nof_symbols, qm).astype(np.uint32)
        shifts = np.arange(qm - 1, -1, -1, dtype=np.uint32)
        indices = np.sum(grouped << shifts[None, :], axis=1, dtype=np.uint32).astype(np.int32)
    return cf_table[indices], ci8_table[indices], scaling


@pytest.mark.parametrize("scheme", list(ModulationScheme))
@pytest.mark.parametrize("nof_symbols", [0, 1, 7, 257, 997, 2880])
def test_fused_modulate_and_ci8_exact_parity_across_lengths(
    scheme: ModulationScheme,
    nof_symbols: int,
) -> None:
    rng = np.random.default_rng(10000 + int(scheme) * 97 + nof_symbols)
    nof_bits = nof_symbols * scheme.bits_per_symbol
    bits_host = rng.integers(0, 2, size=nof_bits, dtype=np.uint8)
    expected_cf, expected_ci8, expected_scaling = _numpy_reference_modulate(bits_host, scheme)

    mapper = ModulationMapper()
    bits_dev = xp.asarray(bits_host)

    actual_cf = mapper.modulate(bits_dev, scheme)
    actual_ci8 = mapper.modulate_ci8(bits_dev, scheme)
    assert isinstance(actual_cf, xp.ndarray)
    assert actual_cf.dtype == xp.complex64
    assert actual_cf.shape == (nof_symbols,)
    assert np.array_equal(to_host(actual_cf), expected_cf)

    assert isinstance(actual_ci8.symbols_ci8, xp.ndarray)
    assert actual_ci8.symbols_ci8.dtype == xp.int8
    assert actual_ci8.symbols_ci8.shape == (nof_symbols, 2)
    assert np.array_equal(to_host(actual_ci8.symbols_ci8), expected_ci8)
    assert actual_ci8.scaling == expected_scaling

    bit_buf = BitBuffer.from_unpacked(bits_dev, bit_offset=3)
    buf_cf = mapper.modulate(bit_buf, scheme)
    buf_ci8 = mapper.modulate_ci8(bit_buf, scheme)
    assert np.array_equal(to_host(buf_cf), expected_cf)
    assert np.array_equal(to_host(buf_ci8.symbols_ci8), expected_ci8)


@pytest.mark.parametrize("scheme", list(ModulationScheme))
def test_modulate_and_scrambler_non_contiguous_inputs(scheme: ModulationScheme) -> None:
    rng = np.random.default_rng(202612 + int(scheme))
    nof_symbols = 257
    nof_bits = nof_symbols * scheme.bits_per_symbol

    padded_host = rng.integers(0, 2, size=nof_bits * 2 + 5, dtype=np.uint8)
    strided_dev = xp.asarray(padded_host)[1 : 1 + nof_bits * 2 : 2]
    reversed_dev = xp.asarray(padded_host[:nof_bits])[::-1]
    assert not strided_dev.flags.c_contiguous
    assert not reversed_dev.flags.c_contiguous

    for candidate_dev in (strided_dev, reversed_dev):
        candidate_host = to_host(candidate_dev)
        expected_cf, expected_ci8, _ = _numpy_reference_modulate(candidate_host, scheme)
        actual_cf = modulate(candidate_dev, scheme)
        actual_ci8 = modulate_ci8(candidate_dev, scheme)
        assert np.array_equal(to_host(actual_cf), expected_cf)
        assert np.array_equal(to_host(actual_ci8.symbols_ci8), expected_ci8)

    packed_aligned = BitBuffer.from_unpacked(xp.asarray(padded_host[:nof_bits]), bit_offset=5)
    interleaved_bytes = xp.zeros(packed_aligned.data.size * 2, dtype=xp.uint8)
    interleaved_bytes[::2] = packed_aligned.data
    strided_buf = BitBuffer(data=interleaved_bytes[::2], length_bits=nof_bits, bit_offset=5)
    assert not strided_buf.data.flags.c_contiguous
    expected_cf, expected_ci8, _ = _numpy_reference_modulate(padded_host[:nof_bits], scheme)
    assert np.array_equal(to_host(modulate(strided_buf, scheme)), expected_cf)
    assert np.array_equal(to_host(modulate_ci8(strided_buf, scheme).symbols_ci8), expected_ci8)

    seq_padded = xp.asarray(rng.integers(0, 2, size=nof_bits * 2, dtype=np.uint8))
    seq_strided = seq_padded[::2]
    scrambled_seq = scramble_bits(strided_dev, sequence=seq_strided)
    assert np.array_equal(to_host(scrambled_seq), to_host(strided_dev) ^ to_host(seq_strided))

    llrs_padded = xp.asarray(rng.integers(-120, 121, size=nof_bits * 2, dtype=np.int8))
    llrs_strided = llrs_padded[1::2]
    descrambled_seq = descramble_soft(llrs_strided, sequence=seq_strided)
    expected_soft = np.where(to_host(seq_strided) != 0, -to_host(llrs_strided), to_host(llrs_strided)).astype(np.int8)
    assert np.array_equal(to_host(descrambled_seq), expected_soft)

    symbols_padded = xp.empty(nof_symbols * 2, dtype=xp.complex64)
    symbols_padded[::2] = modulate(strided_dev, scheme)
    symbols_padded[1::2] = xp.complex64(99.0 - 99.0j)
    nvar_padded = xp.full(nof_symbols * 2, 0.1, dtype=xp.float32)
    nvar_padded[1::2] = xp.float32(-1.0)
    demod_strided = demodulate_soft(symbols_padded[::2], nvar_padded[::2], scheme)
    demod_contig = demodulate_soft(xp.ascontiguousarray(symbols_padded[::2]), xp.ascontiguousarray(nvar_padded[::2]), scheme)
    assert np.array_equal(to_host(demod_strided), to_host(demod_contig))


@pytest.mark.gpu
@pytest.mark.parametrize("scheme", list(ModulationScheme))
@pytest.mark.parametrize("nof_symbols", [1, 7, 257, 997, 2880])
def test_gpu_fused_modulate_overwrites_poisoned_memory_pool(
    scheme: ModulationScheme,
    nof_symbols: int,
) -> None:
    import cupy

    rng = np.random.default_rng(77700 + int(scheme) * 31 + nof_symbols)
    nof_bits = nof_symbols * scheme.bits_per_symbol
    bits_host = rng.integers(0, 2, size=nof_bits, dtype=np.uint8)
    expected_cf, expected_ci8, _ = _numpy_reference_modulate(bits_host, scheme)
    bits_gpu = cupy.asarray(bits_host)
    buf_gpu = BitBuffer.from_unpacked(bits_gpu, bit_offset=5)

    pool = cupy.cuda.MemoryPool()
    with cupy.cuda.using_allocator(pool.malloc):
        poison_cf = cupy.full(nof_symbols, cupy.complex64(999.0 - 999.0j), dtype=cupy.complex64)
        del poison_cf
        out_cf = modulate(bits_gpu, scheme)
        assert np.array_equal(to_host(out_cf), expected_cf)

        poison_cf_packed = cupy.full(nof_symbols, cupy.complex64(-888.0 + 777.0j), dtype=cupy.complex64)
        del poison_cf_packed
        out_cf_packed = modulate(buf_gpu, scheme)
        assert np.array_equal(to_host(out_cf_packed), expected_cf)

        poison_ci8 = cupy.full((nof_symbols, 2), 77, dtype=cupy.int8)
        del poison_ci8
        out_ci8 = modulate_ci8(bits_gpu, scheme)
        assert np.array_equal(to_host(out_ci8.symbols_ci8), expected_ci8)

        poison_ci8_packed = cupy.full((nof_symbols, 2), -66, dtype=cupy.int8)
        del poison_ci8_packed
        out_ci8_packed = modulate_ci8(buf_gpu, scheme)
        assert np.array_equal(to_host(out_ci8_packed.symbols_ci8), expected_ci8)


def test_module_level_convenience_entrypoints_match_classes_and_isolate_outputs() -> None:
    rng = np.random.default_rng(20261222)
    nof_symbols = 128
    scheme = ModulationScheme.QAM64
    nof_bits = nof_symbols * scheme.bits_per_symbol
    bits_a = xp.asarray(rng.integers(0, 2, size=nof_bits, dtype=np.uint8))
    bits_b = xp.asarray(rng.integers(0, 2, size=nof_bits, dtype=np.uint8))
    nvar = xp.full(nof_symbols, 0.05, dtype=xp.float32)
    c_init = 0x13579BDF

    sym_a = modulate(bits_a, scheme)
    sym_a_snap = to_host(sym_a).copy()
    sym_b = modulate(bits_b, scheme)
    sym_b[...] = xp.complex64(0.0)
    assert np.array_equal(to_host(sym_a), sym_a_snap)
    assert np.array_equal(to_host(sym_a), to_host(ModulationMapper().modulate(bits_a, scheme)))

    ci8_a = modulate_ci8(bits_a, scheme)
    ci8_a_snap = to_host(ci8_a.symbols_ci8).copy()
    ci8_b = modulate_ci8(bits_b, scheme)
    ci8_b.symbols_ci8[...] = xp.int8(0)
    assert np.array_equal(to_host(ci8_a.symbols_ci8), ci8_a_snap)
    assert np.array_equal(to_host(ci8_a.symbols_ci8), to_host(ModulationMapper().modulate_ci8(bits_a, scheme).symbols_ci8))

    soft_a = demodulate_soft(sym_a, nvar, scheme)
    soft_a_snap = to_host(soft_a).copy()
    soft_b = demodulate_soft(modulate(bits_b, scheme), nvar, scheme)
    soft_b[...] = xp.int8(0)
    assert np.array_equal(to_host(soft_a), soft_a_snap)
    assert np.array_equal(to_host(soft_a), to_host(DemodulationMapper().demodulate_soft(sym_a, nvar, scheme)))

    hard_a = demodulate_hard(sym_a, nvar, scheme)
    assert np.array_equal(to_host(hard_a.bits), to_host(bits_a))
    assert np.array_equal(to_host(hard_a.bits), to_host(DemodulationMapper().demodulate_hard(sym_a, nvar, scheme).bits))

    evm_val = calculate_evm(soft_a, sym_a, scheme)
    assert evm_val == pytest.approx(EvmCalculator().calculate(soft_a, sym_a, scheme), abs=1e-7)
    assert evm_val == pytest.approx(0.0, abs=1e-6)

    seq_a = gold_sequence(c_init, nof_bits, offset=11)
    seq_a_snap = to_host(seq_a).copy()
    seq_b = gold_sequence(c_init + 1, nof_bits, offset=11)
    seq_b[...] = xp.uint8(0)
    assert np.array_equal(to_host(seq_a), seq_a_snap)
    assert np.array_equal(to_host(seq_a), to_host(GoldSequenceGenerator().generate_bits(c_init, nof_bits, offset=11)))

    seq_packed = gold_sequence(c_init, nof_bits, offset=11, packed=True)
    assert isinstance(seq_packed, BitBuffer)
    assert seq_packed.equals(GoldSequenceGenerator().generate_packed(c_init, nof_bits, offset=11))

    scr_a = scramble_bits(bits_a, c_init=c_init, offset=11)
    scr_a_snap = to_host(scr_a).copy()
    scr_b = scramble_bits(bits_b, c_init=c_init, offset=11)
    scr_b[...] = xp.uint8(0)
    assert np.array_equal(to_host(scr_a), scr_a_snap)
    assert np.array_equal(to_host(scr_a), to_host(Scrambler().scramble_bits(bits_a, c_init=c_init, offset=11)))

    desc_bits = descramble_bits(scr_a, c_init=c_init, offset=11)
    assert np.array_equal(to_host(desc_bits), to_host(bits_a))

    scr_packed = scramble_packed(BitBuffer.from_unpacked(bits_a), c_init=c_init, offset=11)
    desc_packed = descramble_packed(scr_packed, c_init=c_init, offset=11)
    assert desc_packed.equals(BitBuffer.from_unpacked(bits_a))

    desc_soft_a = descramble_soft(soft_a, c_init=c_init, offset=11)
    desc_soft_snap = to_host(desc_soft_a).copy()
    desc_soft_b = descramble_soft(soft_a, c_init=c_init + 2, offset=11)
    desc_soft_b[...] = xp.int8(0)
    assert np.array_equal(to_host(desc_soft_a), desc_soft_snap)
    assert np.array_equal(
        to_host(desc_soft_a),
        to_host(Descrambler().descramble_soft(soft_a, c_init=c_init, offset=11)),
    )


def test_default_instance_cache_reuses_and_stays_bounded() -> None:
    cache_registry.clear()
    try:
        first_mapper = _default_modulation_mapper()
        second_mapper = _default_modulation_mapper(ChannelModulationConfig())
        assert first_mapper is second_mapper

        first_gen = _default_gold_generator()
        second_gen = _default_gold_generator(GoldSequenceSpec())
        assert first_gen is second_gen

        limit = cache_registry.instances.max_entries
        for idx in range(limit + 8):
            cfg = ChannelModulationConfig(llr=LlrSpec(max_finite=100 + (idx % 20)), device_id=idx)
            _default_modulation_mapper(cfg)
            spec = GoldSequenceSpec(max_jump_pow2=1 + (idx % 30), nc_skip=1600 + idx)
            _default_gold_generator(spec)

        assert len(cache_registry.instances) <= limit
        assert len(cache_registry.device_tables) <= cache_registry.device_tables.max_entries
        assert len(cache_registry.host_tables) <= cache_registry.host_tables.max_entries
    finally:
        cache_registry.clear()


@pytest.mark.gpu
def test_gpu_cache_isolates_streams_and_bounds_stream_growth() -> None:
    import cupy

    cache_registry.clear()
    try:
        bits_host = np.random.default_rng(909).integers(0, 2, size=256 * 4, dtype=np.uint8)
        expected_cf, _, _ = _numpy_reference_modulate(bits_host, ModulationScheme.QAM16)

        stream_a = cupy.cuda.Stream(non_blocking=True)
        stream_b = cupy.cuda.Stream(non_blocking=True)
        with stream_a:
            mapper_a1 = _default_modulation_mapper()
            mapper_a2 = _default_modulation_mapper()
            out_a = modulate(cupy.asarray(bits_host), ModulationScheme.QAM16)
        stream_a.synchronize()

        with stream_b:
            mapper_b = _default_modulation_mapper()
            out_b = modulate(cupy.asarray(bits_host), ModulationScheme.QAM16)
        stream_b.synchronize()

        assert mapper_a1 is mapper_a2
        assert mapper_a1 is not mapper_b
        assert mapper_a1._tables[ModulationScheme.QAM16].cf_table is not mapper_b._tables[ModulationScheme.QAM16].cf_table
        assert np.array_equal(to_host(out_a), expected_cf)
        assert np.array_equal(to_host(out_b), expected_cf)

        limit = cache_registry.instances.max_entries
        streams = [cupy.cuda.Stream(non_blocking=True) for _ in range(limit + 6)]
        for s in streams:
            with s:
                _ = modulate(cupy.asarray(bits_host), ModulationScheme.QAM16)
                _ = gold_sequence(42, 128)
            s.synchronize()

        assert len(cache_registry.instances) <= limit
        assert len(cache_registry.device_tables) <= cache_registry.device_tables.max_entries
        assert len(cache_registry.kernels) <= cache_registry.kernels.max_entries
    finally:
        cache_registry.clear()
        assert backend.GPU
