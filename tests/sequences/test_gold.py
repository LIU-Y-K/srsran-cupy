"""Official-algorithm tests for the CPU and GPU Gold generators."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from srsran_cupy.sequences.gold import (
    MAX_C_INIT,
    NC,
    gold_apply_llr_cpu,
    gold_apply_llr_gpu,
    gold_bits_cpu,
    gold_bits_gpu,
    gold_complex_cpu,
    gold_complex_gpu,
    gold_float_cpu,
    gold_float_gpu,
    gold_generate_cpu,
    gold_xor_cpu,
    gold_xor_gpu,
)


OFFICIAL_OFFSETS = (0, 2, 3, 5, 7)
OFFICIAL_LENGTHS = (255, 512, 768)
SEEDS = (0, 1, 0x1ACE1, MAX_C_INIT)


def official_reference_gold(c_init: int, length: int, offset: int = 0) -> np.ndarray:
    """Literal independent recurrence from srsRAN's official C++ unit test."""

    x1 = np.zeros(NC + 31 + offset + length, dtype=np.uint8)
    x2 = np.zeros_like(x1)
    x1[0] = 1
    for n in range(31):
        x2[n] = (c_init >> n) & 1
    for n in range(NC + offset + length):
        x1[n + 31] = (x1[n + 3] + x1[n]) & 1
        x2[n + 31] = (x2[n + 3] + x2[n + 2] + x2[n + 1] + x2[n]) & 1
    start = NC + offset
    return (x1[start : start + length] + x2[start : start + length]) & 1


@pytest.mark.vectors
@pytest.mark.cpu
@pytest.mark.parametrize("offset,length", list(itertools.product(OFFICIAL_OFFSETS, OFFICIAL_LENGTHS)))
@pytest.mark.parametrize("c_init", SEEDS)
def test_cpu_matches_official_recurrence(request, c_init: int, offset: int, length: int) -> None:
    expected = official_reference_gold(c_init, length, offset)
    actual = gold_bits_cpu(c_init, length, offset)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.uint8
    request.node.user_properties.append(("gold", (c_init, offset, length)))


@pytest.mark.cpu
def test_batch_matches_individual_sequences() -> None:
    seeds = np.asarray(SEEDS, dtype=np.uint32)
    batch = gold_bits_cpu(seeds, 333, offset=7)
    assert batch.shape == (len(SEEDS), 333)
    for index, seed in enumerate(SEEDS):
        np.testing.assert_array_equal(batch[index], official_reference_gold(seed, 333, 7))


@pytest.mark.cpu
def test_float_complex_xor_and_llr_outputs() -> None:
    seed = 0x1ACE1
    bits = official_reference_gold(seed, 32, 3)
    floats = gold_float_cpu(seed, 32, offset=3, amplitude=np.sqrt(0.5))
    np.testing.assert_allclose(floats, np.where(bits == 0, np.sqrt(0.5), -np.sqrt(0.5)), atol=1e-7)
    assert floats.dtype == np.float32

    complex_bits = official_reference_gold(seed, 20, 3)
    expected_complex = (
        np.where(complex_bits[0::2] == 0, 0.5, -0.5)
        + 1j * np.where(complex_bits[1::2] == 0, 0.5, -0.5)
    ).astype(np.complex64)
    actual_complex = gold_complex_cpu(seed, 10, offset=3, amplitude=0.5)
    np.testing.assert_array_equal(actual_complex, expected_complex)
    assert actual_complex.dtype == np.complex64

    data = (np.arange(32) & 1).astype(np.uint8)
    np.testing.assert_array_equal(gold_xor_cpu(data, seed, 3), data ^ bits)

    llr = np.linspace(-6.0, 6.0, 32, dtype=np.float32)
    np.testing.assert_array_equal(gold_apply_llr_cpu(llr, seed, 3), np.where(bits == 0, llr, -llr))


@pytest.mark.cpu
def test_unified_entry_and_empty_output() -> None:
    assert gold_generate_cpu(0, 0).shape == (0,)
    np.testing.assert_array_equal(gold_generate_cpu(3, 16), gold_bits_cpu(3, 16))
    np.testing.assert_array_equal(gold_generate_cpu(3, 8, output="complex"), gold_complex_cpu(3, 8))


@pytest.mark.cpu
@pytest.mark.parametrize(
    "call,exception",
    [
        (lambda: gold_bits_cpu(-1, 8), ValueError),
        (lambda: gold_bits_cpu(MAX_C_INIT + 1, 8), ValueError),
        (lambda: gold_bits_cpu(1.5, 8), TypeError),
        (lambda: gold_bits_cpu(1, -1), ValueError),
        (lambda: gold_bits_cpu(1, 8, -1), ValueError),
        (lambda: gold_generate_cpu(1, 8, output="invalid"), ValueError),
        (lambda: gold_xor_cpu([0, 1, 2], 1), ValueError),
        (lambda: gold_apply_llr_cpu(np.asarray([1, 2], dtype=np.uint8), 1), TypeError),
    ],
)
def test_validation(call, exception) -> None:
    with pytest.raises(exception):
        call()


def _gpu_modules():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA unavailable: {exc}")
    return cp


@pytest.mark.vectors
@pytest.mark.gpu
@pytest.mark.parametrize("offset,length", list(itertools.product(OFFICIAL_OFFSETS, OFFICIAL_LENGTHS)))
def test_gpu_matches_official_and_cpu(request, offset: int, length: int) -> None:
    cp = _gpu_modules()
    seeds = np.asarray(SEEDS, dtype=np.uint32)
    actual = cp.asnumpy(gold_bits_gpu(seeds, length, offset))
    expected = np.stack([official_reference_gold(seed, length, offset) for seed in SEEDS])
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, gold_bits_cpu(seeds, length, offset))
    for seed in SEEDS:
        request.node.user_properties.append(("gold", (seed, offset, length)))


@pytest.mark.gpu
def test_gpu_strided_seed_batch() -> None:
    cp = _gpu_modules()
    seeds = cp.asarray([10, 20, 30, 40], dtype=cp.uint32)[::2]
    expected = np.stack([official_reference_gold(seed, 255, 7) for seed in (10, 30)])
    np.testing.assert_array_equal(cp.asnumpy(gold_bits_gpu(seeds, 255, offset=7)), expected)
    data = cp.arange(255, dtype=cp.uint8) & 1
    np.testing.assert_array_equal(
        cp.asnumpy(gold_xor_gpu(data, seeds[::-1], offset=7)), expected[::-1] ^ cp.asnumpy(data)
    )


@pytest.mark.gpu
def test_gpu_derived_outputs() -> None:
    cp = _gpu_modules()
    seed = 0x1ACE1
    np.testing.assert_array_equal(cp.asnumpy(gold_float_gpu(seed, 129, 5, 0.25)), gold_float_cpu(seed, 129, 5, 0.25))
    np.testing.assert_array_equal(cp.asnumpy(gold_complex_gpu(seed, 65, 5, 0.25)), gold_complex_cpu(seed, 65, 5, 0.25))

    data = (np.arange(129) & 1).astype(np.uint8)
    np.testing.assert_array_equal(cp.asnumpy(gold_xor_gpu(data, seed, 5)), gold_xor_cpu(data, seed, 5))

    llr = np.linspace(-4.0, 4.0, 129, dtype=np.float32)
    np.testing.assert_array_equal(cp.asnumpy(gold_apply_llr_gpu(llr, seed, 5)), gold_apply_llr_cpu(llr, seed, 5))
    with pytest.raises(TypeError, match="floating-point or signed-integer"):
        gold_apply_llr_gpu(cp.asarray([1, 2], dtype=cp.uint8), seed, 5)
