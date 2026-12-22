"""Tests for the srsRAN-compatible low-PAPR CPU/GPU implementation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from .vector_io import parse_low_papr_header, validate_extracted_manifest


from srsran_cupy.sequences.low_papr import (  # noqa: E402
    SUPPORTED_SEQUENCE_SIZES,
    low_papr_generate,
    low_papr_generate_cpu,
    low_papr_generate_gpu,
)


OFFICIAL_VECTOR_DIR = Path(__file__).resolve().parents[1] / "vectors" / "sequences" / "low_papr"

# Exact contexts from srsRAN release_25_10
# low_papr_sequence_generator_test_data.h. Tuple fields are
# (u, v, n_cs, n_cs_max, M_zc); tuple position is the official output index.
OFFICIAL_CASES = [
    (24, 0, 7, 8, 12),
    (3, 0, 10, 12, 12),
    (18, 0, 0, 8, 24),
    (8, 0, 6, 12, 24),
    (28, 0, 7, 8, 36),
    (4, 0, 11, 12, 36),
    (28, 0, 3, 8, 48),
    (24, 0, 1, 12, 48),
    (12, 0, 7, 8, 60),
    (23, 0, 11, 12, 60),
    (19, 0, 6, 8, 72),
    (28, 1, 9, 12, 72),
    (22, 0, 5, 8, 84),
    (5, 1, 0, 12, 84),
    (8, 0, 0, 8, 96),
    (24, 1, 3, 12, 96),
    (28, 0, 3, 8, 108),
    (11, 1, 9, 12, 108),
    (5, 0, 3, 8, 120),
    (19, 1, 9, 12, 120),
    (8, 1, 5, 8, 132),
    (4, 0, 5, 12, 132),
    (28, 0, 4, 8, 144),
    (6, 1, 3, 12, 144),
    (15, 1, 7, 8, 156),
    (28, 1, 1, 12, 156),
    (4, 0, 6, 8, 168),
    (7, 1, 2, 12, 168),
    (27, 0, 1, 8, 180),
    (7, 1, 5, 12, 180),
    (10, 1, 4, 8, 192),
    (16, 1, 3, 12, 192),
    (22, 1, 3, 8, 204),
    (17, 0, 0, 12, 204),
    (15, 1, 7, 8, 216),
    (3, 1, 5, 12, 216),
    (0, 0, 1, 8, 228),
    (23, 0, 6, 12, 228),
    (4, 1, 2, 8, 240),
    (19, 1, 8, 12, 240),
    (13, 0, 1, 8, 252),
    (27, 0, 9, 12, 252),
    (16, 1, 0, 8, 264),
    (13, 0, 11, 12, 264),
    (0, 1, 6, 8, 276),
    (26, 0, 4, 12, 276),
    (7, 1, 3, 8, 288),
    (27, 0, 3, 12, 288),
    (4, 0, 6, 8, 312),
    (17, 1, 1, 12, 312),
    (25, 1, 2, 8, 324),
    (15, 0, 0, 12, 324),
    (7, 0, 1, 8, 336),
    (7, 0, 0, 12, 336),
    (27, 1, 3, 8, 360),
    (14, 0, 10, 12, 360),
    (11, 0, 6, 8, 384),
    (11, 0, 4, 12, 384),
    (2, 0, 7, 8, 396),
    (28, 1, 0, 12, 396),
    (7, 0, 6, 8, 408),
    (0, 0, 2, 12, 408),
    (19, 1, 5, 8, 432),
    (13, 1, 3, 12, 432),
    (22, 0, 5, 8, 456),
    (5, 0, 7, 12, 456),
    (23, 0, 7, 8, 480),
    (23, 0, 5, 12, 480),
    (13, 0, 4, 8, 504),
    (15, 1, 9, 12, 504),
    (19, 0, 6, 8, 528),
    (15, 0, 11, 12, 528),
    (26, 1, 4, 8, 552),
    (17, 0, 3, 12, 552),
    (14, 0, 6, 8, 576),
    (5, 0, 2, 12, 576),
    (6, 0, 2, 8, 624),
    (27, 0, 2, 12, 624),
    (27, 1, 3, 8, 648),
    (3, 0, 4, 12, 648),
    (17, 0, 4, 8, 672),
    (21, 0, 1, 12, 672),
    (8, 0, 3, 8, 720),
    (15, 0, 3, 12, 720),
    (24, 0, 7, 8, 768),
    (21, 0, 6, 12, 768),
    (7, 0, 7, 8, 792),
    (16, 1, 2, 12, 792),
    (14, 1, 5, 8, 816),
    (11, 0, 11, 12, 816),
    (1, 1, 7, 8, 864),
    (23, 0, 3, 12, 864),
    (10, 1, 1, 8, 912),
    (21, 0, 7, 12, 912),
    (14, 1, 5, 8, 960),
    (27, 1, 4, 12, 960),
    (20, 0, 0, 8, 1008),
    (22, 1, 5, 12, 1008),
    (27, 1, 4, 8, 1056),
    (25, 1, 6, 12, 1056),
    (5, 0, 7, 8, 1104),
    (0, 0, 2, 12, 1104),
    (29, 1, 4, 8, 1152),
    (14, 0, 8, 12, 1152),
    (1, 0, 4, 8, 1248),
    (2, 1, 9, 12, 1248),
    (21, 0, 5, 8, 1296),
    (15, 1, 7, 12, 1296),
    (24, 0, 3, 8, 1344),
    (24, 0, 1, 12, 1344),
    (5, 0, 6, 8, 1440),
    (24, 0, 4, 12, 1440),
    (15, 0, 5, 8, 1536),
    (18, 0, 5, 12, 1536),
    (0, 1, 1, 8, 1584),
    (3, 0, 2, 12, 1584),
    (14, 0, 7, 8, 1632),
    (27, 0, 8, 12, 1632),
]


@pytest.mark.vectors
@pytest.mark.cpu
def test_official_case_table_matches_delivered_header() -> None:
    """Prevent the hard-coded parameter order from drifting from srsRAN."""

    header = OFFICIAL_VECTOR_DIR / "low_papr_sequence_generator_test_data.h"
    parsed = parse_low_papr_header(header)
    parsed_contexts = [(case.u, case.v, case.n_cs, case.n_cs_max, case.m_zc) for case in parsed]
    assert parsed_contexts == OFFICIAL_CASES
    assert [case.filename for case in parsed] == [
        f"low_papr_sequence_generator_test_output{index}.dat" for index in range(len(OFFICIAL_CASES))
    ]


@pytest.mark.vectors
@pytest.mark.cpu
def test_official_vector_manifest_integrity() -> None:
    manifest = validate_extracted_manifest(OFFICIAL_VECTOR_DIR)
    assert manifest["srsran_release"] == "release_25_10"
    assert manifest["vector_count"] == len(OFFICIAL_CASES) == 118


def _largest_prime_below(value: int) -> int:
    def is_prime(candidate: int) -> bool:
        if candidate < 2:
            return False
        return all(candidate % divisor for divisor in range(2, int(candidate**0.5) + 1))

    return next(candidate for candidate in range(value - 1, 1, -1) if is_prime(candidate))


def _reference_long(u: int, v: int, n_cs: int, n_cs_max: int, m_zc: int) -> np.ndarray:
    """Direct transcription of TS 38.211 5.2.2 for M_zc >= 36."""

    n_zc = _largest_prime_below(m_zc)
    q_hat = np.float32(n_zc) * np.float32(u + 1) / np.float32(31)
    if int(np.float32(2) * q_hat) % 2 == 0:
        q = int(q_hat + np.float32(0.5) + v)
    else:
        q = int(q_hat + np.float32(0.5) - v)
    n = np.arange(m_zc, dtype=np.int64)
    m = n % n_zc
    base = np.exp(-1j * np.pi * q * m * (m + 1) / n_zc)
    shifted = base * np.exp(1j * 2 * np.pi * n_cs * n / n_cs_max)
    return shifted.astype(np.complex64)


@pytest.mark.vectors
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("u", "m_zc", "phi"),
    [
        (0, 6, [-3, -1, 3, 3, -1, -3]),
        (0, 12, [-3, 1, -3, -3, -3, 3, -3, -1, 1, 1, 1, -3]),
        (0, 18, [-1, 3, -1, -3, 3, 1, -3, -1, 3, -3, -1, -1, 1, 1, 1, -1, -1, -1]),
        (
            0,
            24,
            [-1, -3, 3, -1, 3, 1, 3, -1, 1, -3, -1, -3, -1, 1, 3, -3, -1, -3, 3, 3, 3, -3, -3, -3],
        ),
    ],
)
def test_official_short_sequence_rows(u: int, m_zc: int, phi: list[int]) -> None:
    expected = np.exp(1j * np.pi * np.asarray(phi) / 4).astype(np.complex64)
    actual = low_papr_generate_cpu(u, 0, 0, 8, m_zc)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


@pytest.mark.vectors
@pytest.mark.cpu
def test_m_zc_30_official_formula_and_cyclic_shift() -> None:
    u, n_cs, n_cs_max, m_zc = 7, 3, 8, 30
    n = np.arange(m_zc, dtype=np.int64)
    argument = -((u + 1) * (n + 1) * (n + 2) % 62)
    expected = np.exp(1j * 2 * np.pi * argument / 62)
    expected *= np.exp(1j * 2 * np.pi * n_cs * n / n_cs_max)
    np.testing.assert_allclose(
        low_papr_generate_cpu(u, 1, n_cs, n_cs_max, m_zc), expected.astype(np.complex64), rtol=0, atol=1e-6
    )


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("u", "v", "n_cs", "n_cs_max", "m_zc"),
    [
        (28, 0, 7, 8, 36),
        (28, 1, 9, 12, 72),
        (24, 1, 3, 12, 96),
        (17, 1, 1, 12, 312),
        (14, 0, 8, 12, 1152),
        (27, 0, 8, 12, 1632),
    ],
)
def test_long_sequences_match_independent_reference(
    u: int, v: int, n_cs: int, n_cs_max: int, m_zc: int
) -> None:
    actual = low_papr_generate_cpu(u, v, n_cs, n_cs_max, m_zc)
    expected = _reference_long(u, v, n_cs, n_cs_max, m_zc)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)
    assert actual.dtype == np.complex64


@pytest.mark.cpu
def test_batch_broadcast_matches_scalar_calls() -> None:
    u = np.asarray([0, 7, 29])
    v = np.asarray([0, 1, 0])
    n_cs = np.asarray([0, 3, 7])
    batched = low_papr_generate_cpu(u, v, n_cs, 8, 144)
    assert batched.shape == (3, 144)
    for index in range(3):
        expected = low_papr_generate_cpu(u[index], v[index], n_cs[index], 8, 144)
        np.testing.assert_array_equal(batched[index], expected)


@pytest.mark.vectors
@pytest.mark.cpu
def test_all_official_sizes_are_unit_magnitude() -> None:
    for m_zc in sorted(SUPPORTED_SEQUENCE_SIZES):
        sequence = low_papr_generate_cpu(3, 1, 0, 8, m_zc)
        np.testing.assert_allclose(np.abs(sequence), 1.0, rtol=0, atol=2e-6)


@pytest.mark.vectors
@pytest.mark.cpu
@pytest.mark.parametrize(("case_index", "context"), list(enumerate(OFFICIAL_CASES)))
def test_cpu_matches_all_official_srsran_vectors(request, case_index: int, context: tuple[int, ...]) -> None:
    u, v, n_cs, n_cs_max, m_zc = context
    vector_path = OFFICIAL_VECTOR_DIR / f"low_papr_sequence_generator_test_output{case_index}.dat"
    assert vector_path.is_file(), f"Missing official vector: {vector_path}"
    expected = np.fromfile(vector_path, dtype="<c8")
    assert expected.shape == (m_zc,)
    actual = low_papr_generate_cpu(u, v, n_cs, n_cs_max, m_zc)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
    request.node.user_properties.append(("low_papr", vector_path.name))


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((-1, 0, 0, 8, 36), "u"),
        ((30, 0, 0, 8, 36), "u"),
        ((0, 2, 0, 8, 36), "v"),
        ((0, 0, -1, 8, 36), "n_cs"),
        ((0, 0, 1, 0, 36), "n_cs_max"),
        ((0, 0, 1, 5, 36), "divide 24"),
        ((0, 0, 0, 8, 42), "m_zc"),
    ],
)
def test_invalid_parameters_are_rejected(args: tuple[int, ...], message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        low_papr_generate_cpu(*args)


@pytest.mark.cpu
def test_backend_dispatch() -> None:
    np.testing.assert_array_equal(
        low_papr_generate(5, 1, 2, 8, 48, backend="cpu"),
        low_papr_generate_cpu(5, 1, 2, 8, 48),
    )
    with pytest.raises(ValueError, match="backend"):
        low_papr_generate(5, 1, 2, 8, 48, backend="other")


@pytest.mark.cpu
def test_single_root_matches_float32_for_all_supported_inputs() -> None:
    from srsran_cupy.sequences.low_papr import _n_zc, _q_values, _single_q

    u, v = np.indices((30, 2))
    for length in SUPPORTED_SEQUENCE_SIZES:
        if length >= 36:
            nz = _n_zc(length)
            roots = [[_single_q(i, j, nz) for j in range(2)] for i in range(30)]
            np.testing.assert_array_equal(roots, _q_values(u, v, nz))


@pytest.mark.gpu
def test_single_gpu_parameter_checks_match_cpu() -> None:
    for args in ((30, 0, 0, 8), (0, -1, 0, 8), (0, 0, -1, 8),
                 (0, 0, 0, 0), (0, 0, 1, 5), (np.nan, 0, 0, 1), (0, 0.5, 0, 1)):
        with pytest.raises((TypeError, ValueError)) as err:
            low_papr_generate_cpu(*args, 144)
        with pytest.raises(type(err.value)) as actual:
            low_papr_generate_gpu(*args, 144)
        assert str(err.value) == str(actual.value)
    expected = low_papr_generate_cpu(2, 1, 0, 5, 144)
    actual = low_papr_generate_gpu(2.0, [1.0], 0, 5, 144)
    np.testing.assert_allclose(actual.get(), expected[None], rtol=0, atol=2e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("m_zc", [6, 12, 18, 24, 30, 36, 144, 1632])
def test_gpu_singleton_retains_shape_and_matches_batch(m_zc: int) -> None:
    import cupy as cp

    # Cover the last row of each short table, the length-30 formula,
    # products above INT32_MAX, and shifts that cannot be narrowed to int32.
    large = np.iinfo(np.int64).max
    cases = [(29, 1, 23, 24), (0, 0, 0, large), (7, 1, large, 8)]
    batch = low_papr_generate_gpu(*zip(*cases), m_zc)
    for index, (u, v, n_cs, n_cs_max) in enumerate(cases):
        expected = low_papr_generate_cpu(u, v, n_cs, n_cs_max, m_zc)
        actual = low_papr_generate_gpu(u, [[v]], [n_cs], n_cs_max, m_zc)
        assert actual.shape == (1, 1, m_zc) and actual.dtype == cp.complex64
        cp.testing.assert_allclose(actual[0, 0], batch[index], rtol=0, atol=2e-6)
        np.testing.assert_allclose(actual[0, 0].get(), expected, rtol=0, atol=2e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("m_zc", [6, 12, 24, 30, 36, 144, 1632])
def test_gpu_matches_cpu_for_scalar_and_batch(m_zc: int) -> None:
    import cupy as cp

    u = np.asarray([0, 7, 29])
    v = np.asarray([0, 1, 1])
    n_cs = np.asarray([0, 3, 7])
    expected = low_papr_generate_cpu(u, v, n_cs, 8, m_zc)
    actual = cp.asnumpy(low_papr_generate_gpu(u, v, n_cs, 8, m_zc))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)


@pytest.mark.vectors
@pytest.mark.gpu
def test_gpu_matches_all_official_srsran_vectors(request) -> None:
    import cupy as cp

    max_error = 0.0
    for case_index, (u, v, n_cs, n_cs_max, m_zc) in enumerate(OFFICIAL_CASES):
        vector_path = OFFICIAL_VECTOR_DIR / f"low_papr_sequence_generator_test_output{case_index}.dat"
        expected = np.fromfile(vector_path, dtype="<c8")
        actual = cp.asnumpy(low_papr_generate_gpu(u, v, n_cs, n_cs_max, m_zc))
        max_error = max(max_error, float(np.max(np.abs(actual - expected))))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
        request.node.user_properties.append(("low_papr", vector_path.name))
    assert max_error < 1e-5
