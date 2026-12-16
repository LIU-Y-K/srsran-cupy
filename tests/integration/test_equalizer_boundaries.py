"""Independent known-channel controls for the DMRS link diagnostics."""
import numpy as np
import pytest

from srsran_cupy import channel_estimation as ce
from srsran_cupy.common.backend import to_host, xp
from test_precoding_equalization import (
    check_array, check_equalizer, check_symbols, quantized, references, solve_reference,
)

pytestmark = pytest.mark.integration


def detect(channel, received, noise=0.125):
    symbols, variances = ce.equalize(xp.asarray(received.T, dtype=xp.complex64),
                                    xp.asarray(channel, dtype=xp.complex64), noise, algorithm="ZF")
    shape = (channel.shape[1], len(received))
    check_array(symbols, shape, xp.complex64)
    check_array(variances, shape, xp.float32)
    return to_host(symbols).T, to_host(variances).T


def known_link(h, x, estimate):
    y = x @ h.T
    symbols, noise = detect(estimate, y)
    stages = references(h, estimate, y)
    check_equalizer(symbols, noise, stages.rounded)
    np.testing.assert_allclose(stages.ideal.symbols, x, rtol=0, atol=1e-6)
    print(f"known kappa={stages.ideal.condition:.9g} "
          f"propagation={np.abs(stages.propagation).max():.9g} "
          f"quantization={np.abs(stages.quantization).max():.9g} "
          f"solve={np.abs(symbols - stages.rounded.symbols).max():.9g} "
          f"noise_rel={np.abs(noise / stages.rounded.variance - 1).max():.9g} "
          f"end={np.abs(symbols - x).max():.9g}")
    return stages, symbols, noise


def test_known_complex_channel_and_wrong_layer_noise():
    h = np.array([[1, 0.5j], [-0.25, 2]], dtype=np.complex128)
    x = np.array([[1 + 1j, 2 - 1j], [-1j, 1]], dtype=np.complex128)
    stages, symbols, noise = known_link(h, x, h)
    assert stages.ideal.condition < 4
    np.testing.assert_allclose(symbols, x, rtol=0, atol=1e-6)
    with pytest.raises(AssertionError, match="same-input noise"):
        check_equalizer(symbols, noise[:, ::-1], stages.rounded)
    with pytest.raises(AssertionError, match="same-input solve"):
        check_equalizer(symbols[:, ::-1], noise, stages.rounded)


def test_weak_direction_amplifies_small_channel_error():
    h = np.array([[1, 1], [0, 2**-12]], dtype=np.complex128)
    x = np.array([[1 + 1j, 2 - 1j]], dtype=np.complex128)
    exact, recovered, _ = known_link(h, x, h)
    assert exact.ideal.condition > 8000
    np.testing.assert_allclose(recovered, x, rtol=0, atol=1e-6)
    estimate = h.copy()
    estimate[1, 0] = 2**-22
    stages, symbols, _ = known_link(h, x, estimate)
    # Solving the two scalar equations gives opposite errors of x0 / 1023.
    expected = x[:, :1] * np.array([[1, -1]]) / 1023
    np.testing.assert_allclose(stages.propagation, expected, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(stages.quantization, 0)
    assert np.all(np.abs(symbols - x) > 1e-6)
    limit = np.full(x.shape, 1e-6)
    with pytest.raises(pytest.fail.Exception, match="link error"):
        check_symbols(symbols, x, stages.rounded.symbols, limit, limit)


def test_rounding_cannot_be_charged_to_the_estimator():
    h = np.array([[1 + 2**-8]], dtype=np.complex128)
    x = np.array([[1.5 + 0.5j]], dtype=np.complex128)
    stages, symbols, noise = known_link(h, x, h)
    # H and Im(y) are ties towards even. Re(y) rounds upwards.
    np.testing.assert_array_equal(stages.hq, [[1]])
    np.testing.assert_array_equal(stages.yq, [[1.5078125 + 0.5j]])
    np.testing.assert_array_equal(stages.propagation, 0)
    np.testing.assert_allclose(stages.quantization, [[2**-7]], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(symbols, stages.yq)
    assert np.all(np.abs(symbols - x) > 1e-6)
    with pytest.raises(AssertionError, match="same-input solve"):
        check_equalizer(symbols, noise, stages.estimate)


@pytest.mark.parametrize("offset", [0, 2**-10], ids=["rank-deficient", "rank-lost-at-cbf16"])
def test_rank_deficient_input_is_not_a_valid_solution(offset):
    h = np.array([[1, 1], [1, 1 + offset]], dtype=np.complex128)
    y = np.array([[3, 3 + 2 * offset]], dtype=np.complex128)
    if offset:
        assert np.isfinite(solve_reference(h, y).condition)
    else:
        with pytest.raises(ValueError, match="rank deficient"):
            solve_reference(h, y)
        # For a 2x2 matrix the cutoff is twice eps64 times the largest singular value.
        cutoff = 2 * np.finfo(np.float64).eps
        with pytest.raises(ValueError, match="rank deficient"):
            solve_reference(np.diag([1, cutoff]), y)
        assert np.isfinite(solve_reference(np.diag([1, 2 * cutoff]), y).condition)
    with pytest.raises(ValueError, match="rank deficient"):
        solve_reference(quantized(h), quantized(y))
    symbols, noise = detect(h, y)
    np.testing.assert_array_equal(symbols, 0)
    assert np.isposinf(noise).all()


@pytest.mark.parametrize("gain,variance", [(np.nan, 0.125), (1, 0), (1, -1)])
def test_invalid_channel_or_variance_is_an_erasure(gain, variance):
    h = np.array([[gain]], dtype=np.complex128)
    y = np.ones((1, 1), dtype=np.complex128)
    if not np.isfinite(gain):
        with pytest.raises(ValueError, match="nonfinite"):
            solve_reference(h, y)
        with pytest.raises(ValueError, match="nonfinite"):
            solve_reference(y, h)
    symbols, noise = detect(h, y, variance)
    np.testing.assert_array_equal(symbols, 0)
    assert np.isposinf(noise).all()
