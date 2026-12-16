"""Group 8 layer mapping and precoding through group 5 DMRS estimation and equalization."""
from types import SimpleNamespace

import numpy as np
import pytest

from srsran_cupy import channel_estimation as ce, precoding
from srsran_cupy.common.backend import to_host, xp


def check_array(array, shape, dtype):
    assert isinstance(array, xp.ndarray)
    assert array.shape == shape and array.dtype == dtype
    if xp.__name__ == "cupy":
        assert array.device.id == xp.cuda.runtime.getDevice()


def link_matrices(n_layers, n_ports, n_rx):
    # Dyadic coefficients keep the transmitted grid exactly representable in cbf16.
    # Use a complex scalar even for SISO to expose an accidental conjugate transpose.
    weights = np.array([
        [1 + 0.5j if n_layers == 1 else 1, 1j, -0.5, 0.5 - 0.5j],
        [2, -1, 0.5j, 1],
    ], dtype=np.complex128)[:n_layers, :n_ports]
    physical = np.array([
        [1, 0.5j, 0.25, -0.5j],
        [-0.25, 1, 0.5j, 0.25],
        [0.5j, 0.25, -1, 0.5],
        [0.5, -0.5j, 0.25, 1j],
    ], dtype=np.complex128)[:n_rx, :n_ports]
    return weights, physical


def run_link(n_layers, n_ports, n_rx, algorithm):
    """Keep every inter-module array on the requested backend."""
    assert ce.is_supported(algorithm, n_rx, n_layers)
    assert ce.is_supported("MMSE", n_rx, n_layers) == (n_layers == 1)
    cfg = ce.ChannelEstimatorConfig(rb_count=2, dmrs_symbols=(2, 11), noise_floor=0.125)
    symbols, carriers = 14, 24
    size = symbols * carriers
    index = xp.arange(n_layers * size, dtype=xp.int32)
    word = ((index % 5 - 2) + 1j * (index % 7 - 3)).astype(xp.complex64)
    pilots = xp.ones((n_layers, 2, carriers // 2), dtype=xp.complex64)
    if n_layers == 2:
        pilots[1, :, 1::2] = -1
    for i, symbol in enumerate(cfg.dmrs_symbols):
        word.reshape(symbols, carriers, n_layers)[symbol, ::2] = pilots[:, i].T

    w, h = link_matrices(n_layers, n_ports, n_rx)
    original = word.copy()
    layers = precoding.map_layers([word], num_layers=n_layers)
    check_array(layers, (n_layers, size), xp.complex64)
    weights = precoding.PrecodingWeightMatrix(n_layers, n_ports, xp.asarray(w, dtype=xp.complex64))
    check_array(weights.data, (n_layers, n_ports), xp.complex64)
    ports = precoding.apply_precoding(layers, weights)
    check_array(ports, (n_ports, size), xp.complex64)

    # Transmit the actual precoded ports including pilots, without a host round trip.
    physical = xp.asarray(h, dtype=xp.complex64)
    rx = xp.sum(physical[:, :, None] * ports[None, :, :], axis=1)
    grid = rx.reshape(n_rx, symbols, carriers)
    check_array(grid, (n_rx, symbols, carriers), xp.complex64)
    estimate = ce.estimate_channel(grid, pilots, cfg)
    channel, noise = estimate.channel_estimates, estimate.noise_variances
    check_array(channel, (n_rx, n_layers, symbols, carriers), xp.complex64)
    check_array(noise, (n_rx,), xp.float32)
    check_array(estimate.cfo_normalized, (n_rx, n_layers), xp.float32)

    equalized, variances = ce.equalize(grid, channel, noise, algorithm=algorithm)
    check_array(equalized, (n_layers, symbols, carriers), xp.complex64)
    check_array(variances, equalized.shape, xp.float32)
    flat = equalized.reshape(n_layers, size)
    recovered, = precoding.demap_layers(flat, num_codewords=1, input_layout="layer_first")
    check_array(recovered, word.shape, xp.complex64)

    # Non-contiguous, non-monotonic data REs. Preserve order through demapping.
    re = xp.asarray([size - 1, 1, 43, 0, 99], dtype=xp.int32)
    selected, selected_noise = ce.equalize(rx[:, re], channel.reshape(n_rx, n_layers, size)[:, :, re],
                                            noise, algorithm=algorithm)
    check_array(selected, (n_layers, re.size), xp.complex64)
    check_array(selected_noise, selected.shape, xp.float32)
    selected_word, = precoding.demap_layers(selected, num_codewords=1, input_layout="layer_first")
    check_array(selected_word, (n_layers * re.size,), xp.complex64)
    return SimpleNamespace(word=original, pilots=pilots, re=re, layers=layers, ports=ports, rx=rx,
                           channel=channel, noise=noise, cfo=estimate.cfo_normalized, equalized=flat,
                           variances=variances, recovered=recovered, selected=selected,
                           selected_noise=selected_noise, selected_word=selected_word)


def symbol_reference(effective, estimated, sent, received):
    """Independent, host-only references with RE first and the layer axis last."""
    # These noiseless links have full column rank and unit symbol gain, including
    # single-layer MMSE. Never use the detected symbols to set their own budget.
    delta = estimated - effective
    assert np.all(np.abs(delta) <= 4 * np.finfo(np.float32).eps), "channel error"
    assert np.all(np.linalg.matrix_rank(estimated) == effective.shape[1])
    inverse = np.linalg.pinv(estimated)
    reference = (inverse @ received[..., None])[..., 0]
    propagation = -(inverse @ (delta @ sent[..., None]))[..., 0]

    # Short complex dot products plus the 1x1 / 2x2 solve. Allow for
    # normal-equation conditioning, then one round-to-nearest complex64 store.
    rx, layers = effective.shape
    n = 8 * (rx + layers + 2)
    u64 = np.finfo(np.float64).eps / 2
    gamma = n * u64 / (1 - n * u64)
    scale = np.maximum(1.0, np.linalg.norm(sent, axis=1))
    arithmetic = (2 * gamma * np.linalg.cond(estimated)**2 * scale)[:, None]
    assert np.all(np.isfinite(arithmetic))
    assert np.all(np.abs(reference - sent - propagation) <= arithmetic)
    u32 = np.finfo(np.float32).eps / 2
    solve_limit = arithmetic + u32 * (np.abs(reference) + arithmetic)
    return reference, solve_limit, np.abs(propagation) + solve_limit


def check_symbols(actual, sent, reference, solve_limit, link_limit):
    for name, expected, limit in (("solve", reference, solve_limit), ("link", sent, link_limit)):
        error = np.abs(actual - expected)
        assert actual.shape == expected.shape == limit.shape
        if not np.all(error <= limit):
            re, layer = np.unravel_index(np.argmax(error - limit), error.shape)
            pytest.fail(f"{name} error at RE index {re}, layer {layer}: "
                        f"{error[re, layer]} > {limit[re, layer]}")


def check_link(n_layers, n_ports, n_rx, algorithm):
    result = run_link(n_layers, n_ports, n_rx, algorithm)
    # Independent complex128 references do not feed the receiver.
    w, h = link_matrices(n_layers, n_ports, n_rx)
    effective = h @ w.T
    assert np.linalg.matrix_rank(effective) == n_layers
    original = to_host(result.word).reshape(-1, n_layers).T.astype(np.complex128)
    np.testing.assert_array_equal(to_host(result.layers), original)
    np.testing.assert_array_equal(to_host(result.ports), w.T @ original)
    np.testing.assert_array_equal(to_host(result.rx), effective @ original)

    # Exact pilot responses before estimation. Phase reconstruction in the
    # frequency smoother uses float32 sin/cos even for a constant channel.
    grid = result.rx.reshape(n_rx, 14, 24)
    expected_h = xp.asarray(effective, dtype=xp.complex64)
    for i, symbol in enumerate((2, 11)):
        expected = xp.sum(expected_h[:, :, None] * result.pilots[None, :, i], axis=1)
        xp.testing.assert_array_equal(grid[:, symbol, ::2], expected)
    xp.testing.assert_allclose(result.channel, xp.broadcast_to(expected_h[:, :, None, None], result.channel.shape),
                               rtol=0, atol=4 * xp.finfo(xp.float32).eps)
    xp.testing.assert_array_equal(result.noise, xp.full(n_rx, 0.125, dtype=xp.float32))

    # Both single-layer methods output unit-gain symbols. For two layers ZF
    # noise gain is the squared row norm of the left inverse, also for Rx > L.
    gain = np.sum(np.abs(np.linalg.pinv(effective)) ** 2, axis=1)
    reference = xp.asarray(0.125 * gain, dtype=xp.float32)
    xp.testing.assert_allclose(result.variances, xp.broadcast_to(reference[:, None, None], result.variances.shape),
                               rtol=1e-6, atol=0)
    xp.testing.assert_array_equal(result.selected_noise, result.variances.reshape(n_layers, -1)[:, result.re])
    xp.testing.assert_array_equal(result.selected, result.equalized[:, result.re])
    xp.testing.assert_array_equal(result.recovered, result.equalized.T.reshape(-1))
    xp.testing.assert_array_equal(result.selected_word, result.selected.T.reshape(-1))

    # Exact equality above ties both demapped words to the corresponding layer
    # outputs. Check their errors independently for the grid and the selected REs.
    estimated = to_host(result.channel).reshape(n_rx, n_layers, -1).transpose(2, 0, 1).astype(np.complex128)
    received = to_host(result.rx).T.astype(np.complex128)
    sent = original.T
    budget = symbol_reference(effective, estimated, sent, received)
    indices = to_host(result.re)
    recovered = to_host(result.recovered).reshape(-1, n_layers)
    selected = to_host(result.selected_word).reshape(-1, n_layers)
    error = np.abs(recovered - sent)
    print(f"L={n_layers} P={n_ports} Rx={n_rx} {algorithm} legacy >1e-6: "
          f"grid={np.count_nonzero(error > 1e-6)}/{error.size}, "
          f"selected={np.count_nonzero(error[indices] > 1e-6)}/{selected.size}, peak={error.max():.9g}")
    check_symbols(recovered, sent, *budget)
    check_symbols(selected, sent[indices], *(field[indices] for field in budget))
    return result


@pytest.mark.integration
def test_precoded_dmrs_and_two_layer_recovery():
    result = check_link(2, 2, 2, "ZF")
    # Preserve the original closed-form 2x2 reference independently of pinv.
    effective = xp.asarray([[0.5, 2 - 0.5j], [-0.25 + 1j, -1.5]], dtype=xp.complex64)
    xp.testing.assert_allclose(result.channel, xp.broadcast_to(effective[:, :, None, None], result.channel.shape),
                               rtol=0, atol=4 * xp.finfo(xp.float32).eps)
    reference = 0.125 * xp.asarray([6.5, 1.3125], dtype=xp.float32) / abs(-0.75 - 2.125j) ** 2
    xp.testing.assert_allclose(result.variances, xp.broadcast_to(reference[:, None, None], result.variances.shape),
                               rtol=1e-6, atol=0)


@pytest.mark.integration
@pytest.mark.parametrize("n_ports,n_rx", [(1, 1), (1, 2), (2, 1), (4, 2)])
@pytest.mark.parametrize("algorithm", ["ZF", "MMSE"])
def test_single_layer_recovery(n_ports, n_rx, algorithm):
    check_link(1, n_ports, n_rx, algorithm)


@pytest.mark.integration
@pytest.mark.parametrize("n_ports,n_rx", [(4, 2), (2, 4), (4, 4)])
def test_two_layer_recovery(n_ports, n_rx):
    check_link(2, n_ports, n_rx, "ZF")


def test_symbol_budget_rejects_inaccurate_estimate_and_solve():
    # A hypothetical detector returning the transmitted value exactly would pass
    # a magnitude-only link check, yet disagree with the actual estimated channel.
    h = np.ones((1, 1), dtype=np.complex128)
    eps = np.finfo(np.float32).eps
    with pytest.raises(AssertionError, match="channel error"):
        symbol_reference(h, h[None] + 8j * eps, h, h)
    budget = symbol_reference(h, h[None] + 2j * eps, h, h)
    with pytest.raises(pytest.fail.Exception, match="solve error"):
        check_symbols(h, h, *budget)
