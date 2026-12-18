"""RFC 0006: scalar reference, waveform boundary cases and actual OFDM windows."""
import ast
import cmath
import inspect
import math

import numpy as np
import pytest

from srsran_cupy.common.backend import xp, to_host
from srsran_cupy.lower_phy import channel as channel_module
from srsran_cupy.lower_phy import (OfdmDemodulator, OfdmModulator, apply_channel,
                                    demodulate_grid, modulate_grid)


def _reference(tx, taps, delays, timing, fs, cfo, phase, noise):
    # Independent scalar convolution and oscillator, no array shifting or matmul.
    out = np.empty(noise.shape, np.complex128)
    for n in range(tx.shape[1]):
        rotation = cmath.exp(1j * (phase + math.tau * cfo * n / fs))
        for r in range(taps.shape[1]):
            value = 0j
            for i, delay in enumerate(delays):
                k = n - delay - timing
                if 0 <= k < tx.shape[1]:
                    for p in range(tx.shape[0]):
                        value += complex(taps[i, r, p]) * complex(tx[p, k])
            out[r, n] = rotation * value + noise[r, n]
    return out


@pytest.mark.parametrize('timing', [-7, -2, 0, 5])
def test_mimo_replay(timing):
    rng = np.random.default_rng(2401)

    def samples(shape):
        return (rng.uniform(-0.5, 0.5, shape) + 1j * rng.uniform(-0.5, 0.5, shape)).astype(np.complex64)

    # Non-square, different receiver noise, strided inputs and both shift signs.
    tx, taps, noise = samples((2, 514)), samples((2, 3, 2)), samples((3, 257))
    noise *= np.array([0, 0.01, 0.2], np.float32)[:, None]
    expected = _reference(tx[:, ::2], taps, [0, 4], timing, 7.68e6, -37000, 0.25, noise)
    inputs = [xp.asarray(a.copy()) for a in (tx, taps, noise)]
    rx = apply_channel(inputs[0][:, ::2], inputs[1], delays=(0, 4), timing_samples=timing,
                       sample_rate_hz=7.68e6, cfo_hz=-37000, phase_rad=0.25, noise=inputs[2])
    assert isinstance(rx, xp.ndarray) and rx.dtype == xp.complex64 and rx.flags.c_contiguous
    assert rx.shape == (3, 257)
    np.testing.assert_allclose(to_host(rx), expected, atol=1e-5, rtol=1e-5)
    rx.fill(0)
    for actual, original in zip(inputs, (tx, taps, noise)):
        np.testing.assert_array_equal(to_host(actual), original)


@pytest.mark.parametrize('offset, expected', [(1, [0, 1, 2, 3]), (-1, [2, 3, 4, 0]),
                                             (3, [0, 0, 0, 1]), (-3, [4, 0, 0, 0])])
def test_zero_padding(offset, expected):
    tx = xp.asarray([[1, 2, 3, 4]], dtype=xp.complex64)
    rx = apply_channel(tx, xp.ones((1, 1, 1), xp.complex64), delays=[0],
                       sample_rate_hz=1, timing_samples=offset)
    np.testing.assert_array_equal(to_host(rx), [expected])


def test_identity_and_independent_results():
    tx = xp.asarray([[1, 0, 0, 0], [0, 1j, 0, 0]], dtype=xp.complex64)
    taps = xp.eye(2, dtype=xp.complex64)[None]
    saved = to_host(tx).copy()
    first = apply_channel(tx, taps, delays=[0], sample_rate_hz=1)
    second = apply_channel(tx, taps, delays=[0], sample_rate_hz=1, timing_samples=1)
    second.fill(0)
    np.testing.assert_array_equal(to_host(first), saved)
    first.fill(0)
    np.testing.assert_array_equal(to_host(tx), saved)


def test_two_tap_impulse():
    tx = xp.asarray([[1, 0, 0, 0]], dtype=xp.complex64)
    taps = xp.asarray([1, 0.25j], dtype=xp.complex64)[:, None, None]
    rx = apply_channel(tx, taps, delays=[0, 2], sample_rate_hz=1)
    np.testing.assert_array_equal(to_host(rx), [[1, 0, 0.25j, 0]])


def test_rotation_precedes_noise_and_crosses_cp():
    tx = xp.ones((1, 7680), xp.complex64)
    taps = xp.ones((1, 1, 1), xp.complex64)
    rx = apply_channel(tx, taps, delays=[0], sample_rate_hz=1, phase_rad=math.pi / 2, noise=tx)
    np.testing.assert_allclose(to_host(rx), 1 + 1j, atol=1e-6)
    for period in (4, 7):
        rx = apply_channel(tx, taps, delays=[0], sample_rate_hz=period, cfo_hz=1)
        # Sample 552 starts the second symbol at mu=0, N=512. 552 % 7 is 6.
        expected = np.exp(2j * np.pi * (np.arange(7680) % period) / period)
        np.testing.assert_allclose(to_host(rx[0]), expected, atol=1e-6)


def test_ofdm_mimo_phase_and_bin_order():
    rng = np.random.default_rng(2402)
    grid = rng.choice([1, -1, 1j, -1j], size=(2, 14, 312)).astype(np.complex64)
    taps = np.array([[[1, 0.5j], [-0.25, 1]], [[0.25j, 0], [0.125, -0.5j]]], np.complex64)
    tx = modulate_grid(OfdmModulator(0, 26, 512), xp.asarray(grid))
    rx = apply_channel(tx, xp.asarray(taps), delays=[0, 24], sample_rate_hz=7680000,
                       phase_rad=math.pi / 2)
    result = demodulate_grid(OfdmDemodulator(0, 26, 512, scale=1/512, window_offset=12), rx)
    # Independent frequency-domain transfer, using signed grid coordinates.
    ramp = np.exp(-2j * np.pi * np.arange(-156, 156) * 24 / 512)
    response = 1j * (taps[0, :, :, None] + taps[1, :, :, None] * ramp)
    expected = np.einsum('rpk,psk->rsk', response, grid)
    np.testing.assert_allclose(to_host(result), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('advance', [12, 13, 18])
def test_cp_boundary(advance):
    # DC only: first symbol is 1 everywhere in time; second is zero.
    grid = xp.zeros((1, 14, 312), dtype=xp.complex64)
    grid[0, 0, 156] = 1
    tx = modulate_grid(OfdmModulator(0, 26, 512), grid)
    taps = xp.ones((2, 1, 1), dtype=xp.complex64)
    rx = apply_channel(tx, taps, delays=[0, 24], sample_rate_hz=7680000)
    result = demodulate_grid(OfdmDemodulator(0, 26, 512, scale=1/512, window_offset=advance), rx)
    # Each sample beyond the 36-point CP contributes exactly 1/N to the next DC.
    expected = max(0, 24 + advance - 36) / 512
    np.testing.assert_allclose(to_host(result)[0, 1, 156], expected, atol=1e-6)


@pytest.mark.parametrize('phase', [1e12, 1e16, -1e16])
@pytest.mark.parametrize('cfo', [0, 1], ids=['constant', 'quarter-rate'])
def test_large_initial_phase(phase, cfo):
    tx = xp.ones((1, 4), dtype=xp.complex64)
    taps = xp.ones((1, 1, 1), dtype=xp.complex64)
    rx = apply_channel(tx, taps, delays=[0], sample_rate_hz=4, cfo_hz=cfo, phase_rad=phase)
    # Exact quarter-turns: no modulo or addition to the large angle in the oracle.
    expected = cmath.exp(1j * phase) * np.array([1, 1j, -1, -1j]) ** cfo
    np.testing.assert_allclose(to_host(rx[0]), expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize('options', [
    pytest.param({'sample_rate_hz': 0}, id='fs-zero'),
    pytest.param({'sample_rate_hz': np.inf}, id='fs-inf'),
    pytest.param({'phase_rad': np.nan}, id='phase-nan'),
    pytest.param({'cfo_hz': -np.inf}, id='cfo-negative-inf'),
    pytest.param({'timing_samples': 1.5}, id='timing-fraction'),
    pytest.param({'timing_samples': True}, id='timing-bool'),
    pytest.param({'timing_samples': -4}, id='timing-before-record'),
    pytest.param({'timing_samples': 2}, id='timing-last-tap-outside'),
    pytest.param({'delays': []}, id='delay-empty'),
    pytest.param({'delays': [0]}, id='delay-count'),
    pytest.param({'delays': [1, 2]}, id='delay-start'),
    pytest.param({'delays': [0, 0]}, id='delay-duplicate'),
    pytest.param({'delays': [0, -1]}, id='delay-decreasing'),
    pytest.param({'delays': [0, 2.0]}, id='delay-float'),
])
def test_invalid_config(options):
    config = dict(delays=(0, 2), sample_rate_hz=1)
    config.update(options)
    with pytest.raises((TypeError, ValueError)):
        apply_channel(xp.ones((1, 4), xp.complex64), xp.ones((2, 1, 1), xp.complex64), **config)


def test_reject_broadcast_or_wrong_dtype():
    tx = xp.zeros((1, 4), xp.complex64)
    taps = xp.ones((1, 2, 1), xp.complex64)
    for x, h, w in [(tx[0], taps, None), (tx[:, :0], taps, None), (tx, taps[0], None),
                    (tx.real, taps, None), (tx, taps.real, None), (tx, taps, tx),
                    (tx, taps, xp.zeros((2, 4), xp.float32)), (tx, taps.transpose(0, 2, 1), None)]:
        with pytest.raises((TypeError, ValueError)):
            apply_channel(x, h, delays=[0], sample_rate_hz=1, noise=w)


@pytest.mark.parametrize('rb, size', [(26, 512), (270, 4096)])
def test_slot_noise_replay(rb, size):
    # RFC 0005 SISO geometry with synthetic data, not a processor or BLER test.
    rng = np.random.default_rng(2401)
    grid = rng.choice([1, -1, 1j, -1j], size=(1, 14, 12 * rb)).astype(np.complex64)
    tx = modulate_grid(OfdmModulator(0, rb, size), xp.asarray(grid))
    assert tx.shape == (1, 15 * size)
    taps = xp.ones((1, 1, 1), xp.complex64)
    clean = apply_channel(tx, taps, delays=(0,), sample_rate_hz=size * 15000)
    np.testing.assert_array_equal(to_host(clean), to_host(tx))
    # Pre-scaled time-domain complex AWGN, variance 1. No backend RNG required.
    noise = ((rng.standard_normal(tx.shape) + 1j * rng.standard_normal(tx.shape))
             / math.sqrt(2)).astype(np.complex64)
    rx = apply_channel(tx, taps, delays=(0,), sample_rate_hz=size * 15000, noise=xp.asarray(noise))
    got = demodulate_grid(OfdmDemodulator(0, rb, size, scale=1 / size), rx)
    # Remove CP independently: mu=0 has two equal half-slots with a long first CP.
    symbols = []
    start = 0
    for symbol in range(14):
        start += size * (160 if symbol in (0, 7) else 144) // 2048
        symbols.append(noise[0, start:start + size])
        start += size
    bins = np.arange(-6 * rb, 6 * rb)
    noise_re = np.fft.fft(symbols, axis=1)[:, bins] / size
    np.testing.assert_allclose(to_host(got), grid + noise_re, atol=1e-5, rtol=1e-5)


def test_no_cublas_path():
    # Orin NX can fail to create a cuBLAS handle; keep port mixing elementwise.
    tree = ast.parse(inspect.getsource(channel_module))
    banned = {'matmul', 'dot', 'vdot', 'einsum', 'tensordot', 'inner'}
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.MatMult)
                or isinstance(n, ast.Attribute) and n.attr in banned]
