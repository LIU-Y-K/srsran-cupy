"""Deterministic, finite-record waveform channel (RFC 0006)."""
import math
from numbers import Integral, Real

from ..common.backend import GPU, xp


def _array(name, value, ndim):
    if not isinstance(value, xp.ndarray) or value.dtype != xp.complex64:
        raise TypeError(f'{name} must be a complex64 array on the selected backend')
    if value.ndim != ndim or not value.size:
        raise ValueError(f'{name} must have {ndim} nonempty axes')
    if GPU and value.device.id != xp.cuda.runtime.getDevice():
        raise ValueError(f'{name} must be on the current device')


def _samples(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError('delays and timing_samples must be host integers')
    return int(value)


def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f'{name} must be a real host scalar')
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return float(value)


def apply_channel(tx, taps, *, delays, sample_rate_hz, timing_samples=0,
                  cfo_hz=0, phase_rad=0, noise=None):
    """Map complex64 tx[P,T] through static taps[D,Rx,P] to a fresh [Rx,T].

    delays is a host sequence of increasing integer samples starting at zero.
    Positive timing shifts the signal right. Outside the record tx is zero.
    Rotate from sample zero (including CP), then add pre-scaled noise[Rx,T].
    No state, random draws, power normalization or synchronization across calls.
    """
    _array('tx', tx, 2)
    _array('taps', taps, 3)
    paths, receivers, ports = taps.shape
    length = tx.shape[1]
    if tx.shape[0] != ports:
        raise ValueError('taps must have one column per transmit port')
    if noise is not None:
        _array('noise', noise, 2)
        if noise.shape != (receivers, length):
            raise ValueError('noise must match [Rx,T] without broadcasting')

    fs = _finite('sample_rate_hz', sample_rate_hz)
    if fs <= 0:
        raise ValueError('sample_rate_hz must be positive')
    cfo = _finite('cfo_hz', cfo_hz)
    phase = _finite('phase_rad', phase_rad)
    timing = _samples(timing_samples)
    if GPU and isinstance(delays, xp.ndarray):
        raise TypeError('delays must be a host sequence')
    delays = tuple(_samples(d) for d in delays)
    if len(delays) != paths or delays[0] != 0 or any(a >= b for a, b in zip(delays, delays[1:])):
        raise ValueError('expected one strictly increasing delay per tap, starting at zero')
    if timing <= -length or timing + delays[-1] >= length:
        raise ValueError('each total delay must have magnitude less than T')

    rx = xp.zeros((receivers, length), dtype=xp.complex64)
    for i, delay in enumerate(delays):
        # Intersect the shifted source with [0,T); never wrap across the edges.
        shift = delay + timing
        start, stop = max(0, shift), min(length, length + shift)
        source = tx[:, start - shift:stop - shift]
        # Orin NX may fail to create a cuBLAS handle (CUBLAS_STATUS_ALLOC_FAILED),
        # so mix the few ports by broadcasting instead of matmul, as precoding does.
        for port in range(ports):
            rx[:, start:stop] += taps[i, :, port, None] * source[port]

    # Reducing a large initial phase modulo rounded 2*pi loses precision.
    # Keep it separate so that adding the ramp cannot swallow small increments.
    initial = complex(math.cos(phase), math.sin(phase))
    if cfo:
        step = math.tau * (math.remainder(cfo, fs) / fs)
        angle = step * xp.arange(length, dtype=xp.float64)
        rx *= (initial * xp.exp(1j * angle)).astype(xp.complex64)
    elif phase:
        rx *= xp.complex64(initial)
    if noise is not None:
        rx += noise
    return rx
