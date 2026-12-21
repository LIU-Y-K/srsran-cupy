"""Constant SISO channel with two DMRS symbols and exact dyadic data."""
from functools import partial


def workloads(xp):
    import numpy as np
    from srsran_cupy import channel_estimation as ce

    cfg = ce.ChannelEstimatorConfig(rb_count=4, dmrs_symbols=(2, 11), noise_floor=0.125)
    rng = np.random.default_rng(51221)
    word = xp.asarray(rng.choice([1, -1, 1j, -1j], (1, 14, 48)), dtype=xp.complex64)
    pilots = word[:, [2, 11], ::2].copy()
    grid = word * xp.complex64(1j)
    channel = xp.full((1, 1, 14, 48), 1j, dtype=xp.complex64)
    noise = xp.asarray([0.125], dtype=xp.float32)

    def estimate():
        result = ce.estimate_channel(grid, pilots, cfg)
        return result.channel_estimates, result.noise_variances

    def check_estimate(out):
        xp.testing.assert_allclose(out[0], channel, rtol=1e-5, atol=1e-5)
        xp.testing.assert_allclose(out[1], noise, rtol=1e-5, atol=1e-5)

    def check_equalized(out):
        xp.testing.assert_array_equal(out[0], word)
        xp.testing.assert_array_equal(out[1], xp.full(word.shape, 0.125, dtype=xp.float32))

    inputs = grid, channel, noise
    yield "SISO 4 RB", [4, 2, 11, 0.125], {
        "estimate_channel": ((grid, pilots), estimate, check_estimate),
        "equalize_zf": (inputs, partial(ce.equalize, *inputs, algorithm="ZF"), check_equalized),
        "equalize_mmse": (inputs, partial(ce.equalize, *inputs, algorithm="MMSE"), check_equalized),
    }
