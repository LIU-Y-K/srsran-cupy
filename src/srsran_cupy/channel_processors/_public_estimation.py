"""9 号接收链到 5 号公开信道估计/均衡接口的设备端适配。"""

from ..common.backend import GPU, xp
from .. import channel_estimation


if GPU:
    # 单端口无需跨端口归约。多端口仍沿用 CuPy 原来的求和次序。
    _mask_siso = xp.ElementwiseKernel(
        'complex64 h, float32 tiny', 'complex64 out',
        'float p = powf(abs(h), 2.0f); '
        'out = isfinite(p) && p > tiny ? h : complex<float>(0, 0);',
        'group9_mask_siso')
    _mask_simo = xp.ElementwiseKernel(
        'complex64 h, float32 p, float32 tiny', 'complex64 out',
        'out = isfinite(p) && p > tiny ? h : complex<float>(0, 0);',
        'group9_mask_simo')
    # 只回读一个状态字。按端口广播噪声，不复制整张网格。
    _estimate_flags = xp.ReductionKernel(
        'complex64 h, float32 noise', 'int32 flags',
        '((!isfinite(h.real()) || !isfinite(h.imag())) ? 1 : 0) | '
        '((abs(h) > 0.0f) ? 2 : 0) | ((!isfinite(noise) || noise <= 0.0f) ? 4 : 0)',
        'a | b', 'flags = a', '0', 'group9_estimate_flags')


def estimate(grid, cfg, pilots, noise_floor, enable_cbf16=True):
    """传递实际接收网格与已知导频，不改变功率、噪声或导频坐标。"""
    config = channel_estimation.ChannelEstimatorConfig(
        numerology=cfg['numerology'], rb_start=cfg['rb_start'],
        rb_count=cfg['rb_count'], bwp_start_rb=cfg['bwp_start_rb'],
        start_symbol=cfg['start_symbol'], nof_symbols=cfg['nof_symbols'],
        dmrs_symbols=tuple(cfg['dmrs_symbols']), noise_floor=noise_floor,
        enable_cbf16=enable_cbf16)
    result = channel_estimation.estimate_channel(
        grid, pilots.reshape(len(cfg['dmrs_symbols']), 6 * cfg['rb_count']), config)
    h = result.channel_estimates
    noise = result.noise_variances
    if (not isinstance(h, xp.ndarray) or h.dtype != xp.complex64
            or h.shape != (grid.shape[0], 1, *grid.shape[1:])):
        raise ValueError('public channel estimator returned an invalid channel tensor')
    if (not isinstance(noise, xp.ndarray) or noise.dtype != xp.float32
            or noise.shape != (grid.shape[0],)):
        raise ValueError('public channel estimator returned invalid port noise')
    if GPU:
        flags = int(_estimate_flags(h, noise[:, None, None, None]))
        valid_channel = (flags & 3) == 2
        valid_noise = not (flags & 4)
    else:
        valid_channel = bool(xp.all(xp.isfinite(h))) and bool(xp.any(xp.abs(h) > 0))
        valid_noise = bool(xp.all(xp.isfinite(noise) & (noise > 0)))
    if not valid_channel:
        raise ValueError('public channel estimator returned no usable finite channel')
    if not valid_noise:
        raise ValueError('public channel estimator returned nonpositive or nonfinite noise')
    return result


def _mask_channel(channel):
    # 9 号原判据在 float32 中计算，公开均衡器内部使用 float64。
    # 在接口边界保留原擦除门限，避免极小/溢出功率被视为可用 RE。
    tiny = xp.finfo(xp.float32).tiny
    if GPU and channel.shape[0] == 1:
        return _mask_siso(channel, tiny)
    power = xp.sum(xp.abs(channel) ** 2, axis=0)
    if GPU:
        return _mask_simo(channel, power, tiny)
    valid = xp.isfinite(power) & (power > tiny)
    return xp.where(valid[None, :], channel, xp.complex64(0))


def equalize(data, channel, noise):
    """单层 ZF，采用公开接口返回的符号和等效噪声；错误直接传播。"""
    channel = _mask_channel(channel)
    symbols, variance = channel_estimation.equalize(
        data, channel[:, None, :], noise, algorithm='ZF', tx_scaling=1.0)
    shape = (1, data.shape[-1])
    if (not isinstance(symbols, xp.ndarray) or symbols.dtype != xp.complex64
            or symbols.shape != shape or not isinstance(variance, xp.ndarray)
            or variance.dtype != xp.float32 or variance.shape != shape):
        raise ValueError('public equalizer returned invalid single-layer arrays')
    return xp.ascontiguousarray(symbols[0]), xp.ascontiguousarray(variance[0])
