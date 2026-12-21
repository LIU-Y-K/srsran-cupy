"""用选定的 NumPy/CuPy 后端完成加扰、QAM、LLR 量化和 BF16 舍入。

迁移自本地 channel_processors_交付/src/rfai_sch/modem.py，沿用项目 AGPL-3.0 许可。
两端的 Gold 序列由 4 号提供，2 号使用外部序列加扰和解扰。"""

import math
from threading import local

from ..common.backend import GPU, xp as cp
from ..modulation import (
    DemodulationMapper, Descrambler, ModulationMapper, ModulationScheme, Scrambler,
)

from ..sequences import gold_bits as _public_gold_bits

_QM = {'QPSK': 2, '16QAM': 4, '64QAM': 6, '256QAM': 8}
_adapters = local()


def _mapper(factory):
    """每个线程只保留当前设备、当前流的一组正式对象，不保存输入或结果。"""
    if not GPU:
        return factory()
    stream = cp.cuda.get_current_stream()
    device = cp.cuda.Device().id
    if (getattr(_adapters, 'stream', None) is not stream
            or _adapters.device != device):
        _adapters.instances = {}
        _adapters.stream = stream
        _adapters.device = device
    # 对象构造包含星座表或跳步表的生成，按需初始化，实调方法仍逐块执行。
    instances = _adapters.instances
    if factory not in instances:
        instances[factory] = factory()
    return instances[factory]


if GPU:
    _finite_complex = cp.ReductionKernel(
        'complex64 x', 'int32 ok', 'isfinite(x.real()) && isfinite(x.imag())',
        'a & b', 'ok = a', '1', 'group9_finite_complex')
    _binary = cp.ReductionKernel(
        'uint8 x', 'int32 ok', 'int(x <= 1)', 'a & b', 'ok = a', '1', 'group9_binary')
    _scramble_flags = cp.ReductionKernel(
        'T value, uint8 gold, int32 lo, int32 hi', 'int32 flags',
        '(gold > 1 ? 1 : 0) | ((int(value) < lo || int(value) > hi) ? 2 : 0)',
        'a | b', 'flags = a', '0', 'group9_scramble_flags')
    # 物理 LLR 与有效方差共用一次读取，保留原 float32 乘法次序。
    _qpsk_physical = cp.ElementwiseKernel(
        'complex64 z, float32 var, float32 gain', 'complex64 pair, float32 noise',
        '''
        noise = isfinite(var) && var > 0.0f ? var : __int_as_float(0x7f800000);
        float inv = 1.0f / noise;
        pair = complex<float>(gain * z.real() * inv, gain * z.imag() * inv);
        ''', 'group9_qpsk_physical')
    _round_words = cp.ElementwiseKernel(
        'uint32 bits', 'uint32 rounded',
        'rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;',
        'group9_bf16_words')


def require_array(value, dtype, ndim=1, name='array'):
    if not isinstance(value, cp.ndarray) or value.dtype != cp.dtype(dtype) or value.ndim != ndim:
        raise TypeError(f'{name} must be selected-backend {cp.dtype(dtype)} with ndim={ndim}')
    return value


def gold_bits(c_init, length):
    """调用公共 Gold 生成器，并保持 9 号的范围和返回类型检查。"""
    if type(c_init) is not int or not 0 <= c_init < 2**31 or type(length) is not int or not 0 <= length <= 2**30:
        raise ValueError('invalid Gold initialization/length')
    out = _public_gold_bits(c_init, length)
    require_array(out, cp.uint8, name='public Gold output')
    if out.size != length:
        raise ValueError('public Gold output has wrong length')
    return out


def _all_finite(values):
    if GPU and values.size:
        return bool(_finite_complex(values))
    return bool(cp.all(cp.isfinite(values)))


def _binary_bits(bits):
    if GPU and bits.size:
        return bool(_binary(bits))
    return not bool(cp.any(bits > 1))


def modulate(bits, modulation):
    require_array(bits, cp.uint8, name='bits')
    if modulation not in _QM:
        raise NotImplementedError('unsupported modulation')
    qm = _QM[modulation]
    if bits.size % qm or not _binary_bits(bits):
        raise ValueError('bits must be 0/1 and divisible by Qm')
    return _mapper(ModulationMapper).modulate(bits, ModulationScheme(qm))


def _check_pair(values, gold, lo, hi, message):
    require_array(gold, cp.uint8, name='gold')
    if gold.size != values.size:
        raise ValueError('gold must contain 0/1 and match the input length')
    if GPU:
        # 同时校验两组输入，只回读状态字，仍先报告 Gold 错误。
        flags = int(_scramble_flags(values, gold, cp.int32(lo), cp.int32(hi))) if values.size else 0
        bad_gold, bad_values = flags & 1, flags & 2
    else:
        bad_gold = cp.any(gold > 1)
        bad_values = cp.any((values < lo) | (values > hi))
    if bad_gold:
        raise ValueError('gold must contain 0/1 and match the input length')
    if bad_values:
        raise ValueError(message)


def scramble_bits(bits, gold):
    """由正式 2 号接口加扰，外部 Gold 序列仍由 4 号模块提供。"""
    require_array(bits, cp.uint8, name='bits')
    _check_pair(bits, gold, 0, 1, 'bits must contain 0/1')
    return _mapper(Scrambler).scramble_bits(bits, sequence=gold)


def descramble_llr(llr, gold):
    """由正式 2 号接口翻转 int8 LLR 符号，保持原有有限范围。"""
    require_array(llr, cp.int8, name='llr')
    _check_pair(llr, gold, -120, 120, 'LLR must be within the finite range [-120, 120]')
    return _mapper(Descrambler).descramble_soft(llr, sequence=gold)


def public_soft_demodulate(symbols, variance, modulation):
    """返回真实 QPSK float32 LLR 与正式解调器产生的 int8 LLR。

    正式接口仅返回量化值，物理 LLR 保留独立解析公式，不能反量化重建。
    由公共解调器统一处理量化与舍入；范围仍为 +/-24 到 +/-120。
    更高阶 QAM 的旧分段 LLR 量纲尚未映射到正式接口，必须由调用端保留。
    """
    require_array(symbols, cp.complex64, name='symbols')
    if modulation != 'QPSK':
        raise NotImplementedError('public soft-demodulation bridge supports QPSK only')
    if isinstance(variance, cp.ndarray):
        if variance.dtype != cp.float32 or variance.shape not in ((), symbols.shape):
            raise TypeError('variance must be float32 scalar or per-symbol selected-backend array')
        noise = variance
    elif isinstance(variance, (int, float)):
        noise = cp.asarray(variance, dtype=cp.float32)
    else:
        raise TypeError('invalid variance')
    # 接收链将非正或非有限方差视为擦除，尤其保留 DC 的 +inf 方差语义。
    if GPU:
        if not _all_finite(symbols):
            raise ValueError('invalid symbols or noise variance')
        pair, noise = _qpsk_physical(symbols, noise, cp.float32(2 * math.sqrt(2)))
        floating = pair.view(cp.float32)
    else:
        valid = cp.isfinite(noise) & (noise > 0)
        safe_noise = cp.where(valid, noise, cp.float32(cp.inf))
        floating = demap(symbols, safe_noise, modulation)
        noise = cp.ascontiguousarray(cp.broadcast_to(safe_noise, symbols.shape))
    quantized = _mapper(DemodulationMapper).demodulate_soft(
        symbols, noise, ModulationScheme.QPSK)
    return floating, cp.ascontiguousarray(quantized)


def demap(symbols, noise_var, modulation):
    """QPSK 软解调，返回 float32 LLR；正值表示比特 0，当前不支持更高阶 QAM。"""
    require_array(symbols, cp.complex64, name='symbols')
    if modulation != 'QPSK':
        raise NotImplementedError('reference demapper currently supports QPSK only')
    if isinstance(noise_var, cp.ndarray):
        if noise_var.dtype != cp.float32 or noise_var.shape not in ((), symbols.shape):
            raise TypeError('noise_var must be float32 scalar or per-symbol selected-backend array')
        var = noise_var
    elif isinstance(noise_var, (int, float)):
        var = cp.asarray(noise_var, dtype=cp.float32)
    else:
        raise TypeError('invalid noise_var')
    # 非负判据同时排除 NaN，并保留正无穷作为擦除。仅回读最终校验结果。
    if not bool(cp.all(var >= 0) & cp.all(cp.isfinite(symbols))):
        raise ValueError('invalid symbols or noise variance')
    inv = cp.where(var > 0, 1/cp.where(var > 0, var, cp.float32(1)), cp.float32(0))
    out = cp.empty((symbols.size, 2), cp.float32)
    gain = cp.float32(2*math.sqrt(2))
    out[:,0] = gain * symbols.real * inv
    out[:,1] = gain * symbols.imag * inv
    return out.ravel()


def quantize_reference_llr(llr_float, modulation):
    """按参考 QPSK 范围 +/-24 缩放到 int8 的 +/-120，半整数向远离零的方向舍入。"""
    require_array(llr_float, cp.float32, name='llr_float')
    if modulation != 'QPSK':
        raise NotImplementedError('reference LLR scaling is frozen for QPSK only')
    if bool(cp.any(cp.isnan(llr_float))):
        raise ValueError('NaN LLR')
    scaled = cp.clip(llr_float, -24, 24) * cp.float32(120/24)
    return (cp.sign(scaled)*cp.floor(cp.abs(scaled)+cp.float32(0.5))).astype(cp.int8)


def hard_bits(llr):
    """按 LLR 判决 uint8 比特；沿用参考约定，LLR 为零时判为 1。"""
    if not isinstance(llr, cp.ndarray) or llr.dtype not in (cp.float32, cp.int8):
        raise TypeError('LLR must be selected-backend float32 or int8')
    return (llr <= 0).astype(cp.uint8)


def bf16_compatible(values):
    """将各 float32 分量按 nearest even 舍入到 BF16 精度，返回时保持原存储 dtype。"""
    if not isinstance(values, cp.ndarray) or values.dtype not in (cp.float32, cp.complex64):
        raise TypeError('BF16 adapter requires selected-backend float32/complex64')
    contiguous = cp.ascontiguousarray(values)
    raw = contiguous.view(cp.float32).view(cp.uint32)
    if GPU:
        rounded = _round_words(raw)
    else:
        rounded = (raw + cp.uint32(0x7fff) + ((raw >> 16) & 1)) & cp.uint32(0xffff0000)
    return rounded.view(cp.float32).view(values.dtype).reshape(values.shape)
