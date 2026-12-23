"""Two-layer QPSK PDSCH and PUSCH using the public receive chain.

The optional effective channel is already in receive-port/layer coordinates.
The DMRS path has no access to precoding weights or a physical channel.
"""

import math
from dataclasses import asdict
from types import SimpleNamespace

from ..common.backend import xp, GPU
from .. import channel_estimation, precoding
from . import ul
from .api import SchConfig
from ._pilots import generate_dmrs
from .resources import plan_resources
from .modem import gold_bits, public_soft_demodulate, descramble_llr


def _array(value, shape, dtype, name):
    if not isinstance(value, xp.ndarray) or value.dtype != dtype:
        raise TypeError(name + ' must use the selected backend and required dtype')
    if value.shape != shape:
        raise ValueError(name + ' has an invalid shape')
    if GPU and value.device.id != xp.cuda.Device().id:
        raise ValueError(name + ' belongs to another CUDA device')
    return value


def _dc_pilot_input(grid, cfg, plan, pilots, received):
    """给双层上行估计器补齐落在 DC 上的 Type 1 导频，保留原始网格。"""
    dc = cfg.dc_position
    if dc is None:
        return grid, None
    first = 12 * (cfg.bwp_start_rb + cfg.rb_start)
    offset = dc - first
    if not 0 <= offset < 12 * cfg.rb_count or offset % 2:
        return grid, None

    # 相邻导频的第二层 OCC 符号相反，隔两个导频才是相同的层组合。
    # 用第一层参考去除序列相位，按接收端口和 OFDM 符号分别插值。
    _, count, width = pilots.shape
    index = offset // 2
    samples = received.reshape(2, count, width)
    reference = pilots[0]

    def project(j):
        return samples[:, :, j] / reference[:, j]

    if index < 2:
        value = project(index + 2)
    elif index + 2 >= width:
        value = project(index - 2)
    else:
        value = (project(index - 2) + project(index + 2)) * xp.float32(.5)
    replacement = value * reference[:, index]
    estimate_grid = grid.copy()
    symbols = plan.dmrs_l.reshape(count, width)[:, 0]
    estimate_grid[:, symbols, dc] = replacement
    return estimate_grid, replacement


def receive(grid, cfg, *, effective=None, noise_floor=0.125, port_variance=None, uplink=False):
    """Decode a two-Rx/two-layer type-1 ports-0/1 grid.

    Both modes use module 5 ZF and module 8 layer demapping. Symbols and
    variances share RE-major/codeword order. No payload arrays leave the device.
    Only normal CP and QPSK are supported. UL pilots use the CDM2 boost.
    """
    if type(cfg) is not dict:
        raise TypeError('cfg must be an ordinary dict')
    if ul.RADIO - cfg.keys():
        raise ValueError('missing radio configuration fields')
    if uplink:
        geometry = ul.dual_uplink_config(cfg)
        if effective is not None:
            raise ValueError('PUSCH requires DMRS estimation')
    elif cfg['direction'] != 'pdsch':
        raise ValueError('expected direction=pdsch')
    elif (type(cfg['nof_layers']) is not int or cfg['nof_layers'] != 2
          or type(cfg.get('nof_ports')) is not int or cfg['nof_ports'] != 2
          or cfg['modulation'] != 'QPSK' or cfg['dmrs_type'] != 1):
        raise NotImplementedError('requires two layers, two ports, QPSK and type-1 DMRS')
    if any(cfg.get(k, 0.0) != 0.0 for k in ('data_to_sss_db', 'dmrs_to_sss_db')) or cfg.get('ptrs') is not None:
        raise NotImplementedError('requires zero-dB power ratios and no PTRS')
    if type(noise_floor) not in (int, float) or not math.isfinite(noise_floor) or noise_floor <= 0:
        raise ValueError('noise_floor must be finite and positive')
    # Reuse the public radio bounds validation without changing its single-layer
    # contract. Coding receives the original two-layer metadata below.
    radio = {k: cfg[k] for k in ul.RADIO}
    if not uplink:
        geometry = SchConfig.from_dict(dict(radio, nof_layers=1))
    actual = SimpleNamespace(**radio)
    shape = (2, 14, 12 * actual.grid_n_rb)
    _array(grid, shape, xp.complex64, 'grid')
    if not grid.flags.c_contiguous or not bool(xp.all(xp.isfinite(grid))):
        raise ValueError('grid must be contiguous and finite')
    # 和发送端一样将 ReservedRE 转成字典，计算 G 时仍使用实际层数。
    plan = plan_resources(dict(asdict(geometry), nof_layers=actual.nof_layers))
    if effective is not None:
        # 已知信道对照可以逐子载波给出静态频响，噪声使用 DFT 后的复方差。
        dims = (2, 2, shape[2]) if getattr(effective, 'ndim', 0) == 3 else (2, 2)
        _array(effective, dims, xp.complex64, 'effective')
        if not bool(xp.all(xp.isfinite(effective))):
            raise ValueError('effective channel must be finite')
        channel = xp.broadcast_to(effective.reshape(2, 2, 1, -1), (2, 2, *shape[1:])).copy()
        noise = (xp.full(2, noise_floor, dtype=xp.float32) if port_variance is None
                 else _array(port_variance, (2,), xp.float32, 'port variance').copy())
        front = {}
        mode = 'known effective channel'
    else:
        if port_variance is not None:
            raise ValueError('DMRS mode estimates its own port noise')
        pilots = generate_dmrs(cfg).value
        if uplink:
            pilots = pilots * xp.float32(10 ** (3 / 20))
        _array(pilots, (2 * plan.dmrs_l.size,), xp.complex64, 'DMRS reference')
        pilots = pilots.reshape(2, len(cfg['dmrs_symbols']), 6 * cfg['rb_count'])
        config = channel_estimation.ChannelEstimatorConfig(
            numerology=cfg['numerology'], rb_start=cfg['rb_start'],
            rb_count=cfg['rb_count'], bwp_start_rb=cfg['bwp_start_rb'],
            start_symbol=cfg['start_symbol'], nof_symbols=cfg['nof_symbols'],
            dmrs_symbols=tuple(cfg['dmrs_symbols']), noise_floor=noise_floor)
        received = grid[:, plan.dmrs_l, plan.dmrs_k[0]]
        estimate_grid, replacement = grid, None
        if uplink:
            estimate_grid, replacement = _dc_pilot_input(grid, actual, plan, pilots, received)
        usable = (received if replacement is None else
                  estimate_grid[:, plan.dmrs_l, plan.dmrs_k[0]])
        if not bool(xp.any(usable)):
            raise ValueError('missing DMRS energy')
        estimate = channel_estimation.estimate_channel(estimate_grid, pilots, config)
        channel, noise = estimate.channel_estimates, estimate.noise_variances
        front = dict(dmrs_reference=pilots, dmrs_l=plan.dmrs_l, dmrs_k=plan.dmrs_k,
                     dmrs_received=received, cfo_normalized=estimate.cfo_normalized)
        if replacement is not None:
            front['dc_dmrs_replacement'] = replacement
        mode = 'DMRS estimated effective channel'
    _array(channel, (2, 2, *shape[1:]), xp.complex64, 'channel estimate')
    _array(noise, (2,), xp.float32, 'port noise')
    if not bool(xp.all(xp.isfinite(channel))) or not bool(xp.all(xp.isfinite(noise) & (noise > 0))):
        raise ValueError('invalid channel estimate or port noise')
    if uplink and actual.dc_position is not None:
        # 保留 DC 在码字中的位置。零信道让 ZF 同时擦除两层，方差为正无穷。
        channel[:, :, :, actual.dc_position] = 0
    symbols, variance = channel_estimation.equalize(
        grid[:, plan.data_l, plan.data_k], channel[:, :, plan.data_l, plan.data_k],
        noise, algorithm='ZF', tx_scaling=1.0)
    layer_shape = (2, plan.data_l.size)
    _array(symbols, layer_shape, xp.complex64, 'equalized layers')
    _array(variance, layer_shape, xp.float32, 'equalized layer variances')
    equalized, = precoding.demap_layers(symbols, num_codewords=1, input_layout='layer_first')
    equalized_variance, = precoding.demap_layers(variance, num_codewords=1, input_layout='layer_first')
    _array(equalized, (2 * plan.data_l.size,), xp.complex64, 'equalized symbols')
    _array(equalized_variance, equalized.shape, xp.float32, 'equalized variance')
    floating, quantized = public_soft_demodulate(equalized, equalized_variance, 'QPSK')
    gold = gold_bits((cfg['rnti'] << 15) + cfg['n_id'], plan.total_bits)
    llr = descramble_llr(quantized, gold)
    tb, ok, coding, diag = ul.decode_transport_block(llr, actual, plan.total_bits)
    stages = dict(input_grid=grid, channel_estimate=channel, noise_variances=noise,
                  equalized_symbols=equalized, equalized_variance=equalized_variance,
                  data_l=plan.data_l, data_k=plan.data_k, data_llr_float=floating,
                  data_llr_quantized=quantized, data_gold=gold, data_llr=llr,
                  **front, **coding)
    diagnostics = dict(coding=diag, direction=actual.direction, nof_layers=2, nof_rx_ports=2,
                       modulation='QPSK', G=plan.total_bits, data_re=int(plan.data_l.size),
                       channel_mode=mode, equalization_interface='channel_estimation.equalize',
                       channel_estimation_interface=None if effective is not None else 'channel_estimation.estimate_channel',
                       layer_demapping_interface='precoding.demap_layers',
                       payload_backend='CuPy CUDA' if GPU else 'NumPy CPU',
                       host_payload_fallback=False, scope='two-layer QPSK')
    if uplink:
        status = dict(harq='unknown', csi1='unknown', csi2='unknown')
        control = {key: xp.empty(0, dtype=xp.uint8) for key in status}
        stages.update(control)
        diagnostics.update(tpmi=cfg['tpmi'], rx_ports=[0, 1], dmrs_ports=[0, 1],
                           dc_position=actual.dc_position, dmrs_boost_db=3.,
                           dc_dmrs_interpolated='dc_dmrs_replacement' in front,
                           G_total=plan.total_bits, G_ulsch=plan.total_bits)
        return ul.PuschResult(tb, bool(ok), **control, status=status, stages=stages,
                              diagnostics=diagnostics)
    return ul.PdschOfflineResult(tb, bool(ok), stages, diagnostics)
