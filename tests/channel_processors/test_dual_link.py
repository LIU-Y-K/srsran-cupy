"""双层公共入口。用同一组主机载荷分别跑 NumPy 和 CuPy。"""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(Path(__file__).resolve().parent)]
from fixtures9 import fixture
from srsran_cupy import channel_processors as sch
from srsran_cupy.common.backend import xp, to_host
from srsran_cupy.channel_processors._waveform import WaveformSlot


def _round_cbf16(z):
    """单独用二进制阶码和最近偶数舍入复现 ZF 输入。"""
    def component(v):
        _, exponent = np.frexp(v)
        step = np.ldexp(1., np.maximum(exponent - 8, -133))
        return np.rint(v.astype(np.float64) / step) * step

    return component(z.real) + 1j * component(z.imag)


def _check_zf(grid, stages, dc):
    """在每个非擦除 RE 上用双精度逆矩阵核对两层的符号和噪声传播。"""
    l, k = to_host(stages['data_l']), to_host(stages['data_k'])
    keep = k != dc if dc is not None else np.ones_like(k, dtype=bool)
    h = to_host(stages['channel_estimate'])[:, :, l[keep], k[keep]].transpose(2, 0, 1)
    y = to_host(grid)[:, l[keep], k[keep]].T
    inverse = np.linalg.inv(_round_cbf16(h))
    symbols = (inverse @ _round_cbf16(y)[..., None])[..., 0]
    variance = np.abs(inverse)**2 @ to_host(stages['noise_variances'])
    actual = to_host(stages['equalized_variance']).reshape(-1, 2)
    np.testing.assert_array_equal(np.isposinf(actual), np.repeat(~keep[:, None], 2, axis=1))
    np.testing.assert_allclose(to_host(stages['equalized_symbols']).reshape(-1, 2)[keep],
                               symbols, rtol=0, atol=1e-6)
    np.testing.assert_allclose(actual[keep], variance, rtol=1e-6, atol=0)
    return variance


class TestDualLink(unittest.TestCase):
    def test_public_links(self):
        matrices = [np.array([[1, 1j], [1, -1j]]) / 2, np.eye(2) / np.sqrt(2),
                    np.array([[1, 1], [1, -1]]) / 2, np.array([[1, 1], [1j, -1j]]) / 2]
        for index, weights in enumerate(matrices):
            up = index > 0
            if up:
                cfg = dict(fixture('pusch', 0)[0], nof_layers=2, rx_ports=[0, 1], tpmi=index-1)
                send, receive = sch.pusch_tx_offline, sch.pusch_rx
            else:
                cfg = dict(fixture('pdsch', 1)[0], nof_layers=2, nof_ports=2)
                cfg.pop('precoding_convention')
                cfg.pop('precoding_weights')
                send, receive = sch.pdsch_tx, sch.pdsch_rx_offline
            link = WaveformSlot(cfg['numerology'], cfg['grid_n_rb'], 4096 if up else 512)
            for seed in (2401, 2402):
                tb = np.random.default_rng(seed).integers(256, size=cfg['tbs_bits']//8, dtype=np.uint8)
                tx = send(xp.asarray(tb), cfg if up else dict(cfg, precoding_weights=xp.asarray(weights, xp.complex64)))
                self.assertEqual(tx.grid.shape, (2, 14, 12*cfg['grid_n_rb']))
                self.assertEqual(tx.grid.dtype, xp.complex64)
                st = tx.stages
                for src, out, scale in [('layer_symbols', 'port_symbols', 1),
                                        ('dmrs_layer_symbols', 'dmrs', 10**(3/20) if up else 1)]:
                    np.testing.assert_allclose(to_host(st[out]), weights @ to_host(st[src]) * scale,
                                               atol=5e-7, rtol=0)
                for h in (np.eye(2), np.array([[1, .25j], [.5, 1]])):
                    with self.subTest(tpmi=index-1, seed=seed, h=h[1, 0]):
                        wave = link.propagate(tx.grid, xp.asarray(h[None], xp.complex64),
                                              delays=[0], slot_idx=cfg['slot_index'])
                        rx = receive(wave.rx_grid.copy(), cfg)
                        self.assertTrue(rx.tb_crc_ok)
                        np.testing.assert_array_equal(to_host(rx.tb_bytes), tb)
                        self.assertEqual(rx.diagnostics['G'], 7488 if up else 1020)
                        r = rx.stages
                        _check_zf(wave.rx_grid, r, cfg['dc_position'])
                        llr = to_host(r['data_llr']).reshape(-1, 4)
                        erasure = to_host(r['data_k']) == (3068 if up else -1)
                        self.assertEqual(erasure.sum(), 13 if up else 0)
                        self.assertTrue(np.all(llr[erasure] == 0))
                        self.assertTrue(np.all(np.isposinf(to_host(r['equalized_variance']).reshape(-1, 2)[erasure])))
                        l, k = to_host(r['data_l']), to_host(r['data_k'])
                        np.testing.assert_array_equal(l, to_host(st['data_l']))
                        np.testing.assert_array_equal(k, to_host(st['data_k']))
                        estimate = to_host(r['channel_estimate'])[:, :, l, k]
                        self.assertTrue(np.all(estimate[:, :, erasure] == 0))
                        # BF16 舍入的相对误差上界 2^-8，另计 OFDM 往返浮点误差。
                        truth = (h @ weights)[:, :, None]
                        error = np.abs(estimate[:, :, ~erasure] - truth)
                        self.assertTrue(np.all(error <= np.abs(truth) / 256 + 1e-5), error.max())
                        bits = to_host(st['rate_matched_bits'])
                        np.testing.assert_array_equal(llr[~erasure] < 0, bits.reshape(-1, 4)[~erasure])
                        if up:
                            self.assertEqual(rx.harq.size + rx.csi1.size + rx.csi2.size, 0)

    def test_unequal_port_noise(self):
        h = np.array([[.75+.125j, .12-.2j], [.25-.5j, 1+.25j]])
        for tpmi in range(3):
            with self.subTest(tpmi=tpmi):
                cfg = dict(fixture('pusch', 0)[0], nof_layers=2, rx_ports=[0, 1],
                           tpmi=tpmi, dmrs_symbols=[2, 9])
                rng = np.random.default_rng(802 + 3*tpmi)
                tb = rng.integers(256, size=129, dtype=np.uint8)
                tx = sch.pusch_tx_offline(xp.asarray(tb), cfg)
                shape = tx.grid.shape
                y = (h @ to_host(tx.grid).reshape(2, -1)).reshape(shape)
                noise = rng.standard_normal(shape) + 1j*rng.standard_normal(shape)
                y += noise * np.array([.009, .025])[:, None, None]
                grid = xp.asarray(y, dtype=xp.complex64)
                rx = sch.pusch_rx(grid, cfg)
                self.assertTrue(rx.tb_crc_ok)
                np.testing.assert_array_equal(to_host(rx.tb_bytes), tb)
                variance = _check_zf(grid, rx.stages, cfg['dc_position'])
                self.assertFalse(np.allclose(variance, variance[:, ::-1], rtol=1e-6, atol=0))

    def test_dc_interference(self):
        tb = xp.arange(129, dtype=xp.uint8)
        # 带内、两种 OCC 符号、分配两端、非零 BWP 起点和多个 DMRS 符号。
        for tpmi, dc, symbols in [(2, 3068, [2]), (1, 3070, [2, 9]),
                                  (0, 2952, [2]), (2, 3094, [2, 9])]:
            with self.subTest(tpmi=tpmi, dc=dc):
                cfg = dict(fixture('pusch', 0)[0], nof_layers=2, rx_ports=[0, 1], tpmi=tpmi,
                           dc_position=dc, bwp_start_rb=2, bwp_size_rb=268, rb_start=244,
                           dmrs_symbols=symbols)
                tx = sch.pusch_tx_offline(tb, cfg)
                clean = sch.pusch_rx(tx.grid, cfg)
                grid = tx.grid.copy()
                for sym in symbols:
                    grid[:, sym, dc] = xp.complex64(100)
                original = grid.copy()
                rx = sch.pusch_rx(grid, cfg)
                self.assertTrue(rx.tb_crc_ok)
                np.testing.assert_array_equal(to_host(rx.tb_bytes), to_host(tb))
                np.testing.assert_array_equal(to_host(grid), to_host(original))
                r = rx.stages
                self.assertTrue(rx.diagnostics['dc_dmrs_interpolated'])
                raw = to_host(r['dmrs_received'])[:, to_host(r['dmrs_k'])[0] == dc]
                np.testing.assert_array_equal(raw, to_host(original)[:, symbols, dc])
                np.testing.assert_allclose(to_host(r['dc_dmrs_replacement']),
                                           to_host(tx.grid)[:, symbols, dc], rtol=0, atol=5e-7)
                self.assertEqual(rx.diagnostics['G'], 4 * 144 * (14 - len(symbols)))
                for key in ('channel_estimate', 'noise_variances', 'cfo_normalized',
                            'equalized_variance', 'data_llr'):
                    np.testing.assert_array_equal(to_host(r[key]), to_host(clean.stages[key]))
                erasure = to_host(r['data_k']) == dc
                self.assertEqual(erasure.sum(), 14 - len(symbols))
                self.assertTrue(np.all(to_host(r['data_llr']).reshape(-1, 4)[erasure] == 0))
                _check_zf(grid, r, dc)

    def test_dc_interpolation_per_symbol_and_port(self):
        # 每端口有不同的频率斜率和相位。单边复制、跨符号平均或直接平均
        # 未去序列的导频，均不能还原这个独立构造的线性响应。
        cfg = dict(fixture('pusch', 0)[0], nof_layers=2, rx_ports=[0, 1],
                   tpmi=0, dmrs_symbols=[2, 9])
        tb = xp.arange(129, dtype=xp.uint8)
        tx = sch.pusch_tx_offline(tb, cfg)
        dc = cfg['dc_position']
        slope = np.array([.001+.0005j, -.001j])[:, None, None]
        phase = np.exp(1j * np.arange(14) * np.array([.004, -.002])[:, None])
        response = phase[:, :, None] * (1 + slope * (np.arange(tx.grid.shape[-1]) - dc))
        grid = tx.grid * xp.asarray(response, dtype=xp.complex64)
        expected = to_host(grid)[:, cfg['dmrs_symbols'], dc].copy()
        grid[:, :, dc] = xp.complex64(-77+23j)
        rx = sch.pusch_rx(grid, cfg)
        np.testing.assert_allclose(to_host(rx.stages['dc_dmrs_replacement']),
                                   expected, rtol=0, atol=5e-7)
        self.assertTrue(rx.tb_crc_ok)
        np.testing.assert_array_equal(to_host(rx.tb_bytes), to_host(tb))

    def test_dc_not_on_pilot(self):
        cfg = dict(fixture('pusch', 0)[0], nof_layers=2, rx_ports=[0, 1], tpmi=1)
        tb = xp.arange(129, dtype=xp.uint8)
        grid = sch.pusch_tx_offline(tb, cfg).grid
        for dc in (None, 2950, 3096, 3069):
            with self.subTest(dc=dc):
                rx = sch.pusch_rx(grid, dict(cfg, dc_position=dc))
                self.assertFalse(rx.diagnostics['dc_dmrs_interpolated'])
                self.assertNotIn('dc_dmrs_replacement', rx.stages)
                self.assertTrue(rx.tb_crc_ok)
                np.testing.assert_array_equal(to_host(rx.tb_bytes), to_host(tb))
                _check_zf(grid, rx.stages, dc)
        only_dc = xp.zeros_like(grid)
        only_dc[:, :, cfg['dc_position']] = 100
        with self.assertRaisesRegex(ValueError, 'missing DMRS energy'):
            sch.pusch_rx(only_dc, cfg)

    def test_reject_unsupported(self):
        cfg = dict(fixture('pusch', 0)[0], nof_layers=2, rx_ports=[0, 1], tpmi=0)
        tb = xp.arange(129, dtype=xp.uint8)
        grid = sch.pusch_tx_offline(tb, cfg).grid
        for key, value in [('tpmi', 3), ('tpmi', True), ('rv', 1), ('rx_ports', [1, 0]),
                           ('new_data', False), ('transform_precoding', True), ('uci_harq_bits', 1),
                           ('dmrs_reference', 'PRB0'), ('modulation', '16QAM')]:
            bad = dict(cfg, **{key: value})
            for func, data in [(sch.pusch_tx_offline, tb), (sch.pusch_rx, grid)]:
                with self.subTest(key=key, func=func), self.assertRaises((ValueError, NotImplementedError)):
                    func(data, bad)
        with self.assertRaises(ValueError):
            sch.pusch_rx(xp.zeros_like(grid), cfg)
        self.assertFalse(sch.pusch_rx(grid, dict(cfg, rnti=cfg['rnti'] ^ 1)).tb_crc_ok)


if __name__ == '__main__':
    unittest.main()
