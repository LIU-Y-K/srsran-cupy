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
