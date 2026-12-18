"""release_25_10 处理器对照。保留原显式单位阵和公共入口拒绝测试。"""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]
from fixtures9 import COUNTS, fixture
from srsran_cupy.channel_processors import pdsch_tx, pusch_rx
from srsran_cupy.channel_processors.ul import _pusch_rx
from srsran_cupy.common.backend import xp, to_host


def check_entries(grid, expected):
    """resource_grid_writer_spy::assert_entries 在读回 cbf16 后才乘端口系数。"""
    np.testing.assert_equal(grid.shape, expected.shape)
    mask = expected != 0
    np.testing.assert_array_equal(grid != 0, mask)
    actual = grid[mask] * np.sqrt(np.float32(grid.shape[0]))
    error = np.abs(actual - expected[mask])
    limit = np.abs(expected[mask]) / np.float32(128)
    np.testing.assert_array_less(error, limit)


class TestNative(unittest.TestCase):
    def check_dl(self, index):
        cfg, tb, expected = fixture("pdsch", index)
        cfg.pop("precoding_weights")
        cfg.pop("precoding_convention")
        out = pdsch_tx(xp.asarray(tb.copy()), cfg)
        ports = cfg["nof_layers"]
        weights = np.eye(ports, dtype=np.float32) / np.sqrt(np.float32(ports))
        np.testing.assert_array_equal(to_host(out.stages["precoding_weights"]), weights)
        # 从实际输出独立重建 BF16 的最近偶数舍入，避免只校验未绑定的阶段副本。
        raw = np.ascontiguousarray(to_host(out.grid)).view(np.uint32)
        rounded = (np.rint(raw.astype(np.float64) / 65536).astype(np.uint32) << 16)
        grid = rounded.view(np.complex64)
        np.testing.assert_array_equal(grid, to_host(out.stages["grid_bf16_compatible"]))
        check_entries(grid, expected)

    def check_ul(self, index):
        cfg, original, _ = fixture("pusch", index)
        grid = xp.zeros_like(xp.asarray(original))
        with self.assertRaisesRegex(ValueError, "no received DMRS energy"):
            pusch_rx(grid, cfg)
        rx = _pusch_rx(grid, cfg, allow_empty=True)
        self.assertFalse(rx.tb_crc_ok)
        self.assertTrue(np.isinf(rx.diagnostics["front"]["sinr_db"]))
        self.assertFalse(rx.diagnostics["front"]["rx_observation_valid"])
        self.assertGreater(rx.stages["data_llr"].size, 0)
        xp.testing.assert_array_equal(rx.stages["data_llr"], 0)
        # 上游 Zero 用例断言 HARQ 和 CSI1，CSI2 另按本仓短块契约检查。
        for key in ("harq", "csi1", "csi2"):
            n = cfg["uci_" + key + "_bits"]
            self.assertEqual(rx.status[key], "invalid" if n else "unknown")
            xp.testing.assert_array_equal(getattr(rx, key), xp.ones(n, dtype=xp.uint8))

    def test_empty_policy_does_not_hide_bad_input(self):
        cfg, original, _ = fixture("pusch", 0)
        grid = xp.zeros_like(xp.asarray(original))
        for value in (1, np.nan):
            grid[0, 0, 0] = value
            with self.assertRaises(ValueError):
                _pusch_rx(grid, cfg, allow_empty=True)

    def test_relative_limit_is_strict(self):
        ref = np.asarray([1 / 8, 1], dtype=np.complex64)
        for i in range(2):
            grid = ref.copy()
            grid[i] += ref[i] / 128
            with self.assertRaises(AssertionError):
                check_entries(grid[None], ref[None])


for i in range(COUNTS["pdsch"]):
    setattr(TestNative, f"test_identity_{i:02d}", lambda self, i=i: self.check_dl(i))
for i in range(COUNTS["pusch"]):
    setattr(TestNative, f"test_zero_{i:02d}", lambda self, i=i: self.check_ul(i))


if __name__ == "__main__":
    unittest.main()
