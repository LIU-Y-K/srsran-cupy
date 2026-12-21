"""无 UCI 时保留完整预留表和独立输出。"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from srsran_cupy.channel_processors import uci
from srsran_cupy.common.backend import xp, to_host


class DispatchTest(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(modulation="16QAM", nof_layers=2, uci_harq_bits=0,
                        uci_csi1_bits=0, uci_csi2_bits=0, rb_count=6,
                        start_symbol=0, nof_symbols=12, dmrs_symbols=[2, 9],
                        cdm_groups_without_data=1, dmrs_type=1, alpha=1,
                        tbs_bits=512, target_code_rate=512, beta_harq=1)
        self.idx, self.meta = uci.allocation(self.cfg)
        self.llr = (xp.arange(self.meta["input_bits"]) % 120).astype(xp.int8)
        self.gold = xp.zeros(self.llr.size, dtype=xp.uint8)

    def test_identity(self):
        self.assertGreater(len(self.idx["reserved"]), 0)
        original = to_host(self.llr).copy()
        for _ in range(2):
            out, *bits, stages, meta = uci.demux_decode(self.llr, self.gold, self.cfg)
            for k, v in self.meta.items():
                self.assertEqual(meta[k], v)
            for k, v in self.idx.items():
                np.testing.assert_array_equal(to_host(stages[k + "_re"]), v)
                self.assertEqual(stages[k + "_re"].dtype, np.int32)
            for k, b in zip(("harq", "csi1", "csi2"), bits):
                self.assertEqual(meta["status"][k], "unknown")
                self.assertEqual(b.size, 0)
                self.assertEqual(stages[k + "_llr"].size, 0)
            self.assertIs(out, stages["ulsch_llr"])
            np.testing.assert_array_equal(to_host(out), original)
            out.fill(0)
            np.testing.assert_array_equal(to_host(self.llr), original)
            meta["symbols"].clear()
            meta["payload_bits"]["harq"] = 2

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "LLR length"):
            uci.demux_decode(self.llr[:-1], self.gold[:-1], self.cfg)
        with self.assertRaisesRegex(ValueError, "allocation incomplete"):
            uci.demux_decode(self.llr, self.gold, dict(self.cfg, beta_harq=10000, alpha=10))


if __name__ == "__main__":
    unittest.main()
