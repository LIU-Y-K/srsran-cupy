"""独立逐 RE 检查共享信道资源规划。"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from srsran_cupy.channel_processors import plan_resources
from srsran_cupy.common.backend import to_host


def config(**changes):
    cfg = dict(direction="pusch", cp="normal", dmrs_type=1, modulation="QPSK",
               nof_layers=1, cdm_groups_without_data=2, grid_n_rb=275,
               bwp_start_rb=270, bwp_size_rb=5, rb_start=4, rb_count=1,
               start_symbol=12, nof_symbols=2, dmrs_symbols=[12], dc_position=3294)
    cfg.update(changes)
    return cfg


class TestResourcePlan(unittest.TestCase):
    def test_order_and_ports(self):
        for cfg in (config(), config(direction="pdsch", nof_layers=4, reserved=[],
                                     bwp_start_rb=0, bwp_size_rb=275, rb_start=0,
                                     rb_count=275, start_symbol=0, nof_symbols=14,
                                     dmrs_symbols=[0, 3, 9, 13])):
            plan = plan_resources(cfg)
            data, pilots = [], []
            for symbol in range(cfg["start_symbol"], 14):
                for k in range(3300 - 12 * cfg["rb_count"], 3300):
                    if symbol not in cfg["dmrs_symbols"]:
                        data.append((symbol, k))
                    elif k % 2 == 0:
                        pilots.append((symbol, k))
            dl, dk = np.asarray(data).T
            pl, pk = np.asarray(pilots).T
            ports = [pk + int(i >= 2) for i in range(cfg["nof_layers"])]
            for field, expected in zip(("data_l", "data_k", "dmrs_l", "dmrs_k"),
                                       (dl, dk, pl, ports)):
                actual = getattr(plan, field)
                self.assertEqual(actual.dtype, np.int32)
                np.testing.assert_array_equal(to_host(actual), expected)
                actual.fill(-1)
                np.testing.assert_array_equal(to_host(getattr(plan_resources(cfg), field)), expected)
            self.assertEqual(plan.total_bits, len(data) * 2 * cfg["nof_layers"])

    def test_partial_and_reserved(self):
        plan = plan_resources(config(cdm_groups_without_data=1))
        np.testing.assert_array_equal(to_host(plan.data_k), list(range(3289, 3300, 2))
                                      + list(range(3288, 3300)))
        pattern = dict(rb_begin=274, rb_end=275, rb_stride=1, symbols=[13], re_offsets=[0])
        plan = plan_resources(config(reserved=[pattern]))
        np.testing.assert_array_equal(to_host(plan.data_k), np.arange(3289, 3300))
        pattern["re_offsets"] = [12]
        with self.assertRaisesRegex(ValueError, "RE offset"):
            plan_resources(config(reserved=[pattern]))

    def test_invalid(self):
        for changes in (dict(dmrs_symbols=[12, 13]), dict(dmrs_symbols=[12, 12]),
                        dict(dmrs_symbols=[11]), dict(rb_count=2), dict(rb_count=True)):
            with self.assertRaises(ValueError):
                plan_resources(config(**changes))
        with self.assertRaises(TypeError):
            plan_resources(config(reserved=None))

    def test_irregular_plan_ownership_and_validation(self):
        pattern = dict(rb_begin=274, rb_end=275, rb_stride=1, symbols=[13], re_offsets=[0])
        cfg = config(direction='pdsch', reserved=[pattern])
        plan = plan_resources(cfg)
        for name in ('data_l', 'data_k', 'dmrs_l', 'dmrs_k'):
            getattr(plan, name).fill(-1)
        fresh = plan_resources(cfg)
        for name in ('data_l', 'data_k', 'dmrs_l', 'dmrs_k'):
            self.assertTrue(np.all(to_host(getattr(fresh, name)) >= 0))
        cfg.update(nof_layers=4, modulation='64QAM')
        wider = plan_resources(cfg)
        self.assertEqual(wider.total_bits, 11 * 4 * 6)
        self.assertEqual(wider.dmrs_k.shape, (4, 6))
        pattern['re_offsets'][0] = False  # False == 0，仍须先校验类型。
        with self.assertRaisesRegex(ValueError, 'RE offset'):
            plan_resources(cfg)


if __name__ == "__main__":
    unittest.main()
