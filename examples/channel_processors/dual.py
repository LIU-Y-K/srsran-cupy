"""双层离线网格示例。发送与接收可在两个独立进程中运行。"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from srsran_cupy import channel_processors as sch
from srsran_cupy.common.backend import xp, to_host


def config(up, tpmi):
    common = dict(nof_layers=2, numerology=0, cp="normal", modulation="QPSK",
                  base_graph=2, rv=0, new_data=True, tbs_lbrm_bytes=159749,
                  dmrs_type=1, dmrs_symbols=[2], cdm_groups_without_data=2,
                  transform_precoding=False, uci_harq_bits=0, uci_csi1_bits=0, uci_csi2_bits=0)
    if up:
        return dict(common, direction="pusch", grid_n_rb=270, slot_index=6, rnti=62751,
                    n_id=988, bwp_start_rb=0, bwp_size_rb=270, rb_start=246, rb_count=12,
                    start_symbol=0, nof_symbols=14, tbs_bits=1032, dmrs_scrambling_id=63608,
                    n_scid=1, reserved=[], dmrs_reference="CRB0", rx_ports=[0, 1],
                    dc_position=3068, target_code_rate=273.5, alpha=1., beta_harq=20.,
                    beta_csi1=6.25, beta_csi2=6.25, low_papr_n_id=None, tpmi=tpmi)
    reserved = [dict(rb_begin=a, rb_end=26, rb_stride=b, re_offsets=k, symbols=[s])
                for a, b, k, s in [(1, 1, [0, 4, 8], 3), (1, 2, [2], 4), (2, 2, [3, 4], 12)]]
    return dict(common, direction="pdsch", grid_n_rb=26, slot_index=10, rnti=25542,
                n_id=247, bwp_start_rb=1, bwp_size_rb=25, rb_start=23, rb_count=2,
                start_symbol=2, nof_symbols=12, tbs_bits=336, dmrs_scrambling_id=26470,
                n_scid=0, reserved=reserved, dmrs_reference="PRB0", rx_ports=[],
                dc_position=None, nof_ports=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=["pdsch", "pusch"])
    parser.add_argument("mode", choices=["tx", "rx"])
    parser.add_argument("grid", type=Path)
    parser.add_argument("--tpmi", type=int, choices=range(3))
    args = parser.parse_args()
    up = args.direction == "pusch"
    if up != (args.tpmi is not None):
        parser.error("Supply --tpmi only for PUSCH, on both TX and RX")
    cfg = config(up, args.tpmi)
    if args.mode == "tx":
        tb = np.random.default_rng(2401).integers(256, size=cfg["tbs_bits"] // 8, dtype=np.uint8)
        if not up:
            cfg["precoding_weights"] = xp.asarray([[1, 1j], [1, -1j]], xp.complex64) / 2
        tx = (sch.pusch_tx_offline if up else sch.pdsch_tx)(xp.asarray(tb), cfg)
        with args.grid.open("xb") as stream:
            np.save(stream, to_host(tx.grid), allow_pickle=False)
        print("TX", tb.tobytes().hex())
    else:
        grid = xp.asarray(np.load(args.grid, allow_pickle=False))
        rx = (sch.pusch_rx if up else sch.pdsch_rx_offline)(grid, cfg)
        print("RX", to_host(rx.tb_bytes).tobytes().hex(), "CRC", rx.tb_crc_ok)
        return 0 if rx.tb_crc_ok else 1


if __name__ == "__main__":
    sys.exit(main())
