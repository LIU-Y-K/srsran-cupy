"""双层离线网格或已同步的单时隙 IQ。收发可在独立进程中运行。"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from srsran_cupy import channel_processors as sch
from srsran_cupy.common.backend import xp, to_host
from srsran_cupy.lower_phy import OfdmDemodulator, OfdmModulator, demodulate_grid, modulate_grid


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


def _radio(args, parser):
    up = args.direction == "pusch"
    if args.config is None:
        if up != (args.tpmi is not None):
            parser.error("Supply --tpmi only for PUSCH, on both TX and RX")
        return config(up, args.tpmi)
    if args.tpmi is not None:
        parser.error("With --config, set tpmi in the JSON file only")
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if (not isinstance(cfg, dict) or set(cfg) != set(config(up, None))
            or cfg["direction"] != args.direction or cfg["nof_layers"] != 2
            or cfg["cp"] != "normal" or cfg["modulation"] != "QPSK"
            or (not up and cfg["nof_ports"] != 2)):
        parser.error("Expected a complete two-layer radio configuration for this direction")
    return cfg


def _rx_grid(samples, cfg, dft_size):
    if not isinstance(samples, np.ndarray) or samples.dtype != np.complex64:
        raise TypeError("Expected a complex64 NPY array")
    if not samples.flags.c_contiguous or not np.isfinite(samples).all():
        raise ValueError("Expected contiguous, finite samples")
    if dft_size is None:
        return xp.asarray(samples)
    demod = OfdmDemodulator(cfg["numerology"], cfg["grid_n_rb"], dft_size, scale=1 / dft_size)
    shape = (2, demod.get_slot_size(cfg["slot_index"]))
    if samples.shape != shape:
        raise ValueError(f"Expected one aligned two-port IQ slot {shape}, got {samples.shape}")
    return demodulate_grid(demod, xp.asarray(samples), cfg["slot_index"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=["pdsch", "pusch"])
    parser.add_argument("mode", choices=["tx", "rx"])
    parser.add_argument("record", type=Path, help="complex64 NPY, port first")
    parser.add_argument("--tpmi", type=int, choices=range(3))
    parser.add_argument("--config", type=Path, help="full JSON radio configuration")
    parser.add_argument("--dft-size", type=int, help="read/write one aligned IQ slot instead of a grid")
    parser.add_argument("--save-rx", type=Path, help="new NPZ for RX stages and diagnostics")
    args = parser.parse_args(argv)
    if args.dft_size is not None and args.dft_size <= 0:
        parser.error("DFT size must be positive")
    if args.mode == "tx" and args.save_rx is not None:
        parser.error("--save-rx requires rx")
    up = args.direction == "pusch"
    cfg = _radio(args, parser)
    if args.mode == "tx":
        tb = np.random.default_rng(2401).integers(256, size=cfg["tbs_bits"] // 8, dtype=np.uint8)
        if not up:
            cfg["precoding_weights"] = xp.asarray([[1, 1j], [1, -1j]], xp.complex64) / 2
        tx = (sch.pusch_tx_offline if up else sch.pdsch_tx)(xp.asarray(tb), cfg)
        record = tx.grid
        if args.dft_size is not None:
            mod = OfdmModulator(cfg["numerology"], cfg["grid_n_rb"], args.dft_size)
            record = modulate_grid(mod, tx.grid, cfg["slot_index"])
        with args.record.open("xb") as stream:
            np.save(stream, to_host(record), allow_pickle=False)
        print("TX", tb.tobytes().hex())
    else:
        samples = np.load(args.record, allow_pickle=False)
        grid = _rx_grid(samples, cfg, args.dft_size)
        rx = (sch.pusch_rx if up else sch.pdsch_rx_offline)(grid, cfg)
        if args.save_rx is not None:
            # 失败包也保留，便于区分信道估计、软解调和译码问题。
            meta = json.dumps(dict(config=cfg, dft_size=args.dft_size, diagnostics=rx.diagnostics,
                                   input_sha256=hashlib.sha256(samples).hexdigest(),
                                   tb_crc_ok=bool(rx.tb_crc_ok)), allow_nan=False)
            with args.save_rx.open("xb") as stream:
                np.savez(stream, metadata=meta, received_tb=to_host(rx.tb_bytes),
                         **{key: to_host(value) for key, value in rx.stages.items()})
        print("RX", to_host(rx.tb_bytes).tobytes().hex(), "CRC", rx.tb_crc_ok)
        return 0 if rx.tb_crc_ok else 1


if __name__ == "__main__":
    sys.exit(main())
