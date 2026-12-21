"""Isolate grid-level TX and RX from the RFC 0007 waveform measurements."""
from pathlib import Path
import sys


def workloads(xp):
    import numpy as np
    from srsran_cupy import channel_processors as sch

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests/channel_processors"))
    try:
        from fixtures9 import fixture
    finally:
        sys.path.pop(0)

    for direction, index, tx, rx in (
        ("pdsch", 1, sch.pdsch_tx, sch.pdsch_rx_offline),
        ("pusch", 0, sch.pusch_tx_offline, sch.pusch_rx),
    ):
        cfg = fixture(direction, index)[0]
        host = np.random.default_rng(91221).integers(256, size=cfg["tbs_bits"] // 8, dtype=np.uint8)
        yield slot(xp, direction, index, tx, rx, cfg, xp.asarray(host))


def slot(xp, direction, index, tx, rx, cfg, tb):
    def transmit():
        return tx(tb, cfg).grid

    grid = transmit()

    def receive():
        result = rx(grid, cfg)
        return result.tb_bytes, result.tb_crc_ok

    def check_receive(out):
        if not out[1]:
            raise ValueError(f"{direction} TB CRC failed")
        xp.testing.assert_array_equal(out[0], tb)

    return direction, [index, cfg["tbs_bits"]], {
        "tx_grid": (tb, transmit, lambda out: xp.testing.assert_array_equal(out, grid)),
        "rx_grid": (grid, receive, check_receive),
    }
