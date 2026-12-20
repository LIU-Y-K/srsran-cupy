"""单时隙时域信道装配。与无损 OfflineSlot 分开，接收器只消费 rx_grid。"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..common.backend import xp, to_host
from ..lower_phy import OfdmModulator, OfdmDemodulator, apply_channel


@dataclass(frozen=True)
class WaveformTrace:
    tx_grid: xp.ndarray
    tx_samples: xp.ndarray
    rx_samples: xp.ndarray
    rx_grid: xp.ndarray

    def save(self, path):
        with Path(path).open("xb") as stream:
            np.savez(stream, **{name: to_host(value) for name, value in vars(self).items()})


class WaveformSlot:
    """普通 CP、单次独立记录。噪声由调用方预先标定并上传。"""

    def __init__(self, numerology, grid_n_rb, dft_size):
        self._tx = OfdmModulator(numerology, grid_n_rb, dft_size)
        self._rx = OfdmDemodulator(numerology, grid_n_rb, dft_size, scale=1 / dft_size)
        self._width = grid_n_rb * 12
        self.sample_rate_hz = dft_size * 15000 * (1 << numerology)

    def propagate(self, grid, taps, *, delays, slot_idx=0, timing_samples=0,
                  cfo_hz=0, phase_rad=0, noise=None):
        if not isinstance(grid, xp.ndarray) or grid.dtype != xp.complex64:
            raise TypeError("expected a complex64 grid on the selected backend")
        if grid.ndim != 3 or not grid.shape[0] or grid.shape[1:] != (14, self._width):
            raise ValueError("expected [port,14,12*grid_n_rb]")
        tx = self._tx.modulate_batch(grid[None], slot_idx)
        rx = apply_channel(tx, taps, delays=delays, sample_rate_hz=self.sample_rate_hz,
                           timing_samples=timing_samples, cfo_hz=cfo_hz,
                           phase_rad=phase_rad, noise=noise)
        restored = self._rx.demodulate_batch(rx, 1, slot_idx)[0]
        return WaveformTrace(grid, tx, rx, restored)
