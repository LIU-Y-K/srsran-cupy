from ..common.backend import GPU, xp, to_host
from .channel import apply_channel
from .ofdm import OfdmModulator, OfdmDemodulator, cp_length, NORMAL, EXTENDED


def modulate_grid(modulator, grid, slot_idx=0):
    """One [P,S,K] grid to [P,T]. Reuse the member's multi-port implementation."""
    if grid.ndim != 3:
        raise ValueError("expected [port, symbol, subcarrier]")
    return modulator.modulate_batch(grid[None, ...], slot_idx)


def demodulate_grid(demodulator, samples, slot_idx=0):
    """One [P,T] waveform to [P,S,K], retaining even a singleton port."""
    return demodulator.demodulate_batch(samples, 1, slot_idx)[0]
