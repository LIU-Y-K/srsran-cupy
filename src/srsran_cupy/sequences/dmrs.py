"""DM-RS generators for srsRAN Project release_25_10 (AGPL-3.0-or-later).

The host supplies scalar configuration and ordered RB/symbol indices. Gold
generation, complex arithmetic, index selection and CDM operate on the chosen
array backend. No test data or precomputed signal values are loaded here.
"""
from __future__ import annotations

from functools import lru_cache
from math import isfinite, sqrt
from numbers import Integral, Real

import numpy as np

from .gold import NC, _require_cupy, gold_complex_cpu, gold_complex_gpu
from .grid import ReferenceSignals
from .low_papr import low_papr_generate_cpu, low_papr_generate_gpu


def _int(name, value, lo, hi):
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}]")
    return int(value)


def _indices(name, values, maximum):
    # The shared-channel processor passes a range of contiguous PRBs. Its
    # endpoints suffice to validate every index without a Python loop per RB.
    if isinstance(values, range) and values.step == 1 and 0 <= values.start < values.stop <= maximum + 1:
        return tuple(values)
    indices = tuple(_int(name, x, 0, maximum) for x in values)
    if not indices or any(b <= a for a, b in zip(indices, indices[1:])):
        raise ValueError(f"{name} must be nonempty, unique and increasing")
    return indices


def _amplitude(value):
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        raise TypeError("amplitude must be a real linear gain")
    limits = np.finfo(np.float32)
    if not isfinite(value) or not float(limits.tiny) <= value <= float(limits.max):
        raise ValueError("amplitude must be a positive normal float32 value")
    return float(value)


def _pbch(xp, *, phys_cell_id, ssb_idx, l_max, half_frame=0, first_subcarrier=0,
          first_symbol=0, ports=(0,), amplitude=1.0):
    """PBCH, 144 pilots per port. The optional linear gain is applied once."""
    pci = _int("phys_cell_id", phys_cell_id, 0, 1007)
    if _int("l_max", l_max, 4, 64) not in (4, 8, 64):
        raise ValueError("l_max must be 4, 8 or 64")
    idx = _int("ssb_idx", ssb_idx, 0, int(l_max) - 1)
    half = _int("half_frame", half_frame, 0, 1)
    k0 = _int("first_subcarrier", first_subcarrier, 0, 275 * 12 - 240)
    l0 = _int("first_symbol", first_symbol, 0, 10)
    ports = _indices("ports", ports, 255)
    i_ssb = (idx & 3) + 4 * half if l_max == 4 else idx & 7
    seed = (i_ssb + 1) * (2048 * (pci // 4 + 1) + 64) + pci % 4
    gold = gold_complex_cpu if xp is np else gold_complex_gpu
    values = gold(seed, 144, amplitude=_amplitude(amplitude) / sqrt(2))
    # Symbols 1 and 3 cover all 240 tones. Symbol 2 leaves [48, 192)
    # free for SSS and guards. The sequence continues across the gap.
    full = xp.arange(0, 240, 4, dtype=xp.int32)
    k = xp.concatenate((full, full[:12], full[-12:], full)) + k0 + pci % 4
    i = xp.arange(144, dtype=xp.int32)
    l = (l0 + 1 + (i >= 60).astype(xp.int32) + (i >= 84).astype(xp.int32))
    return ReferenceSignals(
        xp.repeat(xp.asarray(ports, dtype=xp.int32), 144),
        xp.tile(l, len(ports)), xp.tile(k, len(ports)), xp.tile(values, len(ports)),
    )


def _gold_rows(xp, slot, n_id, n_scid, symbols, rbs, reference_rb, per_rb, gain, nsymb):
    """One independent Gold sequence per OFDM symbol. Keep gaps in the PRBS."""
    nid = _int("n_id", n_id, 0, 65535)
    seeds = [((1 << 17) * (nsymb * slot + l + 1) * (2 * nid + 1)
              + 2 * nid + n_scid) & 0x7fffffff for l in symbols]
    gold = gold_complex_cpu if xp is np else gold_complex_gpu
    width = rbs[-1] - rbs[0] + 1
    start = 2 * per_rb * (rbs[0] - reference_rb)  # Gold offset counts bits.
    rows = gold(seeds, width * per_rb, offset=start, amplitude=gain / sqrt(2))
    if width != len(rbs):
        selected = xp.asarray(rbs, dtype=xp.int32) - rbs[0]
        rows = rows.reshape(len(symbols), width, per_rb)[:, selected, :]
    return rows.reshape(len(symbols), len(rbs) * per_rb)


def _pack(xp, symbols, rbs, offsets, values):
    """Flatten [layer, symbol, RE] without changing the within-port order."""
    layers, n_sym, width = values.shape
    rb = xp.asarray(rbs, dtype=xp.int32)
    k = 12 * rb[None, :, None] + offsets[:, None, :]
    shape = (layers, n_sym, width)
    return ReferenceSignals(
        xp.broadcast_to(xp.arange(layers, dtype=xp.int32)[:, None, None], shape).ravel(),
        xp.broadcast_to(xp.asarray(symbols, dtype=xp.int32)[None, :, None], shape).ravel(),
        xp.broadcast_to(k.reshape(layers, 1, width), shape).ravel(),
        values.ravel(),
    )


def _pdcch(xp, *, slot, n_id, rbs, start_symbol, duration, reference_rb=0,
           amplitude=1.0, symbols_per_slot=14):
    """PDCCH single port. RB numbers are absolute, measured from grid RB 0."""
    ns = _int("symbols_per_slot", symbols_per_slot, 12, 14)
    if ns not in (12, 14):
        raise ValueError("symbols_per_slot must be 12 or 14")
    slot = _int("slot", slot, 0, 39 if ns == 12 else 159)
    duration = _int("duration", duration, 1, 3)
    start = _int("start_symbol", start_symbol, 0, ns - duration)
    symbols = tuple(range(start, start + duration))
    rbs = _indices("rbs", rbs, 274)
    ref = _int("reference_rb", reference_rb, 0, rbs[0])
    rows = _gold_rows(xp, slot, n_id, 0, symbols, rbs, ref, 3, _amplitude(amplitude), ns)
    return _pack(xp, symbols, rbs, xp.asarray([[1, 5, 9]], dtype=xp.int32), rows[None, :, :])


@lru_cache(maxsize=1)
def _sch_kernel():
    # Each thread computes one QPSK pilot shared by all layers. No temporary
    # arrays for seeds, bits, signs or coordinates, even for a single RB.
    return _require_cupy().RawKernel(r"""
    extern "C" __global__ void sch_dmrs(
        int* port, int* symbol, int* carrier, float2* value,
        int count, int width, int first_rb, int start_bit, int kind,
        int slot, unsigned nid, int scid, float amp, unsigned long long symbols,
        int layers, unsigned rows)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count) return;
        int s = i / width, j = i % width;
        int l = (symbols >> (4 * s)) & 15;
        unsigned x1 = 1;
        unsigned x2 = (((14 * slot + l + 1) * (2 * nid + 1) << 17)
                       + 2 * nid + scid) & 0x7fffffffU;

        // Bit 0 is the next output. TS 38.211 5.2.1 reads at most 3 bits
        // ahead, so the low 28 feedback bits all use the old 31-bit state.
        // Keep its last 3 bits and append these 28 bits in parallel.
        int skip = start_bit + 2 * j;
        for (; skip >= 28; skip -= 28) {
            unsigned f1 = x1 ^ (x1 >> 3);
            unsigned f2 = x2 ^ (x2 >> 1) ^ (x2 >> 2) ^ (x2 >> 3);
            x1 = (x1 >> 28) | ((f1 & 0x0fffffffU) << 3);
            x2 = (x2 >> 28) | ((f2 & 0x0fffffffU) << 3);
        }
        unsigned pair = (x1 ^ x2) >> skip;
        int per_rb = kind == 1 ? 6 : 4;
        int m = j % per_rb;
        int k = 12 * (first_rb + j / per_rb)
                + (kind == 1 ? 2 * m : 6 * (m / 2) + m % 2);
        int groups = kind + 1;
        for (int p = 0; p < layers; ++p) {
            int row = (rows >> (4 * p)) & 15;
            int dest = p * count + i;
            int flip = (row & j & 1) ^ ((row >= 2 * groups) & (s & 1));
            float a = flip ? -amp : amp;
            port[dest] = p;
            symbol[dest] = l;
            carrier[dest] = k + (row / 2 % groups) * kind;
            value[dest] = make_float2((pair & 1) ? -a : a, (pair & 2) ? -a : a);
        }
    }
    """, "sch_dmrs")


def _contiguous_sch_gpu(xp, slot, nid, scid, symbols, rbs, ref, kind, ports, gain):
    """Validated contiguous Gold allocation. The four outputs belong to the caller."""
    # At most 14 symbol indices (0..13) and 8 port rows (0..11) fit in
    # 64 and 32 bits respectively. Pass them by value on the current stream.
    symbol_bits = sum(v << (4 * i) for i, v in enumerate(symbols))
    port_bits = sum(v << (4 * i) for i, v in enumerate(ports))
    per_rb = len(_PATTERNS[kind])
    width = per_rb * len(rbs)
    count = width * len(symbols)
    start = NC + 2 * per_rb * (rbs[0] - ref)
    size = len(ports) * count
    coords = tuple(xp.empty(size, dtype=xp.int32) for _ in range(3))
    values = xp.empty(size, dtype=xp.complex64)
    _sch_kernel()(
        ((count + 127) // 128,), (128,),
        (*coords, values, np.int32(count), np.int32(width), np.int32(rbs[0]),
         np.int32(start), np.int32(kind), np.int32(slot), np.uint32(nid),
         np.int32(scid), np.float32(gain / sqrt(2)), np.uint64(symbol_bits),
         np.int32(len(ports)), np.uint32(port_bits)),
    )
    return ReferenceSignals(*coords, values)


def _sch(xp, uplink, *, slot, symbols, rbs, n_id=None, n_scid=0, dmrs_type=1,
         layers=1, reference_rb=0, amplitude=1.0, dmrs_ports=None,
         normalize_precoding=False, n_rs_id=None):
    """Shared-channel logical layers, prior to an arbitrary external precoder.

    dmrs_ports contains zero-based DM-RS table rows, one per layer (PDSCH
    port 1000 is row 0). The returned grid port is the layer index. For
    PDSCH normalize_precoding=True models srsRAN's wideband make_identity.
    PUSCH n_rs_id selects the single-layer transform-precoded low-PAPR path.
    """
    slot = _int("slot", slot, 0, 159)
    symbols = _indices("symbols", symbols, 13)
    rbs = _indices("rbs", rbs, 274)
    ref = _int("reference_rb", reference_rb, 0, 0 if uplink else rbs[0])
    n_scid = _int("n_scid", n_scid, 0, 1)
    kind = _int("dmrs_type", dmrs_type, 1, 2)
    layers = _int("layers", layers, 1, 4 if uplink else 8)
    if not isinstance(normalize_precoding, (bool, np.bool_)):
        raise TypeError("normalize_precoding must be bool")
    if uplink and normalize_precoding:
        raise ValueError("normalize_precoding applies to PDSCH only")
    gain = _amplitude(amplitude) / (sqrt(layers) if normalize_precoding else 1.0)
    pattern = _PATTERNS[kind]
    per_rb = len(pattern)
    groups = 2 if kind == 1 else 3
    port_rows = range(layers) if dmrs_ports is None else dmrs_ports
    ports = tuple(_int("dmrs_ports", p, 0, 4 * groups - 1) for p in port_rows)
    if len(ports) != layers or len(set(ports)) != layers:
        raise ValueError("dmrs_ports must supply one distinct table row per layer")
    if any(p >= 2 * groups for p in ports):
        if (len(symbols) % 2 or any(b != a + 1 for a, b in zip(symbols[::2], symbols[1::2]))
                or any(b == a + 1 for a, b in zip(symbols[1::2], symbols[2::2]))):
            raise ValueError("time-domain CDM requires adjacent pairs of symbols")

    if n_rs_id is not None:
        group = _int("n_rs_id", n_rs_id, 0, 1007) % 30
        if not uplink or n_id is not None or n_scid or kind != 1 or ports != (0,):
            raise ValueError("n_rs_id requires PUSCH type 1, row 0 only, no n_id and n_scid=0")
        if rbs[-1] - rbs[0] + 1 != len(rbs):
            raise ValueError("transform-precoded PUSCH requires contiguous rbs")
        # transform_precoding_helpers.h restricts the DFT to factors 2, 3, 5.
        size = len(rbs)
        for factor in (2, 3, 5):
            while size % factor == 0:
                size //= factor
        if size != 1:
            raise ValueError("transform-precoded RB count must have only factors 2, 3, 5")
        low = low_papr_generate_cpu if xp is np else low_papr_generate_gpu
        seq = low(group, 0, 0, 1, per_rb * len(rbs)) * np.float32(gain)
        base = xp.broadcast_to(seq, (len(symbols), seq.size))
    elif xp is not np and rbs[-1] - rbs[0] + 1 == len(rbs):
        return _contiguous_sch_gpu(xp, slot, _int("n_id", n_id, 0, 65535), n_scid,
                                   symbols, rbs, ref, kind, ports, gain)
    else:
        base = _gold_rows(xp, slot, n_id, n_scid, symbols, rbs, ref, per_rb, gain, 14)

    # TS 38.211, DM-RS port tables. Rows in the same CDM group share k.
    # Odd rows alternate sign in frequency. The second half of the table
    # also alternates the sign on the second symbol of each pair.
    p = xp.asarray(ports, dtype=xp.int32)
    delta = ((p // 2) % groups) * kind
    offsets = xp.asarray(pattern, dtype=xp.int32)[None, :] + delta[:, None]
    values = xp.broadcast_to(base, (layers, *base.shape)).copy()
    for layer, row in enumerate(ports):
        if row % 2:
            values[layer, :, 1::2] *= -1
        if row >= 2 * groups:
            values[layer, 1::2, :] *= -1
    return _pack(xp, symbols, rbs, offsets, values)


_PATTERNS = {1: (0, 2, 4, 6, 8, 10), 2: (0, 1, 6, 7)}


def _reserved(xp, *, symbols, rbs, n_rbs, dmrs_type, cdm_groups_without_data):
    """Reserve the scheduled CDM groups across ALL layers, even zero samples."""
    kind = _int("dmrs_type", dmrs_type, 1, 2)
    groups = _int("cdm_groups_without_data", cdm_groups_without_data, 1, kind + 1)
    n_rbs = _int("n_rbs", n_rbs, 1, 275)
    sym = xp.asarray(_indices("symbols", symbols, 13), dtype=xp.int32)
    rb = xp.asarray(_indices("rbs", rbs, n_rbs - 1), dtype=xp.int32)
    offsets = xp.asarray([k + g * kind for g in range(groups) for k in _PATTERNS[kind]],
                         dtype=xp.int32)
    carriers = (12 * rb[:, None] + offsets).ravel()
    mask = xp.zeros((14, 12 * n_rbs), dtype=xp.bool_)
    mask[sym[:, None], carriers] = True
    return mask


def sch_reserved_mask_cpu(**config):
    """Return a [14, 12*n_rbs] NumPy bool mask. True forbids shared-channel data."""
    return _reserved(np, **config)


def sch_reserved_mask_gpu(**config):
    """CuPy version of sch_reserved_mask_cpu, on the current CUDA device."""
    return _reserved(_require_cupy(), **config)


def _generate(xp, channel, config):
    if channel == "pbch":
        return _pbch(xp, **config)
    if channel == "pdcch":
        return _pdcch(xp, **config)
    if channel in ("pdsch", "pusch"):
        return _sch(xp, channel == "pusch", **config)
    if channel == "pucch":
        from .pucch import pucch_dmrs_cpu, pucch_dmrs_gpu
        return (pucch_dmrs_cpu if xp is np else pucch_dmrs_gpu)(**config)
    raise ValueError("channel must be pbch, pdcch, pdsch, pusch or pucch")


def dmrs_generate_cpu(channel: str, **config) -> ReferenceSignals:
    """Generate ordered [port, symbol, subcarrier, value] arrays with NumPy."""
    return _generate(np, channel, config)


def dmrs_generate_gpu(channel: str, **config) -> ReferenceSignals:
    """Generate ordered [port, symbol, subcarrier, value] arrays with CuPy."""
    return _generate(_require_cupy(), channel, config)
