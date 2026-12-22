"""Small, inspectable cases for integration and inputs outside the .dat files."""
import numpy as np
import pytest

import srsran_cupy.sequences as seq


@pytest.fixture(params=[pytest.param("cpu", marks=pytest.mark.cpu), pytest.param("gpu", marks=pytest.mark.gpu)])
def api(request):
    if request.param == "cpu":
        return np, seq.dmrs_generate_cpu, seq.sch_reserved_mask_cpu, seq.map_reference_cpu
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA unavailable: {exc}")
    return cp, seq.dmrs_generate_gpu, seq.sch_reserved_mask_gpu, seq.map_reference_gpu


def test_single_rb_known_bits(api):
    xp, generate, reserve, scatter = api
    # 00 01 00 10 10 00 for c_init=33423444. First RB, port 1000.
    opts = dict(symbols=(2,), rbs=(0,), dmrs_type=1)
    refs = generate("pdsch", slot=0, n_id=42, **opts)
    target = xp.asarray([1+1j, 1-1j, 1+1j, -1+1j, -1+1j, 1+1j], dtype=xp.complex64) / np.sqrt(2.)
    xp.testing.assert_allclose(refs.value, target, atol=1e-7, rtol=0)
    xp.testing.assert_array_equal(refs.subcarrier, xp.arange(0, 12, 2))
    used = reserve(**opts, n_rbs=1, cdm_groups_without_data=1)
    grid = xp.zeros((1, 14, 12), dtype=xp.complex64)
    grid[0, 2, ~used[2]] = 3j
    scatter(refs, grid)
    xp.testing.assert_array_equal(grid[0, 2, 1::2], xp.full(6, 3j))
    xp.testing.assert_array_equal(grid[0, 2, ::2], refs.value)


def test_ssb_offset_half_frame_multiple_ports(api):
    xp, generate, _, _ = api
    opts = dict(phys_cell_id=1007, ssb_idx=3, first_symbol=10, first_subcarrier=17)
    r = generate("pbch", l_max=4, half_frame=1, amplitude=2, ports=(1, 3), **opts)
    # Effective SSB index 7, no half-frame bit when L_max=8 or 64.
    other = generate("pbch", phys_cell_id=1007, ssb_idx=63, l_max=64)
    xp.testing.assert_array_equal(r.value, 2 * xp.tile(other.value, 2))
    xp.testing.assert_array_equal(r.port, xp.repeat(xp.asarray([1, 3]), 144))
    assert len(r) == 288
    xp.testing.assert_array_equal(r.subcarrier[60:84],
        20 + xp.asarray([*range(0, 48, 4), *range(192, 240, 4)]))
    xp.testing.assert_array_equal(r.symbol[:144], xp.asarray([11]*60 + [12]*24 + [13]*60))


@pytest.mark.parametrize("kind, per_rb", [(1, 6), (2, 4)])
def test_nonzero_reference_and_holes(api, kind, per_rb):
    xp, generate, _, _ = api
    opts = dict(n_id=65535, slot=153, symbols=(2, 11), n_scid=1, dmrs_type=kind)
    a = generate("pdsch", **opts, rbs=(17, 19), reference_rb=16)
    b = generate("pdsch", **opts, rbs=range(4))
    expected = b.value.reshape(2, 4, per_rb)[:, 1::2, :].ravel()
    xp.testing.assert_array_equal(a.value, expected)
    xp.testing.assert_array_equal(a.subcarrier, 192 + b.subcarrier.reshape(2, 4, per_rb)[:, 1::2, :].ravel())


def test_pdcch_extended_cp_and_gap(api):
    xp, generate, _, _ = api
    opts = dict(n_id=65535, slot=39, start_symbol=10, duration=2, symbols_per_slot=12)
    a = generate("pdcch", **opts, rbs=(3, 5), reference_rb=3)
    b = generate("pdcch", **opts, rbs=(0, 1, 2))
    xp.testing.assert_array_equal(a.value, b.value.reshape(2, 3, 3)[:, ::2].ravel())
    xp.testing.assert_array_equal(a.subcarrier[:6], xp.asarray([37, 41, 45, 61, 65, 69]))


@pytest.mark.parametrize("kind, row, delta", [(1, 7, 1), (2, 11, 4)])
def test_cdm_time_and_frequency_cover_codes(api, kind, row, delta):
    xp, generate, reserve, _ = api
    cfg = dict(dmrs_type=kind, symbols=(2, 3, 10, 11), rbs=(0, 1))
    refs = generate("pdsch", **cfg, slot=1, n_id=7, layers=2, dmrs_ports=(0, row))
    values = refs.value.reshape(2, 4, -1)
    expected = values[0].copy()
    expected[:, 1::2] *= -1
    expected[1::2] *= -1
    xp.testing.assert_array_equal(values[1], expected)
    k = refs.subcarrier.reshape(2, -1)
    xp.testing.assert_array_equal(k[1], k[0] + delta)
    mask = reserve(**cfg, n_rbs=3, cdm_groups_without_data=kind + 1)
    assert mask.shape == (14, 36) and mask.dtype == xp.bool_
    expected_mask = xp.zeros_like(mask)
    expected_mask[2:4, :24] = True
    expected_mask[10:12, :24] = True
    xp.testing.assert_array_equal(mask, expected_mask)


def test_pusch_dft_precoding_single_layer(api):
    xp, generate, _, _ = api
    a = generate("pusch", slot=5, n_rs_id=37, symbols=(2, 9), rbs=(23, 24))
    b = generate("pusch", slot=0, n_rs_id=7, symbols=(3,), rbs=(0, 1))
    xp.testing.assert_array_equal(a.value, xp.tile(b.value, 2))
    xp.testing.assert_array_equal(a.subcarrier, xp.tile(b.subcarrier + 23 * 12, 2))


@pytest.mark.gpu
@pytest.mark.parametrize("channel, options", [
    ("pdsch", dict(symbols=(2,), rbs=range(24, 26), reference_rb=1)),
    ("pusch", dict(symbols=(2,), rbs=range(246, 258))),
    ("pdsch", dict(symbols=range(14), rbs=range(275), layers=4, dmrs_ports=(3, 2, 1, 0))),
    ("pdsch", dict(symbols=(0, 1, 4, 5, 8, 9, 12, 13), rbs=range(250, 275),
                   reference_rb=249, dmrs_type=2, layers=8,
                   dmrs_ports=(0, 1, 2, 3, 4, 5, 6, 11), normalize_precoding=True)),
    ("pusch", dict(symbols=(12, 13), rbs=(274,), dmrs_type=2,
                   layers=4, dmrs_ports=(11, 0, 7, 5))),
])
def test_contiguous_gpu_matches_cpu_on_current_stream(channel, options):
    """Check far offsets, packed symbol/row indices and retained results."""
    import cupy as cp

    config = dict(slot=159, n_id=65535, n_scid=1, amplitude=1.4142, **options)
    expected = seq.dmrs_generate_cpu(channel, **config)
    with cp.cuda.Stream(non_blocking=True) as stream:
        actual = seq.dmrs_generate_gpu(channel, **config)
        second = seq.dmrs_generate_gpu(channel, **(config | {"n_id": 0}))
        stream.synchronize()
    for name in ("port", "symbol", "subcarrier", "value"):
        column = getattr(actual, name)
        assert column.dtype == getattr(expected, name).dtype
        assert not cp.may_share_memory(column, getattr(second, name))
        np.testing.assert_array_equal(column.get(), getattr(expected, name))


@pytest.mark.gpu
@pytest.mark.parametrize("kind, per_rb", [(1, 6), (2, 4)])
def test_fused_dmrs_uses_public_gold_bit_order_and_offset(kind, per_rb):
    import cupy as cp

    slot, nid, scid = 9, 26470, 1
    symbols, rbs, ref = (2, 5, 11), range(24, 39), 1
    pilots = seq.dmrs_generate("pdsch", slot=slot, n_id=nid, n_scid=scid,
                               symbols=symbols, rbs=rbs, reference_rb=ref, dmrs_type=kind)
    seeds = [((14 * slot + l + 1) * (2 * nid + 1) * 2**17 + 2 * nid + scid) % 2**31
             for l in symbols]
    expected = seq.gold_bits(seeds, 2 * per_rb * len(rbs), offset=2 * per_rb * (rbs[0] - ref))
    # Row 0 has no CDM sign flips. Each complex64 stores I then Q.
    bits = (pilots.value.view(cp.float32) < 0).astype(cp.uint8)
    cp.testing.assert_array_equal(bits.reshape(len(symbols), -1), expected)


@pytest.mark.cpu
@pytest.mark.parametrize("opts", [
    {"n_id": -1}, {"slot": 160}, {"symbols": (0, 14)}, {"symbols": ()},
    {"rbs": (2, 2)}, {"rbs": (3, 2)}, {"rbs": (275,)}, {"rbs": (False,)},
    {"reference_rb": 1}, {"amplitude": np.nan}, {"amplitude": 1e-60},
    {"dmrs_type": 0}, {"n_scid": 2}, {"layers": 0}, {"layers": 9},
    {"dmrs_ports": (8,)}, {"dmrs_ports": (1, 1), "layers": 2},
    {"dmrs_ports": (4,)}, {"n_rs_id": 24}, {"normalize_precoding": 2},
])
def test_invalid_shared_channel(opts):
    args = dict(n_id=1, slot=0, rbs=(0,), symbols=(2,))
    with pytest.raises((TypeError, ValueError)):
        seq.dmrs_generate_cpu("pdsch", **(args | opts))


@pytest.mark.cpu
@pytest.mark.parametrize("channel,opts", [
    ("pusch", dict(n_rs_id=1, slot=1, symbols=(5,), rbs=range(14))),
    ("pusch", dict(n_rs_id=1, slot=1, symbols=(5,), rbs=(1, 3))),
    ("pusch", dict(n_rs_id=1, n_id=1, slot=1, symbols=(5,), rbs=(0,))),
    ("pdcch", dict(n_id=2, slot=40, rbs=(0,), start_symbol=0, duration=2, symbols_per_slot=12)),
    ("pbch", dict(phys_cell_id=1008, ssb_idx=0, l_max=8)),
    ("pbch", dict(phys_cell_id=10, ssb_idx=4, l_max=4)),
    ("pbch", dict(phys_cell_id=10, ssb_idx=3, l_max=5)),
    ("unknown", {}),
])
def test_bad_channel_arguments(channel, opts):
    with pytest.raises(ValueError):
        seq.dmrs_generate_cpu(channel, **opts)


@pytest.mark.cpu
def test_reserved_mask_bounds():
    with pytest.raises(ValueError):
        seq.sch_reserved_mask_cpu(symbols=(2,), rbs=(0,), n_rbs=1, dmrs_type=1, cdm_groups_without_data=3)
