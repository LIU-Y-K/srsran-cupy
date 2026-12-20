"""RFC 0006 在 B-DL、B-UL 和 C-DL 上的接线与独立数值对照。"""
from pathlib import Path

import numpy as np
import pytest

from srsran_cupy import channel_processors as sch
from srsran_cupy.channel_processors import dl
from srsran_cupy.channel_processors._mimo_rx import receive
from srsran_cupy.channel_processors._waveform import WaveformSlot
from srsran_cupy.common.backend import xp, to_host
from test_pdsch_mimo import H, W
from test_precoding_equalization import quantized

pytestmark = pytest.mark.integration


@pytest.fixture
def cases(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "channel_processors"))
    from fixtures9 import fixture
    return fixture


def check_tb(rx, tb):
    from oracle import crc_bits
    assert rx.tb_crc_ok
    np.testing.assert_array_equal(to_host(rx.tb_bytes), tb)
    np.testing.assert_array_equal(to_host(rx.stages["tb_with_crc"]), np.r_[np.unpackbits(tb), crc_bits(tb)])


@pytest.mark.parametrize("down", [True, False])
def test_waveform_siso(cases, down, monkeypatch, tmp_path):
    cfg = cases("pdsch" if down else "pusch", int(down))[0]
    tb = np.random.default_rng(2401).integers(256, size=cfg["tbs_bits"] // 8, dtype=np.uint8)
    tx = (sch.pdsch_tx if down else sch.pusch_tx_offline)(xp.asarray(tb), cfg)
    n = 512 if down else 4096
    slot = WaveformSlot(cfg["numerology"], cfg["grid_n_rb"], n)
    demodulate = slot._rx.demodulate_batch
    observed = []

    def capture(samples, *args):
        observed.append(samples.copy())
        return demodulate(samples, *args)

    monkeypatch.setattr(slot._rx, "demodulate_batch", capture)
    taps = xp.ones((1, 1, 1), xp.complex64)
    # 无损与非零延迟都必须通过真实接收，不能只导出一个受损副本。
    for offset in (0, 1):
        trace = slot.propagate(tx.grid, taps, delays=[0], timing_samples=offset,
                               slot_idx=cfg["slot_index"])
        assert len(observed) == 1
        xp.testing.assert_array_equal(observed.pop(), trace.rx_samples)
        if offset:
            xp.testing.assert_array_equal(trace.rx_samples[:, 1:], trace.tx_samples[:, :-1])
            assert not bool(xp.all(trace.rx_samples == trace.tx_samples))
            assert complex(trace.rx_samples[0, 0]) == 0
        else:
            xp.testing.assert_allclose(trace.rx_grid, tx.grid, atol=1e-5, rtol=1e-5)
        rx = (sch.pdsch_rx_offline if down else sch.pusch_rx)(trace.rx_grid, cfg)
        check_tb(rx, tb)
    path = tmp_path / "waveforms.npz"
    trace.save(path)
    with np.load(path, allow_pickle=False) as saved:
        for key, value in vars(trace).items():
            np.testing.assert_array_equal(saved[key], to_host(value))
    with pytest.raises(FileExistsError):
        trace.save(path)


@pytest.mark.parametrize("down", [True, False], ids=["dl", "ul"])
@pytest.mark.parametrize("cfo", [-50, 50])
def test_carrier_offset(cases, down, cfo):
    cfg = cases("pdsch" if down else "pusch", int(down))[0]
    tb = np.random.default_rng(2403).integers(256, size=cfg["tbs_bits"] // 8, dtype=np.uint8)
    tx = (sch.pdsch_tx if down else sch.pusch_tx_offline)(xp.asarray(tb), cfg)
    n = 512 if down else 4096
    slot = WaveformSlot(0, cfg["grid_n_rb"], n)
    trace = slot.propagate(tx.grid, xp.ones((1, 1, 1), xp.complex64),
                           delays=[0], slot_idx=cfg["slot_index"], cfo_hz=cfo)
    # 从第一个 CP 样点连续计时，不在符号边界重置相位。
    t = np.arange(15 * n) / (15000 * n)
    expected = to_host(trace.tx_samples) * np.exp(2j * np.pi * cfo * t)
    np.testing.assert_allclose(to_host(trace.rx_samples), expected, rtol=1e-6, atol=1e-6)
    lengths = np.tile([40] + [36] * 6, 2) * (n // 512)
    starts = np.cumsum(n + lengths) - n
    fft = np.fft.fft(expected[:, starts[:, None] + np.arange(n)], axis=-1) / n
    half = cfg["grid_n_rb"] * 6
    np.testing.assert_allclose(to_host(trace.rx_grid), fft[:, :, np.arange(-half, half)],
                               rtol=1e-5, atol=1e-5)
    check_tb((sch.pdsch_rx_offline if down else sch.pusch_rx)(trace.rx_grid, cfg), tb)


@pytest.mark.parametrize("known", [True, False], ids=["known", "dmrs"])
@pytest.mark.parametrize("noisy", [False, True], ids=["clean", "unequal"])
def test_two_tap_mimo(cases, known, noisy):
    cfg = cases("pdsch", 1)[0]
    cfg.pop("precoding_convention", None)
    cfg.update(nof_ports=2, nof_layers=2)
    tb = np.random.default_rng(2402).integers(256, size=42, dtype=np.uint8)
    tx = dl._pdsch_tx_2x2(xp.asarray(tb), dict(cfg, precoding_weights=xp.asarray(W, xp.complex64)))
    taps = np.array([H, [[.125j, -.0625], [.0625, .125]]], np.complex64)
    # 固定方差回归，不作为 SNR 扫点。两个端口功率相差 4 倍。
    var = np.array([.002, .008], np.float32)
    rng = np.random.default_rng(3507)
    a, b = rng.standard_normal((2, 2, 7680))
    noise = ((a + 1j*b) * np.sqrt(var[:, None]/2)).astype(np.complex64)
    if not noisy:
        noise.fill(0)
    slot = WaveformSlot(0, 26, 512)
    trace = slot.propagate(tx.grid, xp.asarray(taps), delays=[0, 2], phase_rad=np.pi/2,
                           noise=xp.asarray(noise), slot_idx=cfg["slot_index"])
    samples = to_host(trace.tx_samples).astype(np.complex128)
    expected = taps[0] @ samples
    expected[:, 2:] += taps[1] @ samples[:, :-2]
    np.testing.assert_allclose(to_host(trace.rx_samples), 1j*expected + noise, atol=1e-5, rtol=1e-5)
    ramp = np.exp(-2j*np.pi*np.arange(-156, 156)*2/512)
    physical = 1j*(taps[0, :, :, None] + taps[1, :, :, None]*ramp)
    # 分别截掉各符号的 CP，独立检查噪声 FFT 缩放、负频顺序及实际收端网格。
    cp_len = np.array([40] + [36]*6)
    starts = np.cumsum(np.tile(cp_len, 2) + 512) - 512
    body = noise[:, starts[:, None] + np.arange(512)]
    bins = np.fft.fft(body.astype(np.complex128), axis=-1)[:, :, np.arange(-156, 156)] / 512
    reference = np.einsum("rpk,psk->rsk", physical, to_host(tx.grid)) + bins
    np.testing.assert_allclose(to_host(trace.rx_grid), reference, atol=1e-5, rtol=1e-5)
    truth = np.einsum("rpk,pl->rlk", physical, W)
    options = {"noise_floor": 1e-6}
    if known:
        options["effective"] = xp.asarray(truth, xp.complex64)
        if noisy:
            options["port_variance"] = xp.asarray(var/512)
    rx = receive(trace.rx_grid, cfg, **options)
    check_tb(rx, tb)
    r = rx.stages
    symbols, carriers = to_host(r["data_l"]), to_host(r["data_k"])
    estimated = to_host(r["channel_estimate"])
    for name, ll, kk in [("pilot", 2, np.arange(288, 312, 2)), ("data", symbols, carriers)]:
        err = np.max(np.abs(estimated[:, :, ll, kk] - truth[:, :, kk]))
        if known:
            assert err <= 4 * np.finfo(np.float32).eps
        print(name, "max channel error", err)
    # 按每 RE 的实际 cbf16 输入求逆，避免把估计误差归入 ZF。
    h = quantized(estimated[:, :, symbols, carriers].transpose(2, 0, 1))
    y = quantized(to_host(trace.rx_grid)[:, symbols, carriers].T)
    inv = np.linalg.inv(h)
    ref = np.einsum("klr,kr->kl", inv, y)
    power = to_host(r["noise_variances"])
    if known and noisy:
        np.testing.assert_array_equal(power, var/512)
        for invalid in ([0, 1], [1, -1], [1, np.inf], [np.nan, 1]):
            with pytest.raises(ValueError, match="invalid channel estimate or port noise"):
                receive(trace.rx_grid, cfg, effective=options["effective"],
                        port_variance=xp.asarray(invalid, xp.float32))
        with pytest.raises(ValueError, match="invalid shape"):
            receive(trace.rx_grid, cfg, effective=options["effective"][:, :, :-1])
    variance = np.abs(inv)**2 @ power
    np.testing.assert_allclose(to_host(r["equalized_symbols"]), ref.ravel(), atol=1e-6, rtol=0)
    np.testing.assert_allclose(to_host(r["equalized_variance"]), variance.ravel(), atol=0, rtol=1e-6)
    xp.testing.assert_array_equal(r["data_llr"] <= 0, tx.stages["rate_matched_bits"])
    with pytest.raises(ValueError, match="DMRS"):
        receive(trace.rx_grid, cfg, port_variance=xp.asarray(var/512))
