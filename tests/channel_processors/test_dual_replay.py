"""从独立的双路时域记录接收。记录经过混合和干扰，不能靠读回发送网格通过。"""
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
import pytest


@pytest.fixture(scope="module")
def replay():
    example = Path(__file__).resolve().parents[2] / "examples/channel_processors/dual.py"
    return runpy.run_path(str(example))


@pytest.mark.parametrize("tpmi", [None, 0, 1, 2])
def test_replay_iq(replay, tmp_path, tpmi):
    up = tpmi is not None
    direction = "pusch" if up else "pdsch"
    n = 4096 if up else 512
    cfg = replay["config"](up, tpmi)
    cfg.update(dmrs_symbols=[2, 9], rnti=2001)
    config = tmp_path / "radio.json"
    config.write_text(json.dumps(cfg), encoding="utf-8")
    options = ["--config", str(config), "--dft-size", str(n)]
    tx, signal, result = [tmp_path / name for name in ("tx.npy", "iq.npy", "rx.npz")]
    main = replay["main"]
    main([direction, "tx", str(tx), *options])
    x = np.load(tx, allow_pickle=False)
    assert x.shape == (2, n * 15) and x.dtype == np.complex64
    # 复矩阵混合两路，第二条径延迟 3 个采样点，频偏从 CP 起连续累积。
    y = np.array([[1, .25j], [.5, 1]]) @ x
    y[:, 3:] += .08j * x[::-1, :-3]
    y *= np.exp(1j * (.3 + 2*np.pi*50*np.arange(x.shape[1]) / (15000*n)))
    samples = np.ascontiguousarray(y, dtype=np.complex64)
    np.save(signal, samples, allow_pickle=False)
    args = [direction, "rx", str(signal), *options, "--save-rx", str(result)]
    assert main(args) == 0
    tb = np.random.default_rng(2401).integers(256, size=cfg["tbs_bits"] // 8, dtype=np.uint8)
    with np.load(result, allow_pickle=False) as z:
        meta = json.loads(z["metadata"].item())
        assert meta["input_sha256"] == hashlib.sha256(samples).hexdigest()
        assert meta["config"] == cfg and meta["dft_size"] == n
        assert meta["tb_crc_ok"] and meta["diagnostics"]["nof_layers"] == 2
        np.testing.assert_array_equal(z["received_tb"], tb)
        assert z["input_grid"].shape == (2, 14, cfg["grid_n_rb"] * 12)
        # mu=0，首符号长 CP。独立 FFT 确认接收器消费的是受损波形。
        start = n * 160 // 2048
        fft = np.fft.fftshift(np.fft.fft(samples[:, start:start+n], axis=1), axes=1) / n
        half = 6 * cfg["grid_n_rb"]
        np.testing.assert_allclose(z["input_grid"][:, 0], fft[:, n//2-half:n//2+half],
                                   rtol=0, atol=1e-6)
        assert z["data_llr"].size == meta["diagnostics"]["G"]
    with pytest.raises(FileExistsError):
        main(args)
    # 错误 RNTI 仍要保存失败结果，方便查清在哪个阶段出错。
    cfg["rnti"] ^= 1
    config.write_text(json.dumps(cfg), encoding="utf-8")
    failed = tmp_path / "failed.npz"
    assert main(args[:-1] + [str(failed)]) == 1
    with np.load(failed, allow_pickle=False) as z:
        assert not json.loads(z["metadata"].item())["tb_crc_ok"]
        assert not np.array_equal(z["received_tb"], tb)


def test_iq_contract(replay):
    cfg = replay["config"](False, None)
    read = replay["_rx_grid"]
    x = np.zeros((2, 7680), np.complex64)
    for bad in (x[:1], x.T.copy(), x[:, :-1].copy(), x[:, ::-1]):
        with pytest.raises(ValueError):
            read(bad, cfg, 512)
    with pytest.raises(TypeError):
        read(x.astype(np.complex128), cfg, 512)
    x[0, 0] = np.nan  # 即使异常点处于 CP 区间也应拒绝。
    with pytest.raises(ValueError):
        read(x, cfg, 512)


def test_grid_replay(replay, tmp_path):
    path = str(tmp_path / "grid.npy")
    main = replay["main"]
    main(["pdsch", "tx", path])
    assert main(["pdsch", "rx", path]) == 0
    with pytest.raises(SystemExit) as error:
        main(["pusch", "rx", path, "--tpmi", "1", "--config", "unused.json"])
    assert error.value.code == 2
