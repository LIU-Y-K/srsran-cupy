"""Offline report checks, with no long sweep."""

import json

import pytest

from link import summarize


def save(path, plan, rows):
    (path / "plan.json").write_text(json.dumps(plan))
    (path / "rows.jsonl").write_text("\n".join(map(json.dumps, rows)))


@pytest.fixture
def plan():
    return dict(
        backend="numpy", actual="numpy", mode="rx_only", warmup=0, count=2, tb_bits=8
    )


def sample(i):
    return dict(id=i, state="complete", crc_ok=True, error_bits=0, ns=10 + i)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "backend", "crc", "error"])
def test_reject(tmp_path, plan, fault):
    rows = [sample(0), sample(1)]
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows[1]["id"] = 0
    elif fault == "backend":
        plan["backend"] = "cupy"
    elif fault == "crc":
        rows[1]["crc_ok"] = False
    else:
        rows[1]["error_bits"] = 1
    save(tmp_path, plan, rows)
    with pytest.raises(ValueError):
        summarize(tmp_path)


def test_warmup(tmp_path, plan):
    save(
        tmp_path, dict(plan, warmup=1), [dict(sample(-1), ns=500), sample(0), sample(1)]
    )
    assert summarize(tmp_path) == dict(
        count=2, median_ns=10.5, p95_ns=11, p99_ns=11, max_ns=11
    )


def test_missing_and_undetected(tmp_path, plan):
    wrong = dict(
        sample(0),
        error_bits=2,
        evm=[1, 4],
        pilot=[2, 4],
        data=[1, 4],
        observed=8,
        pre=3,
    )
    save(tmp_path, dict(plan, mode="quality"), [wrong, dict(id=1, state="missing")])
    s = summarize(tmp_path)
    assert (s["failed"], s["undetected"], s["missing_bits"]) == (2, 1, 8)
    assert (s["ber"], s["pre_ber"], s["evm"], s["pilot"], s["data"]) == (
        0.25,
        0.375,
        50,
        0.5,
        0.25,
    )


def test_deadline(tmp_path, plan):
    rows = [
        dict(sample(0), end_ns=1500000, waiting=1),
        dict(id=1, state="dropped", end_ns=1000000),
    ]
    save(tmp_path, dict(plan, mode="load", period_ns=1000000), rows)
    result = summarize(tmp_path)
    assert result["backlog"] == 1 and result["drain_ns"] == 500000
    assert result["deadlines_ms"][1]["missed"] == 2
    assert result["deadlines_ms"][2]["missed"] == 1


def test_paired_reference(tmp_path, plan):
    ref = tmp_path / "ref"
    ref.mkdir()
    meta = dict(plan, mode="quality", snr=-10, config={}, seed=1)
    rows = [
        dict(
            sample(i),
            payload=str(i),
            noise=str(i),
            output=str(i),
            evm=[1, 4],
            pilot=[1, 4],
            data=[1, 4],
            observed=8,
            pre=1,
        )
        for i in range(2)
    ]
    save(ref, meta, rows)
    rows[0].update(crc_ok=False, error_bits=1, output="changed")
    save(tmp_path, meta, rows)
    result = summarize(tmp_path, ref)
    assert result["pairs"]["only_current_failed"] == 1 and result["different_ids"] == [
        0
    ]
    rows[1].update(noise="wrong")
    save(tmp_path, meta, rows)
    with pytest.raises(ValueError, match="input mismatch"):
        summarize(tmp_path, ref)


@pytest.mark.parametrize(
    "corruption,crc_ok,errors", [("noise", False, 41), ("swap", True, 173)]
)
def test_load_continues_after_wrong_tb(
    tmp_path, monkeypatch, capsys, corruption, crc_ok, errors
):
    import sys
    import numpy as np
    import link

    # 只替换中间一帧的 IQ，保留真实接收、CRC、落盘及离线复算。
    seed = 37262220
    phy = link.Link("pdsch")
    rng = np.random.default_rng(seed + (1 if corruption == "noise" else 3))
    tb = rng.integers(256, size=42, dtype=np.uint8)
    samples = phy.transmit(link.xp.asarray(tb))[1]
    noise = None
    if corruption == "noise":
        u, v = rng.standard_normal((2, *samples.shape))
        power = link.energy(link.to_host(samples)) / samples.size
        noise = link.xp.asarray(
            ((u + 1j * v) * np.sqrt(power * 5)).astype(np.complex64)
        )
    replacement = phy.channel(samples, noise)
    receive = phy.receive
    ids = iter(range(3))
    monkeypatch.setattr(
        phy, "receive", lambda iq: receive(replacement if next(ids) == 1 else iq)
    )
    monkeypatch.setattr(link, "Link", lambda direction, *, audit: phy)
    # 每帧在到达时开始，100 微秒后完成，不依赖 CI 主机速度。
    ticks = iter([0] + [i * 1000000 + dt for i in range(3) for dt in (0, 0, 100000)])
    monkeypatch.setattr(link, "clock", lambda: next(ticks))
    monkeypatch.setenv("SRSRAN_CUPY_BACKEND", link.xp.__name__)
    out = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "link",
            "load",
            str(out),
            "--count",
            "3",
            "--warmup",
            "0",
            "--seed",
            str(seed),
        ],
    )
    link.main()
    live = json.loads(capsys.readouterr().out)
    plan, rows = link.read(out)
    assert plan["service"] == "rx_only" and plan["busy_wait"]
    assert [r["state"] for r in rows] == ["complete"] * 3
    assert [r["error_bits"] for r in rows] == [0, errors, 0]
    assert rows[1]["crc_ok"] is crc_ok
    assert [r["end_ns"] for r in rows] == [100000, 1100000, 2100000]
    monkeypatch.setattr(sys, "argv", ["link", "report", str(out)])
    link.main()
    assert json.loads(capsys.readouterr().out) == live
    for d in live["deadlines_ms"].values():
        assert (d["completed"], d["missed"], d["on_time_correct"], d["crc_failed"]) == (
            3,
            0,
            2,
            int(not crc_ok),
        )


@pytest.mark.parametrize(
    "mode,warmup,missing",
    [
        ("load", 0, True),
        ("load", 1, False),
        ("rx_only", 0, False),
        ("link_resident", 0, False),
        ("link_host", 0, False),
    ],
)
def test_replay_rejects_invalid_output(mode, warmup, missing):
    from types import SimpleNamespace
    import link

    phy = SimpleNamespace(
        audit=True,
        transmit=lambda x: (None, x),
        channel=lambda x: x,
        receive=lambda iq: SimpleNamespace(
            tb_bytes=iq[:0] if missing else iq,
            tb_crc_ok=False,
            diagnostics={"coding": {"codeblocks": []}},
        ),
    )
    with pytest.raises(
        ValueError, match="missing TB" if missing else "noiseless replay failed"
    ):
        list(
            link.replay(
                phy,
                dict(
                    mode=mode,
                    count=1,
                    warmup=warmup,
                    seed=42,
                    tb_bits=8,
                    period_ns=1000000,
                ),
            )
        )


def test_missing_tb_keeps_available_frontend(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import link

    phy = link.Link("pdsch")
    receive = phy.receive

    def partial(iq):
        rx = receive(iq)
        return SimpleNamespace(
            tb_bytes=rx.tb_bytes[:0],
            stages={k: rx.stages[k] for k in ("data_llr", "equalized_symbols")},
        )

    monkeypatch.setattr(phy, "receive", partial)
    plan = dict(
        mode="quality",
        count=1,
        warmup=0,
        tb_bits=336,
        seed=42,
        snr=40,
        backend=link.xp.__name__,
        actual=link.xp.__name__,
    )
    row = link.trial(phy, plan, 0, None)
    assert row["state"] == "missing" and row["observed"] == 510
    save(tmp_path, plan, [row])
    result = summarize(tmp_path)
    assert result["frontend_frames"] == dict(pre=1, evm=1, pilot=0, data=0)
    assert result["missing_bits"] == 336 and result["pre_ber"] == 0
    assert "evm" in result and "pilot" not in result and "data" not in result


@pytest.mark.parametrize("mode", ["rx_only", "link_host", "link_resident", "load"])
def test_pusch_timing_audit(tmp_path, monkeypatch, mode):
    import link
    import sys

    monkeypatch.setenv("SRSRAN_CUPY_BACKEND", link.xp.__name__)
    rows = []
    for audit in (True, False):
        out = tmp_path / str(audit)
        args = [
            "link",
            mode,
            str(out),
            "--direction",
            "pusch",
            "--count",
            "1",
            "--warmup",
            "0",
        ]
        monkeypatch.setattr(sys, "argv", args if audit else args + ["--no-audit"])
        link.main()
        plan, samples = link.read(out)
        assert plan["audit"] is audit and summarize(out)["audit"] is audit
        rows.append(samples[0])
    for key in ("payload", "output", "crc_ok", "error_bits", "iterations"):
        assert rows[0][key] == rows[1][key]


def test_pusch_audit_stages():
    import link

    full = link.Link("pusch")
    fast = link.Link("pusch", audit=False)
    tb = link.xp.arange(full.cfg["tbs_bits"] // 8, dtype=link.xp.uint8)
    iq = full.channel(full.transmit(tb)[1])
    a, b = full.receive(iq), fast.receive(iq)
    assert a.tb_crc_ok and b.tb_crc_ok
    assert "front_rx_port0_dmrs_ls" in a.stages.keys() - b.stages.keys()
    for key, value in b.stages.items():
        assert link.to_host(value).tobytes() == link.to_host(a.stages[key]).tobytes()
    with pytest.raises(ValueError, match="quality"):
        link.trial(fast, {}, 0, None)
    with pytest.raises(ValueError, match="mismatch"):
        next(link.replay(fast, {"audit": True}))


@pytest.mark.parametrize(
    "mode,direction", [("quality", "pusch"), ("report", "pusch"), ("rx_only", "pdsch")]
)
def test_reject_no_audit(tmp_path, monkeypatch, mode, direction):
    import link
    import sys

    args = ["link", mode, str(tmp_path), "--direction", direction, "--no-audit"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="--no-audit"):
        link.main()


@pytest.mark.parametrize("audit", [False, "false", 0, None])
def test_reject_invalid_audit_plan(tmp_path, plan, audit):
    save(
        tmp_path,
        dict(plan, audit=audit, config={"direction": "pdsch"}),
        [sample(0), sample(1)],
    )
    with pytest.raises(ValueError, match="audit"):
        summarize(tmp_path)
