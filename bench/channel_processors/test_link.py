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
