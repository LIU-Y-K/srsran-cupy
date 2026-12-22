# ruff: noqa: E402
"""RFC 0007 SISO desktop experiments. No board or real-time pass criterion."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from functools import partial
from time import perf_counter_ns as clock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / x) for x in ("src", "tests/channel_processors", "tools")]
from fixtures9 import fixture
from link_metrics import quality, delivery
from srsran_cupy import channel_processors as sch
from srsran_cupy.common.backend import xp, GPU, to_host
from srsran_cupy.lower_phy import OfdmModulator, OfdmDemodulator, apply_channel

MODES = ("rx_only", "link_resident", "link_host")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def sync():
    if GPU:
        xp.cuda.runtime.deviceSynchronize()


def energy(a):
    return float(np.sum(np.abs(a.astype(np.complex128)) ** 2))


class Link:
    def __init__(self, direction, *, audit=True):
        check(type(audit) is bool, "audit must be boolean")
        check(audit or direction == "pusch", "only PUSCH can disable audit")
        self.audit = audit
        self.down = direction == "pdsch"
        self.cfg = fixture(direction, int(self.down))[0]
        if self.down:
            self.cfg["precoding_weights"] = [[[1.0, 0.0]]]
        check(
            self.cfg["new_data"] and self.cfg["numerology"] == 0,
            "requires independent mu=0 slots",
        )
        self.tx = sch.pdsch_tx if self.down else sch.pusch_tx_offline
        self.rx = sch.pdsch_rx_offline if self.down else sch.pusch_rx
        if not audit:
            from srsran_cupy.channel_processors.ul import _pusch_rx

            self.rx = partial(_pusch_rx, allow_empty=False, audit=False)
        n = 512 if self.down else 4096
        self.mod = OfdmModulator(0, self.cfg["grid_n_rb"], n)
        self.demod = OfdmDemodulator(0, self.cfg["grid_n_rb"], n, scale=1 / n)
        self.fs = n * 15000
        self.taps = xp.ones((1, 1, 1), xp.complex64)

    def transmit(self, tb):
        t = self.tx(tb, self.cfg)
        return t, self.mod.modulate_batch(t.grid[None], self.cfg["slot_index"])

    def channel(self, x, noise=None):
        return apply_channel(
            x, self.taps, delays=[0], sample_rate_hz=self.fs, noise=noise
        )

    def receive(self, iq):
        grid = self.demod.demodulate_batch(iq, 1, self.cfg["slot_index"])[0]
        return self.rx(grid, self.cfg)


def outcome(i, tb, rx):
    y = to_host(rx.tb_bytes)
    if y is None or y.shape != tb.shape:
        return dict(id=i, state="missing")
    check(y.dtype == np.uint8, "TB dtype")
    return dict(
        id=i,
        state="complete",
        crc_ok=bool(rx.tb_crc_ok),
        error_bits=int(np.unpackbits(tb ^ y).sum()),
        output=sha(y),
        iterations=[cb["iterations"] for cb in rx.diagnostics["coding"]["codeblocks"]],
    )


def trial(link, plan, i, source):
    check(link.audit, "quality requires full audit")
    rng = np.random.default_rng(plan["seed"] + i)
    tb = rng.integers(256, size=plan["tb_bits"] // 8, dtype=np.uint8)
    t, samples = link.transmit(xp.asarray(tb))
    a = t.stages
    symbol_idx, k = (to_host(a["data_" + key]).ravel() for key in ("l", "k"))
    dc = np.zeros_like(k, bool) if link.down else k == link.cfg["dc_position"]
    check(dc.sum() == (0 if link.down else 13), "DC plan")
    power = energy(to_host(samples)) / samples.size
    calibration = power if source is None else source["power"]
    u, v = rng.standard_normal((2, *samples.shape))
    z = ((u + 1j * v) * math.sqrt(calibration * 10 ** (-plan["snr"] / 10) / 2)).astype(
        np.complex64
    )
    row = dict(
        payload=sha(tb),
        noise=sha(z),
        power=calibration,
        measured_db=10 * math.log10(power * samples.size / energy(z)),
    )
    if source is not None:
        check(
            all(row[key] == source[key] for key in ("noise", "payload")),
            "replay input mismatch",
        )
    rx = link.receive(link.channel(samples, xp.asarray(z)))
    row.update(outcome(i, tb, rx))
    # 缺失 TB 时，按实际返回的前端字段分别统计，避免只保留成功译码的样本。
    complete = row["state"] == "complete"
    b = rx.stages if complete else getattr(rx, "stages", {}) or {}
    if complete or "data_llr" in b:
        llr = to_host(b["data_llr"]).reshape(-1, 2)
        check(
            llr.size == (510 if link.down else 3744) and np.all(llr[dc] == 0),
            "LLR layout",
        )
        bits = to_host(a["rate_matched_bits"]).reshape(-1, 2)
        row.update(
            pre=int(np.count_nonzero(((llr <= 0) != bits)[~dc])),
            observed=int(2 * (~dc).sum()),
        )
    variance = "front_rx_equalized_noise_variance"
    if not link.down and (complete or variance in b):
        var = to_host(b[variance]).ravel()
        check(
            np.array_equal(np.isposinf(var), dc)
            and np.all(np.isfinite(var[~dc]) & (var[~dc] > 0)),
            "DC variance",
        )
    eq_key = "equalized_symbols" if link.down else "front_rx_equalized_symbols"
    if complete or eq_key in b:
        eq = to_host(b[eq_key]).ravel()
        q = to_host(a["qam"]).ravel()
        row["evm"] = [energy(eq[~dc] - q[~dc]), energy(q[~dc])]
    h_key = "channel_estimate" if link.down else "front_rx_port0_channel_before_dc"
    if complete or h_key in b:
        h = to_host(b[h_key]).reshape(14, -1)
        pilot = to_host(a["dmrs_mask"]).reshape(-1, 14, h.shape[1]).any(0)
        row["pilot"] = [energy(h[pilot] - 1), int(pilot.sum())]
        row["data"] = [energy(h[symbol_idx, k][~dc] - 1), int((~dc).sum())]
    return row


def replay(link, plan):
    check(plan.get("audit", True) is link.audit, "audit mode mismatch")
    # 固定 32 个独立输入，按序循环；队列里只保存预定到达的编号。
    bank = []
    for i in range(32):
        tb = np.random.default_rng(plan["seed"] + i).integers(
            256, size=plan["tb_bits"] // 8, dtype=np.uint8
        )
        x = xp.asarray(tb)
        iq = link.channel(link.transmit(x)[1])
        bank.append((tb, x, iq))
    mode = plan["mode"]

    def execute(i):
        tb, x, iq = bank[i % 32]
        sync()
        begin = clock()
        if mode in ("link_host", "link_resident"):
            iq = link.channel(
                link.transmit(xp.asarray(tb) if mode == "link_host" else x)[1]
            )
        r = link.receive(iq)
        if mode == "link_host":
            host = to_host(r.tb_bytes)
        sync()
        end = clock()
        row = outcome(i, tb, r)
        if mode == "load" and i >= 0:
            # 完整错块也占用服务时间。缺失 TB 不属于 delivery 接受的负载状态。
            check(row["state"] == "complete", "missing TB in load replay")
        else:
            check(
                row.get("crc_ok") and row["error_bits"] == 0, "noiseless replay failed"
            )
        if mode == "link_host":
            check(sha(host) == row["output"], "host transfer")
        return dict(row, ns=end - begin, payload=sha(tb)), begin, end

    for i in range(-plan["warmup"], 0):
        yield execute(i)[0]
    if mode != "load":
        for i in range(plan["count"]):
            yield execute(i)[0]
        return
    # 预排固定到达时刻，忙时累积等待项，队满时尾丢弃。
    from collections import deque

    waiting = deque()
    cursor = 0
    sync()
    start = clock()
    while cursor < plan["count"] or waiting:
        now = clock() - start
        while cursor < plan["count"] and cursor * plan["period_ns"] <= now:
            if len(waiting) < 32:
                waiting.append(cursor)
            else:
                yield dict(
                    id=cursor, state="dropped", end_ns=cursor * plan["period_ns"]
                )
            cursor += 1
        if waiting:
            row, begin, end = execute(waiting.popleft())
            yield dict(
                row,
                begin_ns=begin - start,
                end_ns=end - start,
                waiting=len(waiting) + 1,
            )


def read(folder):
    plan = json.loads((folder / "plan.json").read_bytes())
    # 旧版没有开关，所有归档均使用完整审计。
    audit = plan.get("audit", True)
    check(type(audit) is bool, "audit must be boolean")
    check(
        audit
        or (
            plan["mode"] in (*MODES, "load")
            and plan.get("config", {}).get("direction") == "pusch"
        ),
        "invalid audit mode",
    )
    rows = [
        json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()
    ]
    check(plan["backend"] == plan["actual"], "backend mismatch")
    check(plan["count"] > 0 and plan["warmup"] >= 0, "invalid trial budget")
    if plan["mode"] in MODES:
        check(
            all(
                r["state"] == "complete"
                and r["crc_ok"] is True
                and r["error_bits"] == 0
                and r["ns"] > 0
                for r in rows
            ),
            "invalid timing trial",
        )
    check(
        sorted(r["id"] for r in rows) == list(range(-plan["warmup"], plan["count"])),
        "incomplete trial IDs",
    )
    return plan, sorted((r for r in rows if r["id"] >= 0), key=lambda r: r["id"])


def summarize(folder, reference=None):
    plan, rows = read(folder)
    metadata = {"audit": plan["audit"]} if "audit" in plan else {}
    check(reference is None or plan["mode"] == "quality", "pair quality runs only")
    if plan["mode"] == "quality":
        result = quality(plan, rows)
        if reference is not None:
            other, base = read(reference)
            check(
                all(other[k] == plan[k] for k in ("mode", "seed", "config", "snr"))
                and len(base) >= len(rows),
                "incompatible reference",
            )
            quality(other, base)
            counts = dict(
                both_ok=0, both_failed=0, only_reference_failed=0, only_current_failed=0
            )
            differences = []
            for left, right in zip(base, rows):
                check(
                    all(left[k] == right[k] for k in ("payload", "noise")),
                    "replay input mismatch",
                )
                a, b = (
                    r["state"] == "complete" and r["crc_ok"] and not r["error_bits"]
                    for r in (left, right)
                )
                if a == b:
                    counts["both_ok" if a else "both_failed"] += 1
                else:
                    counts["only_current_failed" if a else "only_reference_failed"] += 1
                if a != b or left.get("output") != right.get("output"):
                    differences.append(left["id"])
            result.update(pairs=counts, different_ids=differences)
        coverage = {}
        for k in ("evm", "pilot", "data", "pre"):
            available = [r for r in rows if r["state"] == "complete" or k in r]
            coverage[k] = len(available)
            if not available:
                continue
            if k == "pre":
                result["pre_ber"] = sum(r["pre"] for r in available) / sum(
                    r["observed"] for r in available
                )
            else:
                a, b = map(sum, zip(*(r[k] for r in available)))
                result[k] = 100 * math.sqrt(a / b) if k == "evm" else a / b
        result["frontend_frames"] = coverage
        result.update(metadata)
        return result
    if plan["mode"] == "load":
        stop = (plan["count"] - 1) * plan["period_ns"]
        return dict(
            **metadata,
            peak=max(r.get("waiting", 0) for r in rows),
            backlog=sum(r["end_ns"] > stop for r in rows),
            drain_ns=max(r["end_ns"] for r in rows) - stop,
            deadlines_ms={
                ms: delivery(dict(plan, deadline_ns=ms * 1000000), rows)
                for ms in (1, 2, 4, 8)
            },
        )
    ns = sorted(r["ns"] for r in rows)
    return dict(
        **metadata,
        count=len(ns),
        median_ns=statistics.median(ns),
        p95_ns=ns[math.ceil(0.95 * len(ns)) - 1],
        p99_ns=ns[math.ceil(0.99 * len(ns)) - 1],
        max_ns=ns[-1],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*MODES, "load", "quality", "report"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--direction", choices=("pdsch", "pusch"), default="pdsch")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2401)
    parser.add_argument("--snr", type=float)
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--no-audit",
        action="store_true",
        help="skip PUSCH diagnostic recomputation for timing/load only",
    )
    args = parser.parse_args()
    check(
        not args.no_audit
        or (args.direction == "pusch" and args.mode in (*MODES, "load")),
        "--no-audit requires PUSCH timing or load",
    )
    if args.mode == "report":
        print(json.dumps(summarize(args.out, args.reference), allow_nan=False))
        return
    check(
        args.count > 0 and args.warmup >= 0 and args.seed >= 0, "invalid trial budget"
    )
    check(
        (args.mode == "quality") == (args.snr is not None),
        "only quality requires --snr",
    )
    check(args.snr is None or math.isfinite(args.snr), "invalid SNR")
    backend = os.environ.get("SRSRAN_CUPY_BACKEND")
    check(backend == xp.__name__, "set SRSRAN_CUPY_BACKEND explicitly")
    link = Link(args.direction, audit=not args.no_audit)
    plan = dict(
        audit=link.audit,
        mode=args.mode,
        service="rx_only" if args.mode == "load" else args.mode,
        busy_wait=args.mode == "load",
        count=args.count,
        seed=args.seed,
        backend=backend,
        actual=xp.__name__,
        warmup=0 if args.mode == "quality" else args.warmup,
        snr=args.snr,
        config=link.cfg,
        tb_bits=link.cfg["tbs_bits"],
        period_ns=1000000,
        numpy=np.__version__,
        version=xp.__version__,
        device=xp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        if GPU
        else "CPU",
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        script=sha(Path(__file__).read_bytes()),
    )
    ref = None
    if args.reference:
        other, ref = read(args.reference)
        check(
            args.mode == "quality"
            and len(ref) >= args.count
            and all(
                other[k] == json.loads(json.dumps(plan[k]))
                for k in ("mode", "config", "snr", "seed")
            ),
            "incompatible reference",
        )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2))
    if args.mode == "quality":
        rows = (
            trial(link, plan, i, None if ref is None else ref[i])
            for i in range(args.count)
        )
    else:
        rows = replay(link, plan)
    with (args.out / "rows.jsonl").open("x") as f:
        # 避免磁盘写入进入持续输入的测量窗口。
        for row in list(rows) if args.mode == "load" else rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps(summarize(args.out, args.reference), allow_nan=False))


if __name__ == "__main__":
    main()
