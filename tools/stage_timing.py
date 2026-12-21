"""Diagnostic synchronized stage timings for the two RFC 0007 SISO paths."""
import argparse
import ast
from collections import defaultdict
from contextlib import contextmanager
import importlib
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from records import fingerprint, write_csv, write_json

ROOT = Path(__file__).resolve().parents[1]

# Resolve exact function objects, not names seen in unrelated modules.
FUNCTIONS = {
    "channel_processors.resources": "plan_resources",
    "channel_processors._coding": "encode_transport_block decode_transport_block",
    "channel_coding.ldpc": "segment_tx encode rate_match segment_rx rate_dematch decode",
    "channel_coding.crc": "crc_bits crc_check",
    "channel_processors.modem": "gold_bits scramble_bits modulate bf16_compatible "
                                "public_soft_demodulate demap descramble_llr",
    "modulation": "Scrambler.__init__ GoldSequenceGenerator.__init__ Scrambler.scramble_bits "
                  "ModulationMapper.__init__ ModulationMapper.modulate DemodulationMapper.__init__ "
                  "DemodulationMapper.demodulate_soft Descrambler.__init__ Descrambler.descramble_soft",
    "precoding": "map_layers apply_precoding",
    "channel_processors._pilots": "generate_dmrs",
    "sequences": "map_reference",
    "lower_phy": "OfdmModulator.modulate_batch apply_channel OfdmDemodulator.demodulate_batch",
    "channel_processors._public_estimation": "estimate equalize",
    "channel_estimation": "estimate_channel equalize",
    "channel_processors._ul_front_fast": "estimate_ports _audit_ports _audit_arrays",
    "channel_processors.uci": "demux_decode",
}

# Report labels that differ from the function name.
LABELS = {"_audit_ports": "port_audit"}

# The CuPy path keeps one set of group 2 objects per thread, device and stream
# and computes the physical QPSK LLR in a fused kernel. After the untraced
# baseline these calls no longer occur. They are still recorded when they run.
# NumPy builds the objects and calls demap on every slot, so they stay required.
GPU_OPTIONAL = {
    "channel_processors.modem": "demap",
    "modulation": "Scrambler.__init__ GoldSequenceGenerator.__init__ ModulationMapper.__init__ "
                  "DemodulationMapper.__init__ Descrambler.__init__",
}

# Direct assignment targets delimit inline spans. A None label ends a span.
# Only instrument the steady, single-layer path. Missing boundaries must fail.
REGIONS = {
    "channel_processors.dl._transmit": [
        ("grid", "data_grid_write"), ("start_rb", None),
        ("dmrs_bits, dmrs_inits", "dmrs_gold_audit"), ("stages", None)],
    "channel_estimation.estimator.estimate_channel": [
        ("received", "pilot_ls"), ("cfo", "cfo_compensation"), ("filtered", "smoothing"),
        ("predicted_per_layer", "noise_estimate"), ("freq", "frequency_interpolation"),
        ("h_full", "time_expansion")],
    "channel_processors.ul.pdsch_rx_offline": [
        ("received", "pilot_audit"), ("public", None),
        ("channel_grid", "extract_data"), ("equalized, equalized_variance", None)],
    "channel_processors._ul_front.receive": [
        ("channel", "extract_data"), ("equalized, variance", None)],
    # Public estimate, then DC masking, then the separate port audit and stage export.
    "channel_processors._ul_front_fast.estimate_ports": [
        ("noise", "dc_mask"), ("stages", None)],
}


def boundaries(fn, regions):
    source, start = inspect.getsourcelines(fn)
    body = ast.parse("".join(source)).body[0].body
    targets = {}
    for stmt in body:
        if isinstance(stmt, ast.Assign):
            target = ast.unparse(stmt.targets[0]).strip("()")
            targets.setdefault(target, []).append(start + stmt.lineno - 1)
    lines = {}
    for target, label in regions:
        matches = targets.get(target, [])
        if len(matches) != 1:
            raise ValueError(f"Ambiguous or absent stage boundary {fn.__name__}: {target}")
        lines[matches[0]] = label
    if list(lines) != sorted(lines):
        raise ValueError(f"Stage order changed in {fn.__name__}")
    return lines


def probes(direction, gpu=False):
    """Return traced calls, inline boundaries and the calls allowed to be absent."""
    down = direction == "pdsch"
    functions = dict(FUNCTIONS)
    functions["channel_processors"] = "pdsch_tx pdsch_rx_offline" if down else "pusch_tx_offline pusch_rx"
    optional_names = {(m, n) for m, names in GPU_OPTIONAL.items() for n in names.split()} if gpu else set()
    calls, lines, optional = {}, {}, set()
    for module, names in functions.items():
        if down and module.endswith(("uci", "_ul_front_fast")):
            continue
        package = importlib.import_module("srsran_cupy." + module)
        for name in names.split():
            fn = package
            for part in name.split("."):
                fn = getattr(fn, part)
            label = LABELS.get(name, name)
            if module == "channel_processors":
                label = "tx" if "_tx" in name else "rx"
            elif module == "channel_estimation" and name == "equalize":
                label = "zf"
            calls[fn.__code__] = label
            if (module, name) in optional_names:
                optional.add(fn.__code__)
    for path, regions in REGIONS.items():
        if (down and "._ul_front" in path) or (not down and "pdsch" in path):
            continue
        module, name = path.rsplit(".", 1)
        fn = getattr(importlib.import_module("srsran_cupy." + module), name)
        lines[fn.__code__] = boundaries(fn, regions)
    return calls, lines, frozenset(optional)


class Trace:
    """Current-thread CPython trace. No argument, result or function replacement.

    Every call and boundary is required unless its code object is in optional.
    """
    def __init__(self, calls, lines, sync, optional=frozenset()):
        if not set(optional) <= set(calls):
            raise ValueError("Optional probes must also be traced calls")
        self.calls = calls
        self.lines = lines
        self.sync = sync
        self.optional = frozenset(optional)
        self.events = []
        self.stack = []
        self.seen = set()

    def enter(self, label):
        self.sync()
        parent = self.stack[-1] if self.stack else None
        self.stack.append(len(self.events))
        self.events.append(dict(stage=label, parent=parent, start=perf_counter_ns()))

    def leave(self):
        self.sync()
        end = perf_counter_ns()
        event = self.events[self.stack.pop()]
        event["ns"] = end - event["start"]
        event["self_ns"] = event["ns"]

    def trace(self, frame, event, arg):
        code = frame.f_code
        name = self.calls.get(code)
        regions = self.lines.get(code)
        if name is None and regions is None:
            return None
        if name:
            self.enter(name)
            self.seen.add(code)
        frame.f_trace_lines = bool(regions)
        active = False

        def local(frame, event, arg):
            nonlocal active
            if event == "line" and frame.f_lineno in regions:
                line = frame.f_lineno
                self.seen.add((code, line))
                if active:
                    self.leave()
                label = regions[line]
                active = label is not None
                if active:
                    self.enter(label)
            elif event == "return":
                if active:
                    self.leave()
                if name:
                    self.leave()
            return local
        return local

    @contextmanager
    def capture(self):
        if sys.gettrace() is not None:
            raise RuntimeError("Run outside a debugger or coverage trace")
        try:
            sys.settrace(self.trace)
            yield
        finally:
            sys.settrace(None)
        missing = [label for code, label in self.calls.items()
                   if code not in self.seen and code not in self.optional]
        missing += [f"{code.co_name}:{line}" for code, marks in self.lines.items()
                    for line in marks if (code, line) not in self.seen]
        if missing or self.stack or not self.events:
            raise ValueError(f"Incomplete stage trace: {missing}")
        origin = self.events[0]["start"]
        for item in self.events:
            item["start"] -= origin
            if item["parent"] is not None:
                self.events[item["parent"]]["self_ns"] -= item["ns"]
        if any(item["self_ns"] < 0 for item in self.events):
            raise ValueError("Inconsistent nested stage timings")


def paths(events):
    names = []
    for item in events:
        parent = item["parent"]
        prefix = "" if parent is None else names[parent] + "/"
        names.append(prefix + item["stage"])
    return names


def validate(events, direction, gpu=False):
    names = paths(events)
    roots = [name for name in names if "/" not in name]
    if roots != ["tx", "OfdmModulator.modulate_batch", "apply_channel",
                 "OfdmDemodulator.demodulate_batch", "rx"]:
        raise ValueError(f"Unexpected waveform path: {roots}")
    for branch in ("tx", "rx"):
        for stage in ("plan_resources", "generate_dmrs", "gold_bits"):
            if names.count(branch + "/" + stage) != 1:
                raise ValueError(f"Missing or repeated {branch}/{stage}")
    required = ["tx/dmrs_gold_audit/gold_bits", "tx/bf16_compatible",
                "tx/scramble_bits/Scrambler.scramble_bits", "tx/modulate/ModulationMapper.modulate",
                "rx/public_soft_demodulate/DemodulationMapper.demodulate_soft",
                "rx/descramble_llr/Descrambler.descramble_soft"]
    if not gpu:
        required += ["tx/scramble_bits/Scrambler.__init__/GoldSequenceGenerator.__init__",
                     "rx/descramble_llr/Descrambler.__init__/GoldSequenceGenerator.__init__",
                     "rx/public_soft_demodulate/demap"]
    if direction == "pusch":
        required += ["rx/bf16_compatible", "rx/estimate_ports/estimate",
                     "rx/estimate_ports/dc_mask", "rx/estimate_ports/port_audit/_audit_arrays"]
    for path in required:
        if path not in names:
            raise ValueError(f"Missing stage {path}")
    if direction == "pusch" and "rx/demux_decode" not in names:
        raise ValueError("Missing UCI demultiplexing")
    return names


def sample(link, tb, trace, api, index):
    x = api.xp.asarray(tb)

    def run():
        api.sync()
        start = perf_counter_ns()
        _, waveform = link.transmit(x)
        iq = link.channel(waveform)
        rx = link.receive(iq)
        api.sync()
        elapsed = perf_counter_ns() - start
        return elapsed, iq, rx

    if trace is None:
        elapsed, iq, rx = run()
    else:
        with trace.capture():
            elapsed, iq, rx = run()
    if not all(isinstance(a, api.xp.ndarray) for a in (iq, rx.tb_bytes)):
        raise ValueError("Missing IQ/TB or unexpected array backend")
    return elapsed, dict(iq_sha256=api.sha(api.to_host(iq)), iq_shape=list(iq.shape),
                         iq_dtype=str(iq.dtype), **api.outcome(index, tb, rx))


def collect(link, direction, args, api, stream):
    calls, lines, optional = probes(direction, api.GPU)
    expected = None
    for index in range(-args.warmup, args.count):
        seed = args.seed + index + (args.count + args.warmup if index < 0 else 0)
        tb = np.random.default_rng(seed).integers(256, size=link.cfg["tbs_bits"] // 8, dtype=np.uint8)
        row = dict(direction=direction, index=index, seed=seed, payload_sha256=api.sha(tb), ok=False)
        trace = Trace(calls, lines, api.sync, optional)
        try:
            row["resident_ns"], baseline = sample(link, tb, None, api, index)
            row["baseline"] = baseline
            row["traced_ns"], observed = sample(link, tb, trace, api, index)
            row["observed"] = observed
            if (baseline != observed or observed["state"] != "complete" or not observed["crc_ok"]
                    or observed["error_bits"] != 0 or observed["output"] != row["payload_sha256"]):
                raise ValueError("IQ, decoded TB, CRC or iteration mismatch")
            names = validate(trace.events, direction, api.GPU)
            if expected is not None and names != expected:
                raise ValueError("Stage sequence changed")
            expected = names
            row["ok"] = True
        except Exception as exc:
            row["error"] = repr(exc)
            raise
        finally:
            row["events"] = trace.events
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)


def distributions(rows):
    samples = defaultdict(list)
    for row in rows:
        if not row["ok"]:
            raise ValueError("Failed sample")
        if row["index"] < 0:
            continue
        direction = row["direction"]
        for mode in ("resident_ns", "traced_ns"):
            samples[direction, mode.removesuffix("_ns")].append((1, row[mode], None))
        grouped = defaultdict(list)
        for path, event in zip(paths(row["events"]), row["events"]):
            grouped[path].append(event)
        for path, group in grouped.items():
            samples[direction, path].append((len(group), sum(e["ns"] for e in group),
                                             sum(e["self_ns"] for e in group)))
    for (direction, stage), values in samples.items():
        ms = sorted(v[1] / 1e6 for v in values)
        n = len(ms)
        exclusive = [v[2] / 1e6 for v in values if v[2] is not None]
        yield dict(direction=direction, stage=stage, slots=n, calls=sum(v[0] for v in values),
                   median_ms=statistics.median(ms), p95_ms=ms[(95 * n - 1) // 100],
                   p99_ms=ms[(99 * n - 1) // 100], max_ms=ms[-1],
                   self_median_ms=statistics.median(exclusive) if exclusive else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", required=True, choices=["numpy", "cupy"])
    parser.add_argument("--direction", choices=["pdsch", "pusch", "both"], default="both")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=37262220)
    args = parser.parse_args()
    if min(args.count, args.warmup) < 1 or args.seed < 0:
        parser.error("Require positive count and warmup and a nonnegative seed")
    os.environ["SRSRAN_CUPY_BACKEND"] = args.backend
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    from bench.channel_processors import link as api
    if api.xp.__name__ != args.backend:
        raise RuntimeError("Backend mismatch")
    directions = ["pdsch", "pusch"] if args.direction == "both" else [args.direction]
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__).resolve(), ROOT / "bench/channel_processors/link.py",
               ROOT / "tools/records.py", ROOT / "tests/vectors/channel_processors.json",
               *[p for folder in ("src/srsran_cupy", "tests/channel_processors")
                 for p in (ROOT / folder).rglob("*") if p.suffix in (".py", ".json")]]
    plan = dict(backend=args.backend, version=api.xp.__version__, python=sys.version,
                directions=directions, count=args.count, warmup=args.warmup, seed=args.seed,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                source=fingerprint(ROOT, sources), configs={})
    if api.GPU:
        plan["device"] = api.xp.cuda.runtime.getDeviceProperties(api.xp.cuda.Device().id)["name"].decode()
        plan["cuda"] = api.xp.cuda.runtime.runtimeGetVersion()
    raw = args.output / "samples.jsonl"
    with raw.open("x", encoding="utf-8") as stream:
        for direction in directions:
            link = api.Link(direction)
            plan["configs"][direction] = link.cfg
            calls, _, optional = probes(direction, api.GPU)
            plan.setdefault("optional_calls", {})[direction] = sorted(calls[c] for c in optional)
            write_json(args.output / "plan.json", plan)
            collect(link, direction, args, api, stream)
    with raw.open(encoding="utf-8") as stream:
        rows = list(distributions(map(json.loads, stream)))
    write_csv(args.output / "stages.csv", rows)
    print(args.backend, directions, len(rows), "rows:", args.output)


if __name__ == "__main__":
    main()
