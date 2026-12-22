"""Time individual Group 4 calls on the two RFC 0007 SISO allocations."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "tests/channel_processors")]
from fixtures9 import fixture
from srsran_cupy import sequences as seq
from srsran_cupy.channel_processors._pilots import generate_dmrs
from srsran_cupy.common.backend import GPU, xp


def measure(call, warmup, repeats, prepare=None):
    sync = xp.cuda.get_current_stream().synchronize
    samples = []
    for i in range(-warmup, repeats):
        if prepare is not None:
            prepare()
        sync()
        start = perf_counter_ns()
        result = call()
        sync()
        elapsed = perf_counter_ns() - start
        if i >= 0:
            samples.append(elapsed / 1e6)
        del result
    return dict(p50_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)))


def run(warmup, repeats):
    if not GPU:
        raise RuntimeError("Set SRSRAN_CUPY_BACKEND=cupy on a CUDA machine")
    results = {}
    for channel, index in (("pdsch", 1), ("pusch", 0)):
        cfg = fixture(channel, index)[0]
        refs = generate_dmrs(cfg)
        grid = xp.zeros((cfg["nof_layers"], 14, 12 * cfg["grid_n_rb"]), xp.complex64)
        seq.map_reference(refs, grid)
        xp.testing.assert_array_equal(seq.extract_reference(refs, grid), refs.value)
        results[channel] = dict(
            case=index, pilots=len(refs),
            generate_dmrs=measure(lambda: generate_dmrs(cfg), warmup, repeats),
            map_reference=measure(lambda: seq.map_reference(refs, grid), warmup, repeats,
                                  prepare=lambda: grid.fill(0)),
        )

    # Same B=1 host parameters and output shape as bench/sequences/cases.py.
    params = np.array([[0], [0], [0], [8]], dtype=np.int64)
    def low():
        return seq.low_papr_generate(*params, 144)

    np.testing.assert_allclose(xp.asnumpy(low()), seq.low_papr_generate_cpu(*params, 144),
                               rtol=0, atol=1e-5)
    results["low_papr_b1_n144"] = measure(low, warmup, repeats)
    return dict(device=xp.cuda.runtime.getDeviceProperties(xp.cuda.Device().id)["name"].decode(),
                python=sys.version.split()[0], numpy=np.__version__, cupy=xp.__version__,
                cuda=xp.cuda.runtime.runtimeGetVersion(), warmup=warmup, repeats=repeats,
                timing="Synchronized wall time per call, output on GPU, grid reset excluded.",
                results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=300)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must be positive")
    report = json.dumps(run(args.warmup, args.repeats), indent=2)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
