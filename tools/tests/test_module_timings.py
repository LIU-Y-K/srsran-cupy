"""Regression tests for unified timings, independent of the active GPU."""
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import input_digest, measure
from records import latency_rows


def test_input_identity():
    x = np.arange(4, dtype=np.uint8)
    y = x + 1
    assert input_digest(np, x)[1] == hashlib.sha256(x.tobytes()).hexdigest()
    inputs = [(x, y), (y, x), (x, x), (x, y.reshape(2, 2)), (x, y.view(np.int8))]
    assert len({input_digest(np, pair)[1] for pair in inputs}) == len(inputs)


def test_each_sample_is_checked():
    x = np.arange(4)
    calls = iter([x, x, x + 1])
    cases = [("fixture", [], {"op": (x, lambda: next(calls), lambda out: np.testing.assert_array_equal(out, x))})]
    with pytest.raises(AssertionError):
        measure(np, SimpleNamespace(warmup=1, repeats=2), cases)


def test_distribution():
    item = dict(case="one", operation="op", samples_ms=list(range(100, 0, -1)), ms=50.5, input_sha256="a")
    result = dict(module="example", status="PASS", backend="numpy", timings=[item])
    row, = latency_rows([result, dict(result, status="FAIL")])
    assert (row["count"], row["median_ms"], row["p95_ms"], row["p99_ms"], row["max_ms"]) == (100, 50.5, 95, 99, 100)
