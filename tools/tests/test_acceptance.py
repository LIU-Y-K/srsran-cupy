import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pytest_gate import Audit, require_complete
from registry import inventory, MODULES
from run_tests import arguments, run_one
from cpp_runner import SOURCES


@pytest.mark.parametrize("case", ("empty", "duplicate", "dropped", "skipped", "xfailed", "error"))
def test_incomplete_collection(case):
    expected = ["a", "b"]
    ids = {"empty": [], "duplicate": ["a", "a"], "dropped": ["a"]}.get(case, expected)
    problems = [[ids[-1], case, "details"]] if case in {"skipped", "xfailed", "error"} else []
    with pytest.raises(ValueError):
        require_complete(dict(selected=ids, executed_ids=ids, passed=len(ids), problems=problems, exit_code=0),
                         ids, expected)


def test_subtests_do_not_multiply_properties():
    audit = Audit()
    for n in (1, 2, 2):
        audit.pytest_runtest_logreport(SimpleNamespace(
            nodeid="method", outcome="passed", when="call", failed=False,
            capstdout="", user_properties=[("case", i) for i in range(n)]))
    assert audit.properties == [("case", 0), ("case", 1)]
    assert audit.summary()["passed"] == 1


def test_registered_suites_and_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_tests.py"])
    options = arguments()
    assert options.modules == list(MODULES)
    assert options.backend == "both"
    assert set(SOURCES) == {k for k, spec in MODULES.items() if spec.cpp}
    baseline = {"group2": 30, "group3": 4, "group4": 9, "group5": 3,
                "group6": 6, "group7": 16, "group8": 5, "group9": 4}
    assert all(MODULES[k].operations == n for k, n in baseline.items())
    expected = {f"{spec.folder}-{backend}.json" for spec in MODULES.values()
                for backend in ("numpy", "cupy")}
    expected.update(f"{f}-{b}.json" for f in ("integration", "common") for b in ("numpy", "cupy"))
    assert {p.name for p in Path(__file__).parents[1].joinpath("coverage").glob("*.json")} == expected


def test_vector_isolation_and_corruption(tmp_path):
    root = tmp_path / "tests/vectors"
    target = root / "ofdm_mod/a.dat"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"A")
    row = dict(path="tests/vectors/ofdm_mod/a.dat", bytes=1, sha256=hashlib.sha256(b"A").hexdigest())
    manifest = root / "lower_phy.json"
    manifest.write_text(json.dumps({"files": [row]}))
    spec = MODULES["group3"]
    (root / "sequences").mkdir()
    (root / "sequences/a.dat").write_bytes(b"B")
    assert len(inventory(tmp_path, spec)["files"]) == 1
    extra = target.with_name("b.dat")
    extra.write_bytes(b"A")
    with pytest.raises(ValueError):
        inventory(tmp_path, spec)
    extra.unlink()
    target.write_bytes(b"B")
    with pytest.raises(ValueError):
        inventory(tmp_path, spec)
    target.unlink()
    with pytest.raises(ValueError):
        inventory(tmp_path, spec)


def test_no_cpp_runs_both_without_upstream(tmp_path, monkeypatch):
    seen = []

    def fake(name, directory, args, digest, backend, log, **kwargs):
        seen.append(backend)
        return dict(status="PASS", module=name, run="one", backend=backend,
                    framework_sha256=digest, vectors={"sha256": "v"}, source={"sha256": "s"},
                    options=vars(args), tests=dict(total=2, unit="pytest"),
                    timings=[dict(case="A", operation="encode", input_sha256="i", shape=[1],
                                  parameters=[1], dtype="uint8", ms=1)])

    monkeypatch.delenv("SRSRAN_UPSTREAM_ROOT", raising=False)
    monkeypatch.setattr("run_tests.run_backend", fake)
    args = SimpleNamespace(backend="both", no_cpp=True, no_bench=False, repeats=1, warmup=1)
    _, pair = run_one("group3", tmp_path, args, "sha")
    assert seen == ["numpy", "cupy"] and pair["timings"][0]["speedup"] == 1
