"""A new test can increase the workload, but cannot replace reviewed evidence."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from ci_summary import publish
from orin_ci import matches_snapshot
from pytest_gate import Audit, require_complete
from registry import MODULES, required_ids, review_selection


@pytest.mark.parametrize("backend", ["numpy", "cupy"])
def test_registered_module_accepts_local_additions_only(backend):
    for spec in MODULES.values():
        original = required_ids(ROOT, spec, backend)
        extra = f"tests/{spec.folder}/test_new.py::test_{backend}"
        ids = [extra, *original]
        core, added = review_selection(ROOT, spec, backend, ids)
        assert core == set(original) and added == [extra]
        for bad in (ids[:-1], [*ids, extra], [*ids, "tests/other/test_new.py::test_new"],
                    [*ids, f"tests/{spec.folder}/../other/test_new.py::test_new"]):
            with pytest.raises(ValueError):
                review_selection(ROOT, spec, backend, bad)


@pytest.mark.parametrize("backend", ["numpy", "cupy"])
def test_integer_ids_cannot_replace_reviewed_enum_names(backend):
    for name, label, number in (("group2", "ModulationScheme.PI_2_BPSK", "0"),
                                ("group6", "BaseGraph.BG1", "1")):
        spec = MODULES[name]
        ids = required_ids(ROOT, spec, backend)
        original = next(i for i in ids if label in i)
        ids[ids.index(original)] = original.replace(label, number)
        with pytest.raises(ValueError, match="missing core coverage"):
            review_selection(ROOT, spec, backend, ids)


@pytest.mark.parametrize("problem", ["rename", "duplicate", "reorder", "omitted", "substitute",
                                     "failed", "skipped", "errors", "xfailed", "xpassed", "exit_code"])
def test_new_cases_must_run_exactly_as_collected(problem):
    expected = ["core", "extra"]
    stats = dict(selected=expected, executed_ids=expected, total=2, problems=[], passed=2, exit_code=0)
    require_complete(stats, expected, ["core"])
    assert matches_snapshot(stats, expected)
    if problem == "rename":
        stats["selected"] = stats["executed_ids"] = ["replacement", "extra"]
    elif problem == "duplicate":
        stats["selected"] = stats["executed_ids"] = ["core", "extra", "extra"]
    elif problem == "reorder":
        stats["selected"] = stats["executed_ids"] = expected[::-1]
    elif problem == "omitted":
        stats["executed_ids"] = ["core"]
    elif problem == "substitute":
        stats["executed_ids"] = ["core", "different"]
    else:
        stats[problem] = 1
    if stats["executed_ids"] != expected:
        assert not matches_snapshot(stats, expected)
    with pytest.raises(ValueError):
        require_complete(stats, expected, ["core"])


def test_only_core_tests_supply_adapter_evidence():
    audit = Audit("case", {"core"})
    items = [SimpleNamespace(nodeid=n, callspec=SimpleNamespace(params={"case": n}))
             for n in ("core", "extra")]
    audit.pytest_collection_finish(SimpleNamespace(items=items))
    for item in items:
        audit.pytest_runtest_logstart(item.nodeid)
        audit.pytest_runtest_logreport(SimpleNamespace(
            nodeid=item.nodeid, when="call", outcome="passed", failed=False,
            capstdout=item.nodeid, user_properties=[("input", item.nodeid)]))
    assert audit.parameters == {"core": "core"}
    assert audit.stdout == ["core"] and audit.properties == [("input", "core")]
    assert audit.summary()["executed_ids"] == ["core", "extra"]
    assert audit.summary()["passed"] == 2
    assert not audit.problems
    audit.pytest_runtest_logstart("extra")
    assert audit.problems[0][1] == "duplicate"


def test_public_counts_are_numeric_and_bound_to_precollection(tmp_path):
    sha = "f" * 40
    core = {"group2": {"numpy": 1674, "cupy": 1680}}
    counts = {"group2": {"numpy": 1682, "cupy": 1691}}
    rows = [dict(suite=name, backend=b, total=n, passed=n, ok=True, added=["private"])
            for name in ("pytest", "group2") for b, n in counts["group2"].items()]
    report = dict(sha=sha, rows=rows, ok=True)
    assert publish(report, sha, core, tmp_path, counts=counts, core=core)
    data = json.loads((tmp_path / "summary.json").read_bytes())
    assert [r["added"] for r in data["rows"][2:]] == [8, 11]
    assert "private" not in str(data)
    assert "1680 core + 11 additional" in (tmp_path / "summary.md").read_text()
    for n in (1680, 1692):
        rows[-1].update(passed=n, total=n)
        with pytest.raises(ValueError, match="suite size"):
            publish(report, sha, core, tmp_path, counts=counts, core=core)


def test_sequence_vector_records_cannot_replace_execution_ids():
    audit = Audit()
    audit.selected = ["tests/sequences/test_demo.py::test_original"]
    audit.outcomes[audit.selected[0]] = "passed"
    stats = audit.summary()
    # The sequences adapter already records vector inputs under "executed".
    stats.update(executed={"gold": [(0, 0, 255)]})
    assert matches_snapshot(stats, audit.selected)
    stats["executed_ids"] = []
    assert not matches_snapshot(stats, audit.selected)
