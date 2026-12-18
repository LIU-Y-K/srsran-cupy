import json
from pathlib import Path
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from ci_summary import publish
from registry import MODULES, required_ids

SHA = "a" * 40


def report():
    return {"sha": SHA, "ok": True, "error": "private",
            "rows": [dict(suite=name, backend=backend, total=1, passed=1, ok=True,
                          hostname="private", error="private")
                     for name in ["pytest", *MODULES] for backend in ("numpy", "cupy")]}


def test_public_fields(tmp_path):
    assert publish(report(), SHA, MODULES, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"summary.json", "summary.md"}
    for path in tmp_path.iterdir():
        assert "private" not in path.read_text()
    row = json.loads((tmp_path / "summary.json").read_text())["rows"][0]
    assert set(row) == {"suite", "backend", "passed", "total", "ok"}


@pytest.mark.parametrize("failure", ["process", "backend", "empty", "incomplete"])
def test_nonpassing_results_stay_red(tmp_path, failure):
    data = report()
    row = data["rows"][-1]
    if failure == "process":
        data["ok"] = False
    elif failure == "backend":
        row["ok"] = False
    elif failure == "empty":
        row.update(total=0, passed=0)
    else:
        row.update(passed=0)
    assert not publish(data, SHA, MODULES, tmp_path)
    assert not json.loads((tmp_path / "summary.json").read_text())["ok"]


@pytest.mark.parametrize("problem", ["missing", "duplicate", "label", "sha", "type"])
def test_malformed_results_never_published(tmp_path, problem):
    data = report()
    rows = data["rows"]
    if problem == "missing":
        rows.pop()
    elif problem == "duplicate":
        rows.append(rows[0])
    elif problem == "label":
        rows[0]["suite"] = "private"
    elif problem == "sha":
        data["sha"] = "b" * 40
    else:
        rows[0]["total"] = True
    with pytest.raises(ValueError):
        publish(data, SHA, MODULES, tmp_path)
    assert not list(tmp_path.iterdir())


def test_orin_workflow_contract():
    path = ROOT / ".github/workflows/ci-gpu-selfhosted.yml"
    workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    assert workflow["on"] == {"push": {"branches": ["main"]}, "workflow_dispatch": ""}
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["verify"]
    assert set(job["runs-on"]) == {"self-hosted", "linux", "ARM64", "srsran-cupy-orin"}
    assert "github.ref == 'refs/heads/main'" in job["if"]
    assert "vars.SRSRAN_GPU_ENABLED == 'true'" in job["if"]
    assert job["timeout-minutes"] == "90"
    assert "SRSRAN_CI_ENTRY" in job["steps"][0]["run"]
    assert job["steps"][-1]["with"]["path"].endswith("/summary.json")
    assert job["steps"][-1]["with"]["retention-days"] == "14"
    assert "run_threeway" not in path.read_text()


def test_missing_gpu_preserves_cpu_verdict(monkeypatch, tmp_path):
    import orin_ci

    out = tmp_path / "artifacts"
    monkeypatch.setattr(orin_ci, "ROOT", tmp_path)
    monkeypatch.setattr(orin_ci, "OUTPUT", out)
    monkeypatch.setattr(orin_ci.subprocess, "check_output", lambda *a, **k: SHA)
    ids = {name: required_ids(ROOT, spec, "numpy") for name, spec in MODULES.items()}
    full = [node for nodes in ids.values() for node in nodes]
    monkeypatch.setattr(orin_ci, "required_ids", lambda root, spec, b: required_ids(ROOT, spec, b))

    def stats(nodes):
        return dict(total=len(nodes), passed=len(nodes), selected=nodes, executed_ids=nodes)

    def simulate(log, *args, backend="numpy"):
        if log == "preflight.log":
            for b in ("numpy", "cupy"):
                (out / f"pytest-{b}-collection.json").write_text(json.dumps(full))
            return True
        if log == "modules.log":
            run = out / "run"
            run.mkdir()
            (run / "framework.json").write_text("{}")
            for name in MODULES:
                (run / name).mkdir()
                (run / name / "results.json").write_text('{"overall":"FAIL"}')
                cpu = dict(status="PASS", exit_code=0, backend="numpy", module=name,
                           git_commit=SHA, tests=stats(ids[name]))
                (run / name / "numpy.json").write_text(json.dumps(cpu))
            return False
        if backend == "numpy":
            (out / "pytest-numpy.json").write_text(json.dumps(stats(full)))
            return True
        return False

    monkeypatch.setattr(orin_ci, "run", simulate)
    assert not orin_ci.verify(SHA)
    data = json.loads((out / "public/summary.json").read_text())
    assert not data["ok"]
    assert all(row["ok"] == (row["backend"] == "numpy") for row in data["rows"])
