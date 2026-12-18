"""Run in a fresh offline checkout. Keep everything under artifacts/ private."""
import json
import os
from pathlib import Path
import subprocess
import sys

from ci_summary import publish
from pytest_gate import Audit, require_complete
from records import common_test_source, write_json
from registry import MODULES, PYTEST_ONLY, required_ids
from preflight import check, check_selection

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts"


def full_suite(backend, *, snapshot=False):
    import pytest

    # The external sandbox interpreter has no project installation or PYTHONPATH.
    sys.path.insert(0, str(ROOT / "src"))
    from srsran_cupy.common import backend as actual
    if backend not in ("numpy", "cupy") or actual.xp.__name__ != backend:
        raise ValueError("Unexpected backend")
    OUTPUT.mkdir(exist_ok=True)
    if not snapshot:
        check(backend, OUTPUT)
    collected = json.loads((OUTPUT / f"pytest-{backend}-collection.json").read_bytes())
    source = common_test_source(ROOT, backend)
    audit = Audit()
    marker = "not gpu" if backend == "numpy" else "not cpu"
    code = pytest.main(["-q", "-ra", "-m", marker, "-p", "no:cacheprovider"], plugins=[audit])
    stats = dict(audit.summary(), exit_code=int(code), common_source=source)
    try:
        stats.update(check_selection(ROOT, stats["selected"], backend))
    finally:
        write_json(OUTPUT / f"pytest-{backend}.json", stats)
    require_complete(stats, collected, collected)
    return 0


def run(log, *args, backend="numpy"):
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", SRSRAN_CUPY_BACKEND=backend)
    for name in ("PYTHONOPTIMIZE", "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "OFDM_SKIP_GRAPH"):
        env.pop(name, None)
    with (OUTPUT / log).open("xb") as stream:
        proc = subprocess.run([sys.executable, "-B", *args], env=env, cwd=ROOT,
                              stdout=stream, stderr=subprocess.STDOUT)
    return proc.returncode == 0


def read_result(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def row(name, backend, stats, ok):
    return dict(suite=name, backend=backend, passed=stats.get("passed", 0),
                total=stats.get("total", 0), ok=bool(ok and not stats.get("problems") and not any(
                    stats.get(k) for k in ("skipped", "failed", "errors", "xfailed", "xpassed"))))


def matches_snapshot(stats, expected):
    return (stats.get("selected") == expected == stats.get("executed_ids")
            and stats.get("total") == len(expected))


def verify(sha):
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if actual != sha or (ROOT / ".venv").exists():
        raise ValueError("Use a clean checkout and an external interpreter")
    OUTPUT.mkdir(exist_ok=True)
    if any(OUTPUT.iterdir()):
        raise ValueError("Expected an empty artifacts directory")
    if not run("preflight.log", "tools/preflight.py", "--snapshot"):
        write_json(OUTPUT / "preflight-failed.json", {"sha": sha})
        return False
    # Freeze the independent full collection before either backend executes.
    expected = {b: json.loads((OUTPUT / f"pytest-{b}-collection.json").read_bytes())
                for b in ("numpy", "cupy")}
    core = {name: {b: len(required_ids(ROOT, spec, b)) for b in expected}
            for name, spec in MODULES.items()}
    rows = []
    for backend, ids in expected.items():
        ok = run(f"pytest-{backend}.log", __file__, "--from-snapshot", backend, backend=backend)
        stats = read_result(OUTPUT / f"pytest-{backend}.json")
        rows.append(row("pytest", backend, stats, ok and matches_snapshot(stats, ids)))
    ok = run("modules.log", "tools/run_tests.py", "--backend", "both", "--no-bench")
    runs = list(OUTPUT.glob("*/framework.json"))
    root = runs[0].parent if len(runs) == 1 else OUTPUT / "missing"
    for name in MODULES:
        pair = read_result(root / name / "results.json")
        # A missing peer fails the run without changing the other backend’s verdict.
        ok = ok and pair.get("overall") == "PASS"
        for backend in ("numpy", "cupy"):
            result = read_result(root / name / f"{backend}.json")
            valid = (result.get("status") == "PASS" and result.get("exit_code") == 0
                     and result.get("backend") == backend and result.get("module") == name
                     and result.get("git_commit") == sha)
            ids = [i for i in expected[backend] if i.startswith(f"tests/{MODULES[name].folder}/")]
            stats = result.get("tests", {})
            rows.append(row(name, backend, stats, valid and matches_snapshot(stats, ids)))
    report = dict(sha=sha, rows=rows, ok=ok)
    return publish(report, sha, MODULES, OUTPUT / "public", pending=PYTEST_ONLY, core=core)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("--pytest", "--from-snapshot"):
        sys.exit(full_suite(sys.argv[2], snapshot=sys.argv[1] == "--from-snapshot"))
    if len(sys.argv) != 2:
        sys.exit("Usage: python -B tools/orin_ci.py <full commit SHA>")
    sys.exit(0 if verify(sys.argv[1]) else 1)
