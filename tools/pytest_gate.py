"""Collect in a fresh interpreter. Execute under the worker's CuPy memory hook."""
from collections import Counter
import importlib
import json
from pathlib import Path
import subprocess
import sys

from records import write_json


def check_backend(actual, requested, result):
    result["backend"] = actual.__name__
    if result["backend"] != requested:
        raise RuntimeError(f"Expected {requested}, got {result['backend']}")


class Audit:
    def __init__(self, parameter=None, core=None):
        self.core = core
        self.parameter = parameter
        self.parameters = {}
        self.selected = []
        self.deselected = 0
        self.outcomes = {}
        self.problems = []
        self._properties = {}
        self.stdout = []

    @property
    def properties(self):
        return [entry for rows in self._properties.values() for entry in rows]

    def pytest_deselected(self, items):
        self.deselected += len(items)

    def pytest_collection_finish(self, session):
        self.selected = [i.nodeid for i in session.items]
        # Generated node IDs can hide changes to the underlying vector parameters.
        if self.parameter:
            for item in session.items:
                if self.core is not None and item.nodeid not in self.core:
                    continue
                spec = getattr(item, "callspec", None)
                if spec and self.parameter in spec.params:
                    self.parameters[item.nodeid] = spec.params[self.parameter]

    def pytest_collectreport(self, report):
        if not report.passed:
            self.problems.append([report.nodeid, "collection", str(report.longrepr)])

    def pytest_runtest_logstart(self, nodeid):
        # Several subTest reports share one parent start. A second start after
        # the parent's outcome means pytest ran that item more than once.
        if nodeid in self.outcomes:
            self.problems.append([nodeid, "duplicate", "Test started more than once"])

    def pytest_runtest_logreport(self, report):
        outcome = report.outcome
        if hasattr(report, "wasxfail"):
            outcome = "xfailed" if report.skipped else "xpassed"
        elif report.failed and report.when != "call":
            outcome = "errors"
        if outcome != "passed":
            self.problems.append([report.nodeid, outcome, str(report.longrepr)])
        elif report.when != "call":
            return
        self.outcomes[report.nodeid] = outcome
        if report.when == "call" and (self.core is None or report.nodeid in self.core):
            # pytest 9 subTest reports share the parent node's cumulative properties.
            self._properties[report.nodeid] = list(report.user_properties)
            self.stdout.append(report.capstdout)

    def summary(self):
        counts = Counter(self.outcomes.values())
        return dict(unit="pytest", total=len(self.selected), collected=len(self.selected)+self.deselected,
                    deselected=self.deselected, selected=self.selected, executed_ids=list(self.outcomes),
                    problems=self.problems,
                    **{k: counts[k] for k in ("passed", "failed", "errors", "skipped", "xfailed", "xpassed")})


def require_complete(stats, collected, required):
    ids = stats["selected"]
    if not ids or len(ids) != len(set(ids)) or ids != collected:
        raise ValueError("Empty, duplicate or inconsistent pytest selection")
    if not set(required) <= set(ids):
        raise ValueError("Missing reviewed test IDs")
    if stats.get("executed_ids") != collected:
        raise ValueError("Execution differs from independent collection")
    if (stats["problems"] or stats["passed"] != len(ids) or stats["exit_code"]
            or any(stats.get(k) for k in ("failed", "errors", "skipped", "xfailed", "xpassed"))):
        raise ValueError("Required pytest cases failed, skipped or incomplete")


def session(spec, directory, key, stats, marker, parameter=None):
    import pytest
    flags = ["-q", "-ra", "-p", "no:cacheprovider", "-m", marker, "tests/" + spec.folder]
    out = directory / (key + "-collection.json")
    stats.update(Audit().summary(), command=flags)
    proc = subprocess.run([sys.executable, "-B", __file__, str(out), *flags])
    stats["collection_exit"] = proc.returncode
    if proc.returncode:
        raise ValueError("pytest collection failed")
    collected = json.loads(out.read_bytes())
    from registry import review_selection
    core, added = review_selection(Path.cwd(), spec, key, collected)
    stats.update(core=len(core), added=added)
    audit = Audit(parameter, core)
    code = pytest.main(flags, plugins=[audit])
    stats.update(audit.summary(), exit_code=int(code))
    require_complete(stats, collected, core)
    # Keep the full selection in stats. Only original cases may satisfy adapter
    # claims about fixed vector definitions, loop inputs and captured output.
    audit.selected = [node for node in audit.selected if node in core]
    return audit


def verify_tests(spec, result, directory):
    import pytest
    from srsran_cupy.common import backend
    module = importlib.import_module("srsran_cupy." + spec.package)
    root = Path.cwd() / "src/srsran_cupy"
    result["imports"] = {}
    for loaded in (module, backend):
        path = Path(loaded.__file__).resolve()
        result["imports"][loaded.__name__] = str(path)
        if not path.is_relative_to(root):
            raise ImportError(f"Unexpected module path {path}")
    requested = result["requested"]
    check_backend(backend.xp, requested, result)
    result["environment"]["pytest"] = pytest.__version__
    marker = "not gpu" if requested == "numpy" else "not cpu"
    stats = result["tests"] = {}
    adapter = importlib.import_module("adapters." + spec.folder)
    audit = session(spec, directory, requested, stats, marker, getattr(adapter, "PARAMETER", None))
    check_backend(backend.xp, requested, result)
    adapter.check(audit, result)


if __name__ == "__main__":
    import pytest
    audit = Audit()
    code = pytest.main(["--collect-only", *sys.argv[2:]], plugins=[audit])
    write_json(Path(sys.argv[1]), audit.selected)
    sys.exit(int(code) or int(bool(audit.problems)))
