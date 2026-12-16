"""Shared integration scenarios are full-suite cases, including unmarked guard tests."""
import hashlib
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from module_manifest import BACKENDS
from preflight import check_selection
from pytest_gate import require_complete
from registry import MODULES, folder_ids, required_ids


@pytest.mark.parametrize("backend", BACKENDS)
def test_integration_inventory_and_additions(backend):
    ids = folder_ids(ROOT, "integration", backend)
    # Shallow CPU checkouts have no parent tree. Review changes to this fingerprint
    # with the inventories. The independent host also checks earlier revisions.
    assert hashlib.sha256("\n".join(ids).encode()).hexdigest() == (
        "dac2a844708f3c0d575daf65a4d72d0fb81173909636163b6c2f197f6089cd0e"
    )
    assert any(i.endswith("::test_symbol_budget_rejects_inaccurate_estimate_and_solve") for i in ids)
    modules = [i for spec in MODULES.values() for i in required_ids(ROOT, spec, backend)]
    extra = f"tests/integration/test_future.py::test_link[{backend}]"
    selected = [*modules, *ids, extra]
    assert check_selection(ROOT, selected, backend) == dict(core=27, added=[extra], total=28)
    stats = dict(selected=selected, executed_ids=selected, passed=len(selected), exit_code=0, problems=[])
    require_complete(stats, selected, ids)
    for changes in [dict(executed_ids=selected[:-1]), dict(skipped=1), dict(failed=1)]:
        with pytest.raises(ValueError):
            require_complete(dict(stats, **changes), selected, ids)


@pytest.mark.parametrize("backend", BACKENDS)
def test_missing_scenario_fails_even_if_each_file_still_runs(backend):
    ids = folder_ids(ROOT, "integration", backend)
    modules = [i for spec in MODULES.values() for i in required_ids(ROOT, spec, backend)]
    for item in ids:
        rest = [i for i in ids if i != item]
        with pytest.raises(ValueError, match="missing core coverage"):
            check_selection(ROOT, [*modules, *rest], backend)
        with pytest.raises(ValueError, match="missing core coverage"):
            check_selection(ROOT, [*modules, *rest, item + "[replacement]"], backend)
    with pytest.raises(ValueError, match="duplicate"):
        check_selection(ROOT, [*modules, *ids, ids[-1]], backend)
