"""Shared integration scenarios are full-suite cases, including unmarked guard tests."""
import hashlib
import json
from dataclasses import replace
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
        "e593be4426522c9a7c102985026a6b4ae5299db93e10b6dc4f8faf6948bd1aa6"
    )
    assert sum(i.startswith("tests/integration/test_equalizer_boundaries.py::") for i in ids) == 8
    assert "test_equalizer_boundaries" in MODULES["group5"].integration
    assert any(i.endswith("::test_symbol_budget_rejects_inaccurate_estimate_and_solve") for i in ids)
    modules = [i for spec in MODULES.values() for i in required_ids(ROOT, spec, backend)]
    modules.extend(folder_ids(ROOT, "common", backend))
    extra = f"tests/integration/test_future.py::test_link[{backend}]"
    bridge = "tests/integration/test_siso_public.py::test_siso_no_private_coding[pdsch]"
    for number in range(2, 10):
        assert MODULES[f"group{number}"].integration.count("test_siso_public") == 1
    assert bridge in ids
    assert sum(i.startswith("tests/integration/test_siso_public.py::") for i in ids) == 37
    assert sum(i.startswith("tests/integration/test_pdsch_mimo.py::") for i in ids) == 12
    waveform = "tests/integration/test_waveform_link.py::test_waveform_siso"
    assert {i for i in ids if i.startswith(waveform)} == {f"{waveform}[True]", f"{waveform}[False]"}
    selected = [*modules, *ids, extra]
    with pytest.raises(ValueError, match="duplicate"):
        check_selection(ROOT, [*selected, bridge], backend)
    assert check_selection(ROOT, selected, backend)["integration"] == dict(
        core=86, added=[extra], total=87
    )
    stats = dict(selected=selected, executed_ids=selected, passed=len(selected), exit_code=0, problems=[])
    require_complete(stats, selected, ids)
    replaced = [bridge.replace("pdsch", "pusch") if i == bridge else i for i in selected]
    for changes in [dict(executed_ids=selected[:-1]), dict(executed_ids=replaced),
                    dict(skipped=1), dict(failed=1)]:
        with pytest.raises(ValueError):
            require_complete(dict(stats, **changes), selected, ids)


@pytest.mark.parametrize("backend", BACKENDS)
def test_missing_scenario_fails_even_if_each_file_still_runs(backend):
    ids = folder_ids(ROOT, "integration", backend)
    modules = [i for spec in MODULES.values() for i in required_ids(ROOT, spec, backend)]
    modules.extend(folder_ids(ROOT, "common", backend))
    for item in ids:
        rest = [i for i in ids if i != item]
        with pytest.raises(ValueError, match="missing core coverage"):
            check_selection(ROOT, [*modules, *rest], backend)
        with pytest.raises(ValueError, match="missing core coverage"):
            check_selection(ROOT, [*modules, *rest, item + "[replacement]"], backend)
    with pytest.raises(ValueError, match="duplicate"):
        check_selection(ROOT, [*modules, *ids, ids[-1]], backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_shared_inventory_cannot_shrink(backend, tmp_path):
    ids = folder_ids(ROOT, "integration", backend)
    modules = [i for spec in MODULES.values() for i in required_ids(ROOT, spec, backend)]
    modules.extend(folder_ids(ROOT, "common", backend))
    path = tmp_path / "tools/coverage" / f"integration-{backend}.json"
    path.parent.mkdir(parents=True)
    for name, keep in (("siso_public", 1), ("siso_public", 0), ("pdsch_mimo", 0),
                       ("waveform_link", 1), ("waveform_link", 0)):
        cases = [i for i in ids if i.startswith(f"tests/integration/test_{name}.py::")]
        reduced = sorted(set(ids) - set(cases[keep:]))
        with pytest.raises(ValueError, match="missing core coverage"):
            check_selection(ROOT, [*modules, *reduced], backend)
        # 即使清单随测试一起缩减，浅克隆的预检也应失败。
        path.write_text(json.dumps(reduced))
        with pytest.raises(ValueError, match="changed reviewed inventory"):
            folder_ids(tmp_path, "integration", backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_declared_bridge_required_before_core_promotion(backend, monkeypatch):
    spec = MODULES["group9"]
    monkeypatch.setitem(MODULES, "group9", replace(spec, integration=(*spec.integration, "test_future")))
    ids = [i for s in MODULES.values() for i in required_ids(ROOT, s, backend)]
    for folder in ("common", "integration"):
        ids.extend(folder_ids(ROOT, folder, backend))
    with pytest.raises(ValueError, match="missing integration test_future"):
        check_selection(ROOT, ids, backend)
    check_selection(ROOT, [*ids, "tests/integration/test_future.py::test_link"], backend)
