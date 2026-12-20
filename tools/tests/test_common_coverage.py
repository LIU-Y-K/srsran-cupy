"""Public backend and pytest contracts belong to the full suite only."""
import json
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from module_manifest import BACKENDS
from preflight import check_files, check_selection
from pytest_gate import require_complete
from records import common_test_source
from registry import MODULES, folder_ids, required_ids, review_folder


SISO = "tests/integration/test_siso_public.py::test_link"


def other_ids(backend):
    ids = [i for spec in MODULES.values() for i in required_ids(ROOT, spec, backend)]
    return ids + [SISO] + folder_ids(ROOT, "integration", backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_common_selection_and_execution(backend):
    core = folder_ids(ROOT, "common", backend)
    assert len(core) == 6
    added = ["tests/common/test_next.py::test_shared", f"tests/common/test_next.py::test_{backend}"]
    selected = other_ids(backend) + core + added
    report = check_selection(ROOT, selected, backend)
    assert report["common"] == dict(core=6, added=sorted(added), total=8)
    assert report["integration"]["added"] == [SISO]
    stats = dict(selected=selected, executed_ids=selected, passed=len(selected), exit_code=0, problems=[])
    require_complete(stats, selected, core)
    for change in (dict(executed_ids=selected[:-1]), dict(executed_ids=selected[:-2] + added[::-1]),
                   dict(skipped=1), dict(failed=1)):
        with pytest.raises(ValueError):
            require_complete(dict(stats, **change), selected, core)


@pytest.mark.parametrize("backend", BACKENDS)
def test_common_core_loss_and_substitution(backend):
    ids = folder_ids(ROOT, "common", backend)
    other = other_ids(backend)
    with pytest.raises(ValueError, match="missing core coverage"):
        check_selection(ROOT, other, backend)
    for node in ids:
        rest = [i for i in ids if i != node]
        for replacement in ([], [node + "_changed"], ["tests/common/test_new.py::test_extra"]):
            with pytest.raises(ValueError, match="missing core coverage"):
                check_selection(ROOT, other + rest + replacement, backend)
        with pytest.raises(ValueError, match="duplicate"):
            check_selection(ROOT, other + ids + [node], backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_common_inventory_and_test_cannot_shrink_together(tmp_path, backend):
    ids = folder_ids(ROOT, "common", backend)
    shutil.copytree(ROOT / "tools/coverage", tmp_path / "tools/coverage")
    shutil.copytree(ROOT / "tools/adapters", tmp_path / "tools/adapters")
    path = tmp_path / f"tools/coverage/common-{backend}.json"
    for changed in (ids[:-1], sorted(ids[:-1] + [ids[-1] + "_changed"])):
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="changed reviewed inventory"):
            review_folder(tmp_path, "common", backend, changed)
    path.unlink()
    with pytest.raises(ValueError, match="missing files"):
        check_files(tmp_path)


@pytest.mark.parametrize("backend", BACKENDS)
def test_common_source_covers_content_and_inventory(tmp_path, backend):
    files = ["tests/conftest.py", "tests/common/test_public.py", f"tools/coverage/common-{backend}.json"]
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original")
    before = common_test_source(tmp_path, backend)
    assert set(before["files"]) == set(files)
    for name in files:
        path = tmp_path / name
        path.write_text("changed")
        assert common_test_source(tmp_path, backend)["sha256"] != before["sha256"]
        path.write_text("original")
    (tmp_path / files[1]).unlink()
    with pytest.raises(ValueError, match="common test source"):
        common_test_source(tmp_path, backend)
