"""Bind the runner to the reviewed manifest and vector bytes."""
import hashlib
from pathlib import Path

from module_manifest import MANIFEST_LIMIT, coverage, decode, module_id, parse
from records import fingerprint

TOOLS = Path(__file__).resolve().parent
MANIFEST = (TOOLS / "modules.json").read_bytes()
MODULES, PYTEST_ONLY = parse(MANIFEST)
VERSION = decode(MANIFEST, MANIFEST_LIMIT)["version"]


# These attribution files are shipped beside, but not listed in, the upstream data inventory.
NOTICES = {
    "channel_estimation": (443, "57834b34724e0eaad13761a71f76daef7f84baaef7c3a80300fd2d45e8818aa0"),
}


# Shallow checkouts have no previous tree. Review these pins with each promotion.
# The independent host also enforces the first-parent history of each inventory.
COMMON_CORE_SHA256 = {
    "numpy": "cccc60f74b9ef0dc59831a2d433ba52e99c8ff819536355f5b8dd87a71bc5a2a",
    "cupy": "cccc60f74b9ef0dc59831a2d433ba52e99c8ff819536355f5b8dd87a71bc5a2a",
}
INTEGRATION_CORE_SHA256 = {
    "numpy": "e593be4426522c9a7c102985026a6b4ae5299db93e10b6dc4f8faf6948bd1aa6",
    "cupy": "e593be4426522c9a7c102985026a6b4ae5299db93e10b6dc4f8faf6948bd1aa6",
}


def required_ids(root, spec, backend):
    return folder_ids(root, spec.folder, backend)


def folder_ids(root, folder, backend):
    path = root / "tools/coverage" / f"{folder}-{backend}.json"
    if path.is_symlink():
        raise ValueError("Linked coverage file")
    ids = coverage(path.read_bytes(), folder)
    pins = {"common": COMMON_CORE_SHA256, "integration": INTEGRATION_CORE_SHA256}.get(folder)
    if pins is not None and hashlib.sha256("\n".join(ids).encode()).hexdigest() != pins[backend]:
        raise ValueError(f"{folder}/{backend}: changed reviewed inventory")
    return ids


def review_selection(root, spec, backend, ids):
    """Validate the independent collection before running any module tests."""
    return review_folder(root, spec.folder, backend, ids)


def review_folder(root, folder, backend, ids):
    core = set(folder_ids(root, folder, backend))
    actual = set(ids)
    missing = core - actual
    if missing:
        raise ValueError(f"{folder}/{backend}: missing core coverage: {sorted(missing)[:3]}")
    if len(actual) != len(ids) or not all(module_id(node, folder) for node in ids):
        raise ValueError(f"{folder}/{backend}: duplicate or foreign test ID")
    added = sorted(actual - core)
    if VERSION == 1 and added:
        raise ValueError("Version 1 requires exact coverage")
    return core, added


def inventory(root, spec):
    base = root / "tests/vectors"
    manifest = base / (spec.folder + ".json")
    rows = decode(manifest.read_bytes(), 8 * 2**20)["files"]
    if not rows or manifest.is_symlink():
        raise ValueError("Empty or linked vector inventory")
    for folder in spec.vectors:
        if folder in NOTICES:
            size, digest = NOTICES[folder]
            rows.append(dict(path=f"tests/vectors/{folder}/NOTICE.md", bytes=size, sha256=digest))
    expected = {r["path"]: r["sha256"] for r in rows}
    paths = [p for folder in spec.vectors for p in (base / folder).rglob("*") if p.is_file()]
    if any(p.is_symlink() or p.resolve() != p for p in paths):
        raise ValueError("Linked vector")
    actual = fingerprint(root, paths)
    if len(rows) != len(expected) or actual["files"] != expected:
        changed = set(expected.items()) ^ set(actual["files"].items())
        raise ValueError(f"Vector inventory mismatch (duplicate, missing, extra or corrupt): {sorted(changed)[:3]}")
    for row in rows:
        if type(row["bytes"]) is not int or (root / row["path"]).stat().st_size != row["bytes"]:
            raise ValueError(f"Incorrect vector size: {row['path']}")
    actual["manifest"] = fingerprint(root, [manifest])["sha256"]
    return actual
