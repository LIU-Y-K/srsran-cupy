"""Bind the runner to the reviewed manifest and vector bytes."""
from pathlib import Path

from module_manifest import coverage, decode, parse
from records import fingerprint

TOOLS = Path(__file__).resolve().parent
MODULES, PYTEST_ONLY = parse((TOOLS / "modules.json").read_bytes())


# These attribution files are shipped beside, but not listed in, the upstream data inventory.
NOTICES = {
    "channel_estimation": (443, "57834b34724e0eaad13761a71f76daef7f84baaef7c3a80300fd2d45e8818aa0"),
}


def required_ids(root, spec, backend):
    path = root / "tools/coverage" / f"{spec.folder}-{backend}.json"
    if path.is_symlink():
        raise ValueError("Linked coverage file")
    return coverage(path.read_bytes(), spec.folder)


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
