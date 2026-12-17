"""Versioned data contract. No repository imports, path lookups or code evaluation."""
from dataclasses import dataclass
import json
import re

BACKENDS = ("numpy", "cupy")
MANIFEST_LIMIT = 32768
COVERAGE_LIMIT = 2 ** 20
NAME = r"[a-z][a-z0-9_]{0,63}"
GROUP = r"group[2-9]"


@dataclass(frozen=True)
class Module:
    folder: str
    package: str
    vectors: tuple[str, ...]
    operations: int
    cpp: bool
    entries: tuple[str, ...]
    dependencies: tuple[str, ...]
    integration: tuple[str, ...]


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON key")
    return result


def _invalid(value):
    raise ValueError("Non-finite JSON value")


def decode(raw, limit):
    if len(raw) > limit:
        raise ValueError("JSON exceeds size limit")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_invalid)
    except RecursionError as exc:
        raise ValueError("Excessive JSON depth") from exc


def matches(pattern, value):
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def _names(values, pattern, *, required=False):
    if (not isinstance(values, list) or (required and not values)
            or not all(matches(pattern, v) for v in values) or len(set(values)) != len(values)):
        raise ValueError("Invalid or duplicate manifest names")
    return tuple(values)


def parse(raw):
    data = decode(raw, MANIFEST_LIMIT)
    if (not isinstance(data, dict) or set(data) != {"version", "registered", "pytest_only"}
            or type(data["version"]) is not int or data["version"] not in (1, 2)):
        raise ValueError("Unsupported module manifest")
    registered, pending = data["registered"], data["pytest_only"]
    if (not isinstance(registered, dict) or not registered or not isinstance(pending, dict)
            or registered.keys() & pending.keys()):
        raise ValueError("Empty or overlapping registrations")
    result, folders, packages, roots = {}, {"common", "integration", "vectors"}, {"common"}, set()
    for key, entry in (registered | pending).items():
        fields = set(Module.__annotations__) if key in registered else {"package", "folder"}
        if (not matches(GROUP, key) or not isinstance(entry, dict) or set(entry) != fields):
            raise ValueError("Invalid module or fields")
        folder, package = entry["folder"], entry["package"]
        if (not matches(NAME, folder) or not matches(rf"{NAME}(\.{NAME})*", package)
                or folder in folders or package in packages or package.split(".")[-1] != folder):
            raise ValueError("Invalid or repeated module path")
        folders.add(folder)
        packages.add(package)
        if key in pending:
            continue
        vectors = _names(entry["vectors"], NAME, required=True)
        ops, cpp = entry["operations"], entry["cpp"]
        if (roots.intersection(vectors) or type(ops) is not int or not 0 <= ops <= 10000
                or type(cpp) is not bool or (cpp and not ops)):
            raise ValueError("Invalid vector roots or benchmark capabilities")
        roots.update(vectors)
        result[key] = Module(folder, package, vectors, ops, cpp,
                             _names(entry["entries"], r"[a-zA-Z][a-zA-Z0-9_]{0,95}", required=True),
                             _names(entry["dependencies"], GROUP),
                             _names(entry["integration"], r"test_[a-zA-Z0-9_]{1,80}"))
    remaining = set(result)
    while remaining:
        ready = {k for k in remaining if set(result[k].dependencies) <= result.keys() - remaining}
        if not ready:
            raise ValueError("Unknown or cyclic module dependency")
        remaining -= ready
    return dict(sorted(result.items())), dict(sorted(pending.items()))


def module_id(node, folder):
    if not isinstance(node, str) or not node.startswith(f"tests/{folder}/"):
        return False
    path, sep, test = node.partition("::")
    return bool(sep and test and not {"", ".", ".."}.intersection(path.split("/")))


def coverage(raw, folder):
    ids = decode(raw, COVERAGE_LIMIT)
    if (not isinstance(ids, list) or not ids or not all(module_id(node, folder) for node in ids)
            or ids != sorted(set(ids))):
        raise ValueError(f"Invalid coverage inventory for {folder}")
    return ids
