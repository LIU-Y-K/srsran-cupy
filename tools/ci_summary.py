"""Strict public projection of a private correctness report (standard library only)."""
import json
from pathlib import Path
import re


def _clean_counts(record):
    return all(type(record.get(k, 0)) is int and record.get(k, 0) == 0
               for k in ("failed", "skipped", "errors", "xfailed", "xpassed"))


def publish(report, sha, modules, directory, *, pending=(), counts=None, core=None):
    """Expectations come from the caller, never from the result being projected."""
    modules, pending = list(modules), list(pending)
    if (not isinstance(report, dict) or type(report.get("ok")) is not bool
            or not isinstance(report.get("rows"), list) or not _clean_counts(report)):
        raise ValueError("Malformed summary")
    if not re.fullmatch("[0-9a-f]{40}", sha) or report.get("sha") != sha:
        raise ValueError("Commit mismatch")
    names = modules + pending
    if (not modules or not all(isinstance(m, str) and re.fullmatch(r"group[2-9]", m) for m in names)
            or len(set(names)) != len(names)):
        raise ValueError("Invalid module inventory")
    expected = {(m, b) for m in ["pytest", *modules] for b in ("numpy", "cupy")}
    lines = [f"### Orin · `{sha}`", "", "| Suite | Backend | Result | Passed / selected |",
             "|---|---|---|---:|"]
    rows, additions = [], []
    for item in report["rows"]:
        if (not isinstance(item, dict) or type(item.get("ok")) is not bool
                or not isinstance(item.get("suite"), str) or not isinstance(item.get("backend"), str)
                or not _clean_counts(item)):
            raise ValueError("Invalid suite result")
        name, backend = item["suite"], item["backend"]
        if (name, backend) not in expected:
            raise ValueError("Unexpected or duplicate suite")
        expected.remove((name, backend))
        passed, total = item.get("passed"), item.get("total")
        if type(passed) is not int or type(total) is not int or not 0 <= passed <= total < 10**7:
            raise ValueError("Invalid counts")
        if counts is not None and name != "pytest" and total != counts[name][backend]:
            raise ValueError("Unexpected suite size")
        ok = item["ok"] is True and passed == total and total > 0
        row = dict(suite=name, backend=backend, passed=passed, total=total, ok=ok)
        if core is not None and name != "pytest" and total:
            minimum = core[name][backend]
            if type(minimum) is not int or not 0 < minimum <= total:
                raise ValueError("Invalid core count")
            row.update(core=minimum, added=total - minimum)
            if total > minimum:
                additions.append(f"- {name} / {backend} · {minimum} core + {total - minimum} additional")
        rows.append(row)
        lines.append(f"| {name} | {backend} | {'PASS' if ok else 'FAIL'} | {passed}/{total} |")
    if expected:
        raise ValueError("Missing suite")
    success = report["ok"] is True and all(row["ok"] for row in rows)
    lines.extend(["", "**PASS**" if success else "**FAIL**",
                  "", "Module tests overlap with the full pytest suite."])
    if additions:
        lines.extend(["", "Additional tests included in selected totals", *additions])
    if pending:
        lines.extend(["", "Pytest only, registration pending · " + ", ".join(pending)])
    if "group9" in modules:
        lines.extend(["", "group9 stage export and reload · not run (separate acceptance check)"])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    clean = dict(sha=sha, ok=success, rows=rows)
    if pending:
        clean["pytest_only"] = pending
    if "group9" in modules:
        clean["stage_replay"] = "not_run"
    (directory / "summary.json").write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return success
