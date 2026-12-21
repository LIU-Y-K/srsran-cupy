"""Traceability and reports for the integration runner."""
import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

COLUMNS = [("cpp_ms", "C++"), ("cpu_ms", "NumPy"), ("gpu_ms", "CuPy"),
           ("cpp_over_numpy", "C++/NumPy"), ("cpp_over_cupy", "C++/CuPy"),
           ("speedup", "NumPy/CuPy")]

def log_filename(module):
    return f"{module}-verification.log"


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def fingerprint(root, paths):
    files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(paths) if p.is_file()}
    if not files:
        raise ValueError(f"No files to fingerprint in {root}")
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"sha256": digest, "files": files}


def common_test_source(root, backend):
    """Track the full-suite tests separately from module runtime dependencies."""
    folder = root / "tests/common"
    paths = [root / "tests/conftest.py", root / f"tools/coverage/common-{backend}.json",
             *folder.rglob("*.py")]
    if len(paths) == 2 or any(not p.is_file() or p.resolve() != p for p in paths):
        raise ValueError("Missing or linked common test source")
    return fingerprint(root, paths)


def provenance(root, spec):
    from registry import inventory, MODULES
    commit = None
    if (root / ".git").exists():
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                         text=True).strip()
    package = root / "src" / "srsran_cupy"
    common = [package / "__init__.py", root / "pyproject.toml", root / "tests/conftest.py",
              *(package / "common").rglob("*.py")]
    sources = [*(root / "tests" / spec.folder).rglob("*.py"),
               *(root / "bench" / spec.folder).rglob("*.py")]
    # Shared tests run once in the full suite. Track their bytes for each declaring module.
    for name in spec.integration:
        path = root / "tests" / "integration" / f"{name}.py"
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked integration file: {path}")
        sources.append(path)
    # Include runtime tables and declared dependencies, excluding separately owned subpackages.
    seen = set()

    def add_source(module):
        if module.package in seen:
            return
        seen.add(module.package)
        folder = package.joinpath(*module.package.split("."))
        excluded = [package.joinpath(*s.package.split(".")) for s in MODULES.values()
                    if s.package.startswith(module.package + ".")]
        sources.extend(p for p in folder.rglob("*") if p.suffix in {".py", ".json"}
                       and not any(p.is_relative_to(child) for child in excluded))
        if "." in module.package:
            common.append(folder.parent / "__init__.py")
        for name in module.dependencies:
            add_source(MODULES[name])

    add_source(spec)
    return dict(git_commit=commit, common=fingerprint(root, common),
                source=fingerprint(root, sources), vectors=inventory(root, spec))


def cuda_version(number):
    return f"{number // 1000}.{number % 1000 // 10}"


def environment():
    release = Path("/etc/nv_tegra_release")
    return {"host": platform.node(), "platform": platform.platform(),
            "python": platform.python_version(), "executable": sys.executable,
            "l4t": release.read_text().splitlines()[0] if release.exists() else None}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def comparison_report(directory, comparisons):
    native = any("cpp_status" in pair for pair in comparisons)
    lines = ["## C++ 与 Python 性能对比" if native else "## CPU 与 GPU 对比", ""]
    if native:
        lines += ["C++ 使用 srsRAN release_25_10，单线程顺序处理整个批次。"
                  "时间为预置输入下的整次调用，包含函数内部开销，未计入编译、读写文件和输入准备。", ""]
    samples = [sample for pair in comparisons for sample in pair["timings"]]
    if samples:
        write_csv(directory / "comparison.csv", samples)
        lines += ["[逐项数据](comparison.csv) 中各项比值均为两列中位耗时相除。"
                  "例如 C++ / CuPy 大于 1 表示 CuPy 更快。" if native else
                  "[逐项数据](comparison.csv) 中 NumPy / CuPy 大于 1 表示 GPU 更快。", ""]
    for pair in comparisons:
        name = pair["module"]
        lines += [f"### [{name}]({name}/results.json) · {pair['status']}", ""]
        if "cpp_status" in pair:
            info = json.loads((directory / name / "cpp.json").read_text(encoding="utf-8"))
            build = info.get("build", {})
            lines += [f"[C++ 明细]({name}/cpp.json) · {pair['cpp_status']} · "
                      f"{build.get('compiler', '—')} · {build.get('machine', '—')}", ""]
            if name == "group3":
                lines += ["C++ 使用官方 generic DFT 和 cbf16 网格。Python 使用 complex64，"
                          "调制输入统一按 cbf16 精度量化。", ""]
            elif name == "group4":
                lines += ["Gold 包含偏移 7 与解包，低 PAPR 使用长度 144，PBCH 包含清零、生成与映射。"
                          "PBCH 官方网格为 cbf16，按照该精度逐元素核对。Python 使用 complex64。", ""]
            elif name == "group7":
                lines += ["A=11 使用官方短块编码器，其余编码由官方 CRC、Polar 和速率匹配组件组合。"
                          "译码调用官方 UCI 译码器。", ""]
        if pair.get("error"):
            lines += [f"无法对比，{pair['error']}。", ""]
        elif not pair["timings"]:
            lines += ["两个后端均通过正确性验证，本次未计时。", ""]
        else:
            columns = [(k, label + (" (ms)" if k.endswith("_ms") else ""))
                       for k, label in COLUMNS if pair["timings"][0].get(k) is not None]
            lines += ["| 参数 | 操作 | " + " | ".join(label for _, label in columns) + " |",
                      "|---|---|" + "---:|" * len(columns)]
            for row in pair["timings"]:
                values = " | ".join(f"{row[k]:.6f}" for k, _ in columns)
                lines.append(f"| {row['case']} | {row['operation']} | {values} |")
            lines.append("")
    return lines


def latency_rows(results):
    """Per-backend wall time distributions, independent of cross-backend pairing."""
    for result in results:
        if result["status"] != "PASS":
            continue
        for item in result.get("timings", []):
            samples = sorted(item["samples_ms"])
            n = len(samples)
            yield dict(module=result["module"], backend=result["backend"], case=item["case"],
                       operation=item["operation"], count=n, median_ms=item["ms"],
                       p95_ms=samples[(95 * n - 1) // 100], p99_ms=samples[(99 * n - 1) // 100],
                       max_ms=samples[-1], input_sha256=item["input_sha256"])


def summary(directory, results, comparisons):
    from registry import PYTEST_ONLY
    pairs = {pair["module"]: pair for pair in comparisons}
    rows = []
    for result in results:
        metrics = result.get("tests", {})
        pair = pairs.get(result["module"], {})
        rows.append(dict(
            run=directory.name, module=result["module"], status=result["status"],
            requested=result["requested"], backend=result.get("backend"), overall=result.get("overall"),
            core=metrics.get("core"), added=len(metrics.get("added", [])),
            collected=metrics.get("collected"), deselected=metrics.get("deselected"),
            skipped=metrics.get("skipped"), failed=metrics.get("failed"), errors=metrics.get("errors"),
            xfailed=metrics.get("xfailed"),
            passed=metrics.get("passed"), total=metrics.get("total"), unit=metrics.get("unit"),
            max_abs_error=metrics.get("max_abs_error"),
            test_seconds=result.get("test_seconds"), pool_peak_bytes=result.get("pool_peak_bytes"),
            commit=result.get("git_commit"), source_sha256=result.get("source", {}).get("sha256"),
            vectors_sha256=result.get("vectors", {}).get("sha256"),
            error=result.get("error"), cpp_status=pair.get("cpp_status", result.get("cpp")),
            benchmark=result.get("benchmark"), stages=result.get("stages", {}).get("status"),
            comparison_status=pair.get("status"),
            comparison_error=pair.get("error")))
    write_csv(directory / "summary.csv", rows)

    options = results[0]["options"]
    timing_note = ("本次只校验正确性。" if options["no_bench"] else
                   f"每项预热 {options['warmup']} 次，记录 {options['repeats']} 次同步调用的中位数。")
    title = "、".join(dict.fromkeys(r["requested"] for r in results))
    if any("cpp_status" in pair for pair in comparisons):
        title += "，另测 C++ 基准"
    overall = "PASS" if all(r.get("overall") == "PASS" for r in results + comparisons) else "FAIL"
    lines = [f"# srsRAN 离线验证 · {directory.name}", "",
             f"**本次所选任务总判定 {overall}**。请求后端为 {title}。{timing_note}", "",
             "| 模块 | 请求 | 数值与基准 | 实际后端 | 通过 / 总数 | 最大绝对误差 | 测试耗时 (s) | CuPy 池峰值 (MiB) |",
             "|---|---|---|---|---|---:|---:|---:|"]
    for row in rows:
        count = (f"{row['passed']} / {row['total']} {row['unit']}"
                 if row["total"] is not None else "—")
        peak = row["pool_peak_bytes"]
        memory = "—" if peak is None else f"{peak / 2**20:.2f}"
        name = row["module"]
        error = row["max_abs_error"] if row["max_abs_error"] is not None else "—"
        lines.append(f"| [{name}]({name}/{log_filename(name)}) | {row['requested']} | {row['status']} | "
                     f"{row['backend'] or '—'} | {count} | {error} | {row['test_seconds'] or '—'} | {memory} |")
    lines += ["", "测试耗时包含向量读取和校验。池峰值仅统计向量测试期间 CuPy 内存池的在用分配。",
              "按 pytest 选中项计数，内部循环和向量单列。", ""]
    if PYTEST_ONLY:
        lines += ["仅 pytest、待注册（不计统一框架通过） " + "、".join(PYTEST_ONLY), ""]
    for r in results:
        lines.append(f"- {r['module']} / {r['requested']} · 性能 {r.get('benchmark', '—')} · "
                     f"C++ {pairs.get(r['module'], {}).get('cpp_status', r.get('cpp', '—'))} · "
                     f"阶段保存与重读 {r.get('stages', {}).get('status', '—')}")
        t = r.get("tests", {})
        if "core" in t:
            lines.append(f"- 核心 {t['core']}，自动新增 {len(t['added'])} 项。新增 ID 见本端 JSON 的 `tests.added`。")
        if t:
            lines += [f"- {r['module']} / {r['requested']} · 收集 {t['collected']}，排除 {t['deselected']}，"
                      f"选中 {t['total']}，失败 {t['failed']}，错误 {t['errors']}，跳过 {t['skipped']}，"
                      f"预期失败 {t['xfailed']}。覆盖 `{t.get('coverage', {})}`"]
    lines += [""]
    latency = list(latency_rows(results))
    if latency:
        write_csv(directory / "latency.csv", latency)
        lines += ["[各模块 NumPy / CuPy 延迟分布](latency.csv) · 单次调用的中位数、P95、P99 和最大值。"
                  "短测仅用于检查计时入口，各项耗时不能累加为整链耗时。", ""]
    if comparisons:
        lines.extend(comparison_report(directory, comparisons))
    lines += ["## 环境与复现信息", ""]
    for result in results:
        name = result["module"]
        backend = result["requested"]
        filename = pairs[name]["files"][backend] if name in pairs else "results.json"
        lines += [f"### [{name} · {backend}]({name}/{filename})", ""]
        env = result.get("environment", {})
        lines += [f"- {env.get('host')} · Python {env.get('python')} · NumPy {env.get('numpy')} "
                  f"· CuPy {env.get('cupy', '—')} · 设备 {env.get('device', 'CPU 或未确认')}",
                  f"- Git 提交 `{result.get('git_commit') or '无 Git 元数据'}`",
                  f"- 源码 SHA-256 `{result.get('source', {}).get('sha256', '—')}`",
                  f"- 向量 SHA-256 `{result.get('vectors', {}).get('sha256', '—')}`"]
        if env.get("cuda_runtime"):
            lines.append(f"- CUDA Runtime {cuda_version(env['cuda_runtime'])} · 驱动 API {cuda_version(env['cuda_driver'])}"
                         f" · sm_{env['capability']}")
        error = result.get("tests", {}).get("max_abs_error")
        if error is not None:
            lines.append(f"- 向量最大绝对误差 {error:.3g}（按原测试打印精度）")
        if result.get("error"):
            lines.append(f"- 失败原因 {result['error']}")
        lines.append("")
        if result.get("timings") and name not in pairs:
            lines += ["| 参数 | 操作 | 中位数 (ms) |", "|---|---|---:|"]
            for sample in result["timings"]:
                lines.append(f"| {sample['case']} | {sample['operation']} | {sample['ms']:.4f} |")
            lines.append("")
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
