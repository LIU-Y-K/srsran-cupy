# AGENTS.md — srsran-cupy 开发与评审规范

本文件是面向所有自动化编码助手（Codex / Claude Code / Antigravity / Cursor / GitHub Copilot Coding Agent）的仓库级权威行为规范。所有改动除遵循本规范外，还须通过 `.github/workflows/pr-hygiene.yml` 与 CPU CI 的确定性检查。

---

## 1. 项目定位与目标环境

- **项目**：面向 **Jetson Orin NX 8GB (`sm_87`)** 的 5G NR 物理层纯 **CuPy** GPU 转写，对照 `srsRAN Project`（`release_25_10`）官方单元测试向量与算法定义，并保留等价 **NumPy** 后端供无 GPU 开发与 CI 验证。
- **许可**：**GNU AGPL-3.0**（与上游一致）。
- **核心依赖**：仅允许 `NumPy`、`CuPy`、`PyYAML`（及测试期 `pytest`）；新增第三方依赖必须先经 RFC 讨论并获维护者批准。
- **Python 兼容**：主线验收环境为 **Python 3.10 + NumPy 1.24.4 + CuPy 12.3.0**；`lower_phy` 及公共层代码保持 **Python 3.8** 语法兼容。

---

## 2. 不可违背的工程红线

1. **严格后端隔离**
   - `src/srsran_cupy/` 下**严禁顶层 `import cupy` / `from cupy ...`**（`common/backend.py` 除外）；统一使用 `from srsran_cupy.common.backend import xp, GPU, to_host`。
   - 允许在 `if GPU:` 分支或函数内部延迟导入 CuPy 专属核/API，但**必须**提供等价的 NumPy 实现，使 `SRSRAN_CUPY_BACKEND=numpy` 在无 CuPy 环境下完整通过。
   - 显式指定 `SRSRAN_CUPY_BACKEND=cupy` 时，GPU 不可用必须报错退出，严禁静默回退到 CPU。
2. **禁止数据造假与弱化测试**
   - 对比 srsRAN 官方向量时，**严禁**通过事后拟合缩放因子、自动对齐归一化或放宽既有容差让测试通过。
   - **严禁**私自修改、删减 `tests/vectors/` 中已固定的官方向量或绕过 SHA-256 清单校验。
   - 每个模块除官方向量外，必须保留至少一种独立数学参考或无噪声闭环单测。
3. **跨模块接口与设备驻留（遵循 `rfcs/0001-common-interface.md`）**
   - 模块间传递与返回数组默认保持在设备端（NumPy 后端为 `ndarray`），热路径不得隐式拷回主机；不得在模块内调用 `free_all_blocks()` 清空全局内存池。
   - 单时隙网格约定 `complex64[P, S, K]`（`K` 从低频到高频），波形 `complex64[P, T]`；硬比特 `uint8`（0/1），软比特 LLR `int8`（正值表示比特 0，有限范围 `[-120, 120]`）。
   - 任何跨模块公共接口、维度或 dtype 变更，必须先更新对应 RFC 并在关联 Issue 讨论。
4. **模块自治边界**
   - 一次 PR 只解决一个聚焦任务；**不要**顺手重构或修改不属于当前任务的其他模块（参见 `.github/CODEOWNERS`）。
5. **公开仓库合规、隐私与安全**
   - **严禁**提交往届未授权代码/PPT、实验室或个人机器绝对路径（`/home/...`、`/Users/...`、`C:\...`、`D:\...`）、内网 IP、SSH 凭据、GitHub Token 或未经本人同意的同学真实姓名。
   - 文档、注释与 Issue 中统一使用 GitHub 用户名或「N 号模块负责人」。
   - **严禁**修改 `.github/workflows/` 以自动在 Self-Hosted Runner 上执行外部 fork PR 代码；包含 `pull_request_target` 的工作流禁止检出 PR 头分支代码。

---

## 3. 常用验证命令（提交前必跑）

### CPU（无 GPU / 开发机 / CI 必过）

```bash
# 3 号 OFDM 官方测试向量与独立数学参考
SRSRAN_CUPY_BACKEND=numpy python -I -B tests/lower_phy/test_ofdm_vectors.py
SRSRAN_CUPY_BACKEND=numpy python -I -B tests/lower_phy/test_ofdm.py

# 9 号 PDSCH/PUSCH 官方测试向量与闭环
SRSRAN_CUPY_BACKEND=numpy python -I -B tests/channel_processors/test_processor_vectors.py

# 若仓库已接入 pytest / tools/run_tests.py（推荐全仓回归）
SRSRAN_CUPY_BACKEND=numpy python -B -m pytest -q -ra -m "not gpu"
```

### GPU（有匹配 CUDA 的 CuPy 环境时）

```bash
SRSRAN_CUPY_BACKEND=cupy python -I -B tests/lower_phy/test_ofdm_vectors.py
SRSRAN_CUPY_BACKEND=cupy python -I -B tests/lower_phy/test_ofdm.py
```

### 汇报真实性要求
- 桌面 GPU（如 RTX 3050/3060）实测结果**不得**冒充 Jetson Orin NX 验收结论；
- 未在真实 GPU / Orin 运行的项，必须在 PR 描述中明确标为「待实机复测」，不得虚报通过。

---

## 4. 关键目录与参考文档

- `rfcs/`：公共接口（`0001`）、分层 CI（`0002`）、模块规范（`0003`、`0004`）、全公共模块端到端验收（`0005`）、统一时域信道仿真（`0006`）、端到端通信性能与实时性 Benchmark（`0007`）。
- `src/srsran_cupy/`：各物理层模块实现（`common/`、`lower_phy/`、`channel_processors/` 等）。
- `tests/`：各模块测试与 `tests/vectors/` 溯源向量清单。
- `.github/CODEOWNERS`：各目录代码责任人与审阅路由。
- `.github/copilot-instructions.md`：GitHub Copilot 对话与 PR 自动审阅专用检查清单。
