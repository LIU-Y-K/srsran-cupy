# 系统架构、模块分工与联调路线图

本文档汇总 **srsran-cupy**（5G NR 物理层纯 CuPy GPU 转写项目）的整体架构、9 个模块的职责与验收标准、模块间数据流依赖，以及分阶段联调路线图，便于全体成员与 1 号联调负责人对齐节奏。

---

## 1. 目标平台与统一技术约束

- **硬件平台**：NVIDIA Jetson Orin NX 8GB（Ampere `sm_87`，1024 CUDA Cores，8 GB CPU/GPU 共享 LPDDR5 内存）
公共验收使用 Python 3.10，3.8 仅保留 OFDM 兼容提示。双端接口遵循 [RFC 0001](../rfcs/0001-common-interface.md)。下图为目标链路，当前可复现 2 至 9 号的模块测试，跨模块验证范围见[联调用例](../tests/integration)。
- **开源合规**：遵循上游 srsRAN Project 协议采用 **AGPL-3.0**；**严禁**向公开仓库提交未授权材料、实验室私有密钥或个人隐私信息。

---

## 2. 端到端数据流与模块衔接

### 下行 PDSCH 发送链（TX）

```mermaid
flowchart LR
    TB["传输块 TB / 比特"] --> G7["7号: CRC / 公共编码"]
    G7 --> G6["6号: LDPC 编码、分段与速率匹配"]
    G6 --> G2["2号: 扰码与星座调制"]
    G2 --> G8["8号: 层映射与预编码"]
    G4["4号: Gold / DMRS 序列与参考信号映射"] --> RG["频域资源网格<br/>complex64"]
    G8 --> RG
    RG --> G3["3号: OFDM 调制<br/>IFFT + CP + 相位补偿"]
    G3 --> TX["时域基带样本"]
    G9["9号: PDSCH 链路装配与对端测试"] -. 编排 .-> G6
    G1["1号: upper_phy 公共接口、缓存、CI 与 Orin 实测"] -. 统一接入 .-> G9
```

### 上行 PUSCH 接收链（RX）

```mermaid
flowchart LR
    RX["时域基带样本"] --> G3["3号: OFDM 解调<br/>去CP + FFT + 窗偏/相位补偿"]
    G3 --> RG["频域资源网格<br/>complex64"]
    G4["4号: DMRS / 低 PAPR 序列参考"] --> G5["5号: 信道与噪声估计、插值、均衡<br/>SISO / SIMO / MIMO"]
    RG --> G5
    G8["8号: 变换预编码逆过程/码本协同"] -. 单层与双层联调 .-> G5
    G5 --> G2["2号: 软解调 LLR 与解扰"]
    G2 --> G6["6号: LDPC 解速率匹配与译码"]
    G6 --> G7["7号: CRC 校验 / UCI Polar 译码"]
    G7 --> OUT["恢复传输块与 CRC 结果"]
    G9["9号: PUSCH 接收链装配与离线对端"] -. 编排 .-> G5
```

---

## 3. 九大模块职责、代码入口与验收标准

> 各模块均在 GitHub Issues 中对应一条独立的分管追踪任务（带 `group-1` … `group-9` 标签），用于记录接口对齐、PR 链接与验收进展。

| 模块 | 规划目录（`src/srsran_cupy/`） | 对应 srsRAN 入口 | 负责内容 | 主要验收标准 | 关键依赖与联调对象 | 当前状态 |
|---|---|---|---|---|---|---|
| **1 号** | `common/` + 顶层入口 | `upper_phy.h` | 整体联调、公共接口、测试框架、缓存管理、Orin 实测与发布 | 统一入口可复跑，维度/类型/位序明确；完成模块接入和 Orin 验证，保存版本、输入哈希、误差及资源记录 | 全模块上游规范（`RFC 0001` / `RFC 0002`） | 公共接口与 CI 方案待定稿 |
| **2 号** | `modulation/` | `channel_modulation` | 实现调制解调，补充扰码、解扰和比特工具 | 保持已有官方向量及解调测试覆盖；新增扰码具备独立参考，量化和位序正确 | 依赖 4 号 Gold 序列（或内部按同定义对齐）；对接 5、6、8、9 号 | 已注册，含[扰码、调制、层映射、均衡和解调联调](../tests/integration/test_modulation_link.py) |
| **3 号** | `lower_phy/` | `lower/modulation` | FFT/IFFT、CP、相位补偿、资源网格映射与提取 | 官方 DFT/OFDM 向量通过；CP 长度、RE 位置、缩放和采样数量准确 | 对接 4、5、8、9 号频域网格与 1 号统一入口 | v2 原版实测通过，本分支已适配 |
| **4 号** | `sequences/` | `sequence_generators` | Gold、低 PAPR 序列、DMRS 生成及参考信号映射 | 二进制序列逐比特一致；参考符号、位置、数量、顺序和功率符合参考 | 向 2、5、9 号提供序列与 DMRS 映射 | 已迁移，待作者复核 |
| **5 号** | `channel_estimation/` | `channel_estimator` / `equalization` | 信道与噪声估计、插值、均衡，含 SISO、SIMO 和双层 MIMO | 官方估计器用例通过；均衡符号和输出噪声均需验算，不能只看星座图 | 依赖 3 号网格、4 号 DMRS；与 8 号核对层、发送端口和接收端口；输出给 2 号解调 | 已注册，均衡采用官方向量，估计器采用闭环测试 |
| **6 号** | `channel_coding/ldpc/` | `channel_coding/ldpc` | LDPC、码块分段、速率匹配/反匹配、译码 | BG1/BG2 选定参数通过官方对照；无噪声恢复原比特并通过 CRC | 依赖 7 号公共 CRC；对接 2、9 号 | 已注册，饱和与 HARQ 跨后端边界待复核 |
| **7 号** | `channel_coding/` | `channel_coding` | 公共 CRC、Polar、交织、短块与 UCI 编码 | CRC 及编解码比特一致；交织、速率匹配和译码分别具备独立验证 | 为 6、9 号提供公共 CRC | 已迁移，待作者复核 |
| **8 号** | `precoding/` | `generic_functions/precoding` | 层映射、预编码、变换预编码、选定码本 | 层/端口顺序、矩阵方向和归一化正确，与 5 号核对方阵和非方阵预编码 | 与 5 号联调单层和双层，对接 2、3、9 号 | 已注册，含[预编码与 5 号估计、均衡联调](../tests/integration/test_precoding_equalization.py) |
| **9 号** | `channel_processors/` | `channel_processors` | PDSCH 发送、PUSCH 接收链装配及离线测试对端，配合 1 号联调 | 官方信道向量通过；保存逐阶段结果，无噪声恢复输入比特并通过 CRC，向 1 号提交链路测试入口 | 已使用公共 OFDM、Gold 和 CRC，其余依赖逐项联调 | [离线链路](modules/channel_processors.md)已注册，阶段重读另验 |

---

## 4. 里程碑规划（对应 GitHub Milestones）

### Milestone 1（M1）：公共接口与 CI 基础设施定稿
- 定稿 [`RFC 0001`](../rfcs/0001-common-interface.md)（解决 5 项未决接口问题：批处理维度、多端口约定、LLR 类型、显存预算、公共 dataclass 位置）。
- 定稿 [`RFC 0002`](../rfcs/0002-ci-and-hardware-verification.md)，跑通 Layer 1 GitHub Actions CPU CI，由 1 号负责 Orin 自动回归和独立正式验收。
- 完成 3 号模块 v2（`9b495c0`）在 Orin NX 上的实机三方复测（CuPy vs NumPy vs srsRAN C++）。

### Milestone 2（M2）：各核心模块接入与单模块验收
- 首批由 1 号集中迁入 4、7 号并适配 3 号。2、5、6、8 号已通过独立 PR 接入，八组均可按[清单](../tools/modules.json)单独调度。
- 每个模块 PR 自动通过 Layer 1 CPU 官方向量与独立参考测试，并在对应分管 Issue 中贴出 Orin GPU 实测摘要。
- 5 号与 8 号按[八种拓扑](../tools/README.md)验证预编码、估计与均衡。6 号与 7 号完成码块分段 + CRC 闭环校验。

### Milestone 3（M3）：端到端链路联调与 Orin 实测发布
- 9 号完成 PDSCH 发送链与 PUSCH 接收链装配，输出逐阶段中间张量核对记录并通过无噪声 CRC 闭环。
- 1 号完成统一入口联调、常驻显存目标（2 GB）复核与 Orin NX 端到端基准发布（本地 `artifacts/` 记录）。
- 形成结构清晰、可复现的开源成果仓库（后续可扩展实网 SSB/MIB 解调与基于 DLPack 的神经网络接收机实验）。
