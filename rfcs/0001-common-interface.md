# RFC 0001 公共接口约定

评审中 · Triwalt（3 号）原拟，1 号按 v0.7 迁移实践及各组确认修订，6 号补充 LDPC 契约 · 2026-12-22 · 影响全部模块 · [#1](https://github.com/Triwalt/srsran-cupy/issues/1)、[#48](https://github.com/Triwalt/srsran-cupy/issues/48)、[#49](https://github.com/Triwalt/srsran-cupy/issues/49)、[#50](https://github.com/Triwalt/srsran-cupy/issues/50)

## 1. 调用与设备

调用前显式设置 `SRSRAN_CUPY_BACKEND=numpy` 或 `cupy`。两端同一路径、签名、返回结构和语义。公共选择来自 `srsran_cupy.common.backend` 的 `xp`、`GPU`、`to_host`。保留交互式 `auto` 兼容方式，验收必须选定后端，GPU 请求失败不得回退。CPU 运行与收集不要求 CuPy。允许模块内部函数、类、原地操作和延迟加载的 CUDA 核，须提供可验证的 CPU 路径。

GPU 数据数组保留在设备上，配置和控制标量可来自主机。文档声明传输、同步、原地写入、别名、返回对象寿命和缓存。计算数组通常由调用方持有。跨模块共享的类型放在 `common/`，专用配置留在本模块。新共享字段的名称和单位由接口双方提出、1 号协调。

## 2. 维度和位序

| 数据 | 公共接口 |
|---|---|
| 网格 | 单时隙 `[P,S,K]`，批量 `[B,P,S,K]`，单端口也保留 P。K 从低频到高频，DFT bin 转换在 OFDM 内部。符号下标从时隙内 0 开始，普通 CP 14 个，扩展 CP 12 个 |
| 波形 | `complex64[P,T]`，多时隙沿 T 拼接，明确首时隙和数量。独立单端口兼容方法见 [RFC 0003](0003-lower-phy-ofdm.md) |
| 信道、层与权值（D1） | 物理信道 `[Rx,P,S,K]`，等效信道 `[Rx,L,S,K]`，层符号 `[L,RE]`，权重 `[L,P]`，输出 `[P,RE]`。复数用 complex64，功率和缩放用 float32。5、9 号已在 #48 确认，待 8 号同步留档后定稿 |
| 比特 | 逐位 uint8，顺序为传输顺序，下标 0 最先，打包 MSB 在前。每 Qm 位的首位为 b(0)。短块 UCI 重复/固定占位为 254/255；LDPC filler 为 254（二者含义独立），普通信息、CRC 和打孔/速率匹配输出为 0/1 |
| LLR | int8，正值倾向 0，0 未知（硬判决取 1），有限值在 [-120,120]；LDPC 将 +127/-127 作为固定比特标记，内部可用更宽 dtype。量化顺序、舍入与逐次饱和规则见下文 D2（#49） |
| 坐标 | 配置下标用整数，DMRS 坐标列 int32，索引从 0 起。CRC 按明确的多项式名称选择，例如 CRC24A 和 CRC24B |

一次接收全部端口，内部可循环。支持单时隙优化和按需批处理。复用对象应注明并发和流限制。全链路常驻显存目标为 2 GB（2,000,000,000 字节），供常规 Orin 配置共用，不按组平分；超出时给出配置、持续时间和原因。各成员负责专用缓存，1 号协调公共内存池观测与清理时机，模块不得清空公共池。各组缓存边界与资源观测约定见下文 Q4（[#1](https://github.com/Triwalt/srsran-cupy/issues/1#issuecomment-7862540928)）。

## 3. 议题决策与共识状态

讨论总入口为 [#1](https://github.com/Triwalt/srsran-cupy/issues/1)，跨模块分项拆至 [#48](https://github.com/Triwalt/srsran-cupy/issues/48)、[#49](https://github.com/Triwalt/srsran-cupy/issues/49)、[#50](https://github.com/Triwalt/srsran-cupy/issues/50)。由于 D1 尚待 8 号在 #48 同步确认，本 RFC 整体仍保持「评审中」。

| 分项 | 议题 | 参与组 | 当前状态（截至 2026-12-22） |
|---|---|---|---|
| Q4 · 显存预算、缓存边界与观测 | [#1](https://github.com/Triwalt/srsran-cupy/issues/1#issuecomment-7862540928) | 2–9 号 | **8/8 组全部同意**整链共用 2 GB 目标与缓存边界 |
| D1 · 预编码、信道估计与均衡 | [#48](https://github.com/Triwalt/srsran-cupy/issues/48) | 5、8、9 号 | 1、5、8、9 号已在 #1 原则一致；5、9 号已在 #48 留档，**待 8 号在 #48 同步确认后收口** |
| D2 · LLR 量化、舍入、硬判决与饱和 | [#49](https://github.com/Triwalt/srsran-cupy/issues/49) | 2、6、9 号 | **已收齐共识**；核心量化与去临时修正已合入主线（#58、#59、#62） |
| D3 · Gold 序列、扰码与特殊占位符 | [#50](https://github.com/Triwalt/srsran-cupy/issues/50) | 2、4、6、7、9 号 | **5/5 组全部确认**职责与阶段边界 |

评审中报告的本地联调结果不等于主线已覆盖。按 [RFC 0002](0002-ci-and-hardware-verification.md) 复跑，把能区分候选规则的反例和受测 SHA 一同附上。

### Q4 · 显存预算、缓存边界与资源观测（2–9 号）

2–9 号已全部同意保留整链共用 **2 GB（2,000,000,000 字节）** 常驻显存目标，不按组平分，无预算调整需求。各模块维护自身可重建缓存，HARQ 软缓冲等业务状态按协议保留、不得随缓存回收；**禁止在模块内部调用 `free_all_blocks()` 清空 CuPy 公共内存池**。以下按各组在 #1 的核对回复汇总边界：

| 组 | 缓存形态与上限 | 设备/流绑定与释放边界 | 视图 / 原地写入与输出寿命 |
|---|---|---|---|
| 2 号 | [无模块级 GPU 数组缓存](https://github.com/Triwalt/srsran-cupy/issues/1#issuecomment-7904676953)（对照 `751628d`）：实例私有只读表 `ModulationMapper` 3,460 B、`DemodulationMapper` 608 B（首次 GPU 软解调建 1 个 `RawModule`）、`GoldSequenceGenerator` GPU 跳表默认 5,952 B（`max_jump_pow2=24`，上限 63 时 15,624 B）及 4 个 `RawKernel` | 构造时分配于当前活动设备，不按多卡分桶；无跨调用可变工作区或业务状态；实例解除引用后随 GC 归还内存池 | 核心算子、`get_*constellation()` 及 `to_packed_aligned()` 返回独立对象；`BitBuffer.slice` 返回共享视图，`BitBuffer.from_bytes` 传入 1D `uint8` 时复用存储，`copy_offset` / `BitBuffer.insert` 原地写入 |
| 3 号 | [无全局数组或 Plan 缓存](https://github.com/Triwalt/srsran-cupy/issues/1#issuecomment-7868651761)（进程级仅 4 个 `RawKernel`）：`OfdmModulator`/`OfdmDemodulator` 实例私有 `self._cache`（LRU 上限 4 个外层键）；同键下按 `first`（最多 `2**mu` 项）共用 `Workspace`（`a`/`b`、`cufft.Plan1d`、接收端 `ramp[K]`），其余时隙仅持百字节级小表；`capture_slot()` 独立持有 `SlotGraph` 资源；`apply_channel` 无状态 | GPU 外层键含 `(device_id, stream_ptr)` 与配置；NumPy 键含 `first`（最多 4 项）。`set_center_frequency()` 清空本实例缓存；淘汰第 5 键或跨超过 4 流轮转前须确保被淘汰流核已完成；GC 时析构归还池 | 所有公开输出（含 `SlotGraph.replay()`、`apply_channel`）均为新分配独立数组，无需为防覆盖复制 |
| 4 号 | [按核对象与主机小表缓存](https://github.com/Triwalt/srsran-cupy/issues/1#issuecomment-7955782180)：Gold、低 PAPR、DMRS 与映射各最多 1 个 `RawKernel`（不随长度增长）；低 PAPR 主机侧最多 4 张短表（共 3,600 B）与 77 项素数查询 | 不跨调用保留导频、坐标或掩码设备数组，无跨调用业务状态；实际占用待 Orin 整链复测 | 生成与提取结果可独立保留；`map_reference` 原地写入目标网格，留存须在复用前复制 |
| 5 号 | [完全无状态](https://github.com/Triwalt/srsran-cupy/issues/1#issuecomment-7887461337)（对照合入 #67 前实现，仅纯 Python 常数 `_RC_TAPS`；#67 增量缓存见下文注记），无模块级或类级常驻 GPU 数组，不复用工作区 | 无缓存与业务状态，不原地修改输入 | 每次返回新分配的当前后端数组，由调用方持有与释放，无别名覆盖 |
| 6 号 | [静态表与 HARQ 分离](https://github.com/Triwalt/srsran-cupy/issues/1#issuecomment-7869411783)：基图、节点与 shift 在实例内按 `BG/Zc` 缓存，主表为有界进程级 LRU | HARQ 按 `(BG, Zc, RV, 调制, Nref, full_length, cw_offset)` 隔离，不同 RV 独立；`clear_cache()` 清空 HARQ（CuPy 同时释放图与索引），尚无仅释放静态表而保留 HARQ 的公共入口 | `rate_dematch()` 返回独立数组；`segment_rx()` 返回输入视图，长期保留或修改前需复制；批量译码返回本次批量输出切片 |
| 7 号 | [按设备、流与参数缓存](https://github.com/Triwalt/srsran-cupy/issues/1#issuecomment-7904046873)：GPU 端 CRC 权重、Polar 索引与 SSC 译码步骤 LRU 上限 96 项（每线程默认流绕过缓存）；另有有界主机侧预计算表及内核对象 | 缓存键持有流引用，无跨调用业务状态；清理前需暂停相关调用并等待使用过缓存表的流完成，再调内部 `_device_table.cache_clear()` | 部分单条输出为本次新建数组的视图，后续调用不会改写前次结果，长期留存无需额外复制 |
| 8 号 | [全局码本缓存](https://github.com/Triwalt/srsran-cupy/issues/1#issuecomment-7865966224)（对照合入 #66 前实现；#66 增量缓存见下文注记）：`_PUSCH_CODEBOOKS` 首次调用构建 6 种拓扑共 71 个 `complex64` 矩阵及堆叠张量（总计 < 10 KB）；无跨调用业务状态或复用工作区 | 绑定首次调用的活动设备（未按 device ID 分桶，不支持跨设备直接复用，可置空重建） | `get_pusch_precoder`、`get_selected_codebook`、`make_*` 返回独立对象；`get_pusch_codebook` 返回共享列表（原地修改前需 `.copy()`）；`PrecodingWeightMatrix.to_*`/`get_port_coefficients`/`get_prg_coefficients` 返回视图或引用；`ChannelPrecoder`/`TransformPrecoder` 默认返回新数组（传入 `output=` 时原地写入）；`LayerMapper.map_layers` 返回新数组，`demap_layers` 单层连续 2D 输入可能返回输入视图，修改输入前需 `.copy()` |
| 9 号 | [处理器内部表与实例](https://github.com/Triwalt/srsran-cupy/issues/1#issuecomment-7886167250)（对照 `a27b329`；#65 增量缓存见下文注记）：兼容 LDPC 表按 `(BG, Zc, 设备)` 稠密/稀疏各 102 项，编码核最多 32 项；短块表按位数与设备最多 100 项（另 1 个反匹配核）；高阶解调核按 Qm（当前接收路径 4/6/8）；主机 UCI 调度最多 32 项；低 PAPR 静态表 1 项 | `OfflineSlot` 每实例持有一对 OFDM 调制/解调器（无全局实例池），换 numerology/网格宽度/DFT 长度重建；按同设备串行复用，不承诺并发安全，部分设备表未按流分键，跨流前须由调用方同步。公共 6 号反匹配用 `new_data=True`，但 6 号仍持软缓冲副本；用完释放实例与结果引用 | `tx_grid` 引用传入网格，部分阶段和码块切片共享底层数组，需在修改或复用原缓冲前 `.copy()` |

注：上表保留各组在 #1 的原核对回复；截至基线 `f17b935`，后续 PR 新增的缓存为：#65（9 号 `src/srsran_cupy/channel_processors/uci.py:154-168` 新增线程局部 `_last_indices`，按 `(stream, buf, device.id)` 复用最近一组 `int32` 索引并返回 `.copy()`）、#66（8 号 `src/srsran_cupy/precoding/_gpu_kernels.py:210-220` 新增 `@lru_cache(maxsize=None)` 缓存 5 个 `RawKernel`）、#67（5 号 `src/srsran_cupy/channel_estimation/estimator.py:59-61` 新增按 `(_dev_id(), ...)` 缓存设备数组的 `_EPOCHS_CACHE`、`_COEF_CACHE`、`_PK_CACHE`，`_cuda.py:358-368` 新增按 `(dev_id, name)` 缓存 5 个 `RawKernel` 的 `_KERNELS`）、#70（`54e9ab1`，2 号补充按设备与流轻量复用只读入口）；#71（`f17b935`）已包含在 4 号回复中。具体细节以各模块代码与文档为准。

**公共只读分阶段资源观测入口约定**：在正式计时外分阶段采样，采样过程保持只读——不自动同步设备、不清空内存池，也不触发成员 `clear_cache()`。同时报告 CuPy 池在用字节、预留总量、进程 RSS 与系统可用内存；预留总量已包含在用量，不同口径不得相加。预留超过 2 GB 时先记录配置、持续时间和原因，整链结论结合稳态记录及池外分配另行核对。公共只读资源观测入口归口于 `src/srsran_cupy/common/resources.py`，具体接口清单、调用方式与当前实现状态以 `tools/README.md` 为准。

### D1 · 信道、层和端口（5、8、9 号 · [#48](https://github.com/Triwalt/srsran-cupy/issues/48)）

1、5、8、9 号已在 #1 达成原则一致，5 号与 9 号已在 #48 留档确认，**待 8 号在 #48 同步确认后收口**。沿用 [1 号提案](https://github.com/Triwalt/srsran-cupy/issues/1#issuecomment-7757545047)：每个 RE 上，层数为 $L$，端口数为 $P$，权重 $W$ 形状为 `[L,P]`，取普通转置，$Y=W^T X$，$H_{eff}=H_{ch}W^T$，不取共轭。传给均衡器的已是等效信道时不可再次乘权重，不要靠方阵形状猜方向。

- **5 号确认（[#48](https://github.com/Triwalt/srsran-cupy/issues/48#issuecomment-7887456879)）**：`equalize` 逐 RE 输入 `[Rx,L,RE]`（或 2D `[Rx,L]`）配 `[Rx,RE]`，返回符号、等效噪声方差各 `[L,RE]`（`complex64` / `float32`）；整网入口输入 `[Rx,L,S,K]` 配 `[Rx,S,K]`，返回各 `[L,S,K]`，符号与方差始终同序。`noise_var` 为均衡前（DFT 后）每接收端口噪声方差（标量广播或 `[Rx]` 逐端口生效；任一端口 `<= 0` 或非有限时输出零符号与 `+inf` 方差）。`tx_scaling` 默认 `1.0`（上游不额外缩放时不重复归一化）。`1xN`（ZF/MMSE）与 `2xN`（ZF）均按 `sum_p |W[l,p]|^2 * sigma_p^2` 计算输出噪声方差。`estimate_channel` 直接输出等效信道 `[Rx,L,S,K]` 与 `[Rx]`（已做 `cbf16` 对齐），无需额外转换、缩放或再乘预编码权重。
- **8 号说明（[#1](https://github.com/Triwalt/srsran-cupy/issues/1#issuecomment-7869458611)，待同步至 #48）**：默认功率归一化仅在码本生成阶段生效，自定义权重不做隐式归一化；`cbf16` 量化仅在 `ChannelPrecoder` 输出阶段生效（默认 `default_quantize_cbf16=True`，可显式关闭为纯 `complex64`）。通用预编码支持任意 `1 <= L <= P <= 4` 复数权重（含非对角与非方阵）；现有验证回调 `run_2x2_joint_chain` 接收 `[Rx,RE,L]`，由调用侧做轴置换与参数名适配（见 [RFC 0005](0005-public-chain-acceptance.md)），并同步交织符号与等效噪声方差。
- **9 号确认（[#48](https://github.com/Triwalt/srsran-cupy/issues/48#issuecomment-7886173205)）**：在 #34 双层实验入口将旧权重 `A[P,L]` 在调用边界转置一次为 `W[L,P] = A.T` 后传给 `apply_precoding`（此处 `quantize_cbf16=False`），接收端按数据 RE 取 `[Rx,L,RE]` 送 `equalize`（ZF、`tx_scaling=1.0`），返回的 `[L,RE]` 符号和方差同步经 `demap_layers` 按 RE 优先、层次序还原。

### D2 · LLR 量化、舍入、硬判决与饱和（2、6、9 号 · [#49](https://github.com/Triwalt/srsran-cupy/issues/49)）

2、6、9 号已全部在 #49 确认统一对齐 `srsRAN release_25_10` C++ 标量规则（[#49 · 6 号](https://github.com/Triwalt/srsran-cupy/issues/49#issuecomment-7869417222)、[9 号](https://github.com/Triwalt/srsran-cupy/issues/49#issuecomment-7886174063)、[2 号](https://github.com/Triwalt/srsran-cupy/issues/49#issuecomment-7904677316)），核心量化与去临时修正已通过 #58、#59、#62 合入主线：

1. **类型与有限范围**：公共软比特为 `int8`，有限范围 `[-120, 120]`，固定标记 `±127` 单独保留；普通软解调仅输出有限值（`PI_2_BPSK`、`BPSK`、`QPSK` 范围上限 `24`，`QAM16`、`QAM64`、`QAM256` 范围上限 `20`）。
2. **`float32` 量化顺序与舍入**：先裁剪至 `[-range_limit, range_limit]`，再严格按 `float32` 顺序计算 `(clipped / range_limit) * 120.0f`（不预合并比例因子），对缩放结果按最近整数、恰好半整数向远离零方向舍入。GPU 端使用 `roundf`，主机/NumPy 端按整数与小数部分判断，避免 `floor(|x| + 0.5f)` 在 `0x3effffff`（`0x3dcccccc` / `0xbdcccccc` 缩放结果）上误进位；`NaN` 量化为 `0`。
3. **硬判决**：正值判 `0`，负值与 `0` 均判 `1`（`<= 0`）。
4. **合并与饱和**：有限值按观测顺序两两相加并**逐次饱和**至 `[-120, 120]`，不得溢出为固定标记；固定标记 `±127` 单独处理（相反标记抵消为 `0`，其余情况标记优先）。6 号 HARQ 中 `new_data=True` 重建对应键、`new_data=False` 合并同一键、`clear_cache()` 清空软缓冲，当前不同 RV 使用不同缓存键、不跨 RV 自动合并（跨 RV 共用需另行约定）。

区分性基准样例：

| 输入与操作 | 预期输出 |
|---|---|
| `float32[-0.1, 0.1]`，范围 24 | `[-1, 1]` |
| `0x3dcccccc` / `0xbdcccccc`（`±0.1` 靠零侧邻值），范围 24 | `0` / `0` |
| `float32[-0.9, 0.9]`，范围 24 | `[-4, 4]` |
| BPSK `complex64(0.03535534+0j)`，噪声方差 `1` | LLR `+1`、硬比特 `0` |
| 依次合并 `100, 100, -100` | `20` |
| `+127` 与 `-120` 合并 | `+127` |
| `+127` 与 `-127` 合并 | `0` |

主线落地现状（`f17b935`）：2 号已通过 #58 同步更新公共 `quantize_llr()` 与 `DemodulationMapper.demodulate_soft()`（6 种调制共用），并通过 #62 恢复历史核心用例 ID 兼容；9 号已通过 #59 移除 `public_soft_demodulate` 的临时 QPSK 半整数修正。注意 9 号辅助参考函数 `quantize_reference_llr` 仍沿用 `* (120/24)` 与 `floor(|x| + 0.5)`，不得直接作为 D2 新规则金标；9 号上行 `16/64/256QAM` 仍走内部路径（范围 20 乘 6），高阶边界需另行对照。

### D3 · Gold 序列、扰码与特殊占位符边界（2、4、6、7、9 号 · [#50](https://github.com/Triwalt/srsran-cupy/issues/50)）

2、4、6、7、9 号五组已全部在 #50 确认职责划分与阶段边界（[#50 · 6 号](https://github.com/Triwalt/srsran-cupy/issues/50#issuecomment-7869422678)、[9 号](https://github.com/Triwalt/srsran-cupy/issues/50#issuecomment-7886178576)、[7 号](https://github.com/Triwalt/srsran-cupy/issues/50#issuecomment-7904047731)、[2 号](https://github.com/Triwalt/srsran-cupy/issues/50#issuecomment-7904677741)、[4 号](https://github.com/Triwalt/srsran-cupy/issues/50#issuecomment-7955830364)）：

- **4 号（公共 Gold 序列）**：维护公共 `sequences.gold_bits(c_init, length, offset=0)`。`0 <= c_init < 2**31`，预推进 `1600` 位后从偏移 `0` 起跳过 `offset` 位（`offset`、`length` 均为非负整数），输出逐位 `0/1` `uint8`（单种子 `[length]`，一维批次 `[B, length]`）。连续分段保持种子不变，下一段偏移等于上一段偏移加上一段长度。固定对照样例：`gold_bits(42, 32, offset=7)` 按数组顺序为 `00001011101001011111000101011010`（与偏移 `7` 和 `23` 各取 `16` 位依次拼接一致）。`gold_xor` 仅处理 `0/1`。
- **2 号（普通扰码、调制与软解扰）**：负责普通二进制 `0/1` 扰码、调制及 `int8` 软解扰（`-128` 钳位至 `-127` 后按 Gold 位翻转符号，保留 `±127` 固定标记），不解释短块 `254/255` 或 LDPC `filler=254`。融合 Gold 实现（`x1_init=1`、`x2_init=c_init & 0x7FFFFFFF`、`nc_skip=1600`，打包字节内 MSB 在前）在相同种子、偏移与长度下与 4 号公共 `gold_bits` 逐位对照。当前主线发送热路径为避免额外全数组扫描，对输入执行 `& 1` 按位掩码而非抛错，调用方须确保不直接送入特殊标记。
- **7 号与 9 号（短块 UCI 占位符）**：7 号 `short_block_encode()` 输出逐位 `uint8`：`1` bit 负载且 `Qm>1` 时产生 `y=254`（复制前一已扰码比特），`1` 或 `2` bit 负载且 `Qm>2` 时产生 `x=255`（固定发送 `1`），`3–11` bit 输出普通 `0/1`。占位符在 UCI 复用时保留，由 9 号在码字扰码阶段、星座映射前消费，不直接送入普通 XOR 或星座映射；接收端经 2 号普通软解扰后，由 9 号在解复用阶段结合对齐 Gold 序列完成 `x`/`y` 软信息修正，再交给短块检测（`short_block_detect()` 接收按原速率匹配顺序排列的完整 `int8` LLR，正值偏向 0）。据 9 号 #50 说明，`pusch_tx_offline` 尚未支持带 UCI 的发送，接收端 `1–11` bit 检测仍暂用 9 号内部实现。
- **6 号（LDPC filler）**：`filler=254` 与短块 `y=254` 含义独立，由 LDPC 编解码与速率匹配内部处理。`segment_tx()` 输出 `uint8` 并保留 `254`；`encode()` 接受 `0/1/254`，将 filler 当已知零编码并输出 `0/1`；`rate_match()` 按 `BG`、`Zc`、`nof_filler_bits` 推导位置跳过；`rate_dematch()` 在相同位置恢复为固定 `+127`；`decode()` 按上游规则将输入限幅到 `±64`，filler 数量仅限定有效信息位范围。顶层装配与兼容路径见 [RFC 0004](0004-channel-processors.md)。
