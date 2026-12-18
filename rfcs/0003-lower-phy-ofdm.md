# RFC 0003: 底层 OFDM 调制与解调规范（3 号模块）

- 状态：**已接受**（2026-12-16 定稿，2026-12-18 补录，限 OFDM 模块级契约与验收范围）
- 起草人：Triwalt（3 号）
- 受影响模块：1 号（统一入口）、3 号（本模块）、4 号（参考信号映射）、5 号（信道估计输入网格）、8 号（预编码输出网格）、9 号（PDSCH/PUSCH 链路装配）
- 原列评审范围为 1、4、5、8、9 号。本次由 1 号签收。
- 创建日期：2026-12-15

## 1. 动机

OFDM 调制与解调处于物理层最底端（对应 srsRAN `phy/lower/modulation`），连接频域资源网格与时域基带采样。子载波排列顺序、循环前缀（CP）精确长度、半子帧边界加长符号、载波相位补偿符号方向、以及解调窗提前偏移（`window_offset`）只要有一处偏差，就会导致后续信道估计、均衡与译码全部失效。

本 RFC 明确 3 号模块的数学定义、API 契约、性能边界与验收判据，同时作为其余模块撰写规范文档的样板。

## 2. 规定

### 2.1 对外接口与维度约定

模块路径：`srsran_cupy.lower_phy`（导出 `NORMAL`, `EXTENDED`, `cp_length`, `OfdmModulator`, `OfdmDemodulator`, `xp`, `GPU`, `to_host`）。

跨模块单时隙使用 `modulate_grid(modulator, grid, slot_idx=0)` 和 `demodulate_grid(demodulator, samples, slot_idx=0)`，保留端口轴。见 [模块说明](../docs/modules/lower_phy.md)。

1. **单时隙单端口接口**（兼容基线与上游逐时隙调用）：
   - `OfdmModulator.modulate_slot(grid, slot_idx)`：
     - 输入 `grid`：形状 `[nsymb, nsubc]`，连续 `complex64`（可接受主机或设备数组），子载波下标 `0` 为最低频率；
     - 输出：一维设备数组 `[slot_samples]`，`complex64`。
   - `OfdmDemodulator.demodulate_slot(samples, slot_idx)`：
     - 输入 `samples`：一维 `complex64`，长度必须严格等于 `get_slot_size(slot_idx)`；
     - 输出：二维设备数组 `[nsymb, nsubc]`，`complex64`。
2. **多时隙多端口批处理接口**（面向高吞吐与 MIMO 链路）：
   - `OfdmModulator.modulate_batch(grid, slot_idx=0)`：
     - 输入 `grid`：形状 `[nof_slots, nof_ports, nsymb, nsubc]`；
     - 输出：形状 `[nof_ports, sum(get_slot_size(s))]`，相邻时隙无缝拼接，跨子帧边界自动重置 CP 加长位置与相位起点。
   - `OfdmDemodulator.demodulate_batch(samples, slots, slot_idx=0)`：
     - 输入 `samples`：形状 `[nof_ports, total_samples]`；
     - 输出：形状 `[slots, nof_ports, nsymb, nsubc]`。
3. **动态配置与资源所有权**：
   - 切换中心频率调用 `set_center_frequency(center_freq_hz)`，触发相位表重建；其他结构参数变更应新建实例。
   - 返回数组均为独立连续 `complex64` 设备数组，调用方修改返回值不会污染模块内部工作区缓存。
   - 可选 `capture_slot(slot_idx)` 提供固定形状单时隙 CUDA Graph 捕获与重放，因收益依赖平台且需额外显存，默认关闭。

### 2.2 数学与协议定义（TS 38.211）

1. **循环前缀长度**（TS 38.211 §5.3）：
   - 普通 CP（`NORMAL`，每时隙 14 符号）：基础单位 `144 >> mu`，每个 1 ms 子帧内第 `0` 与第 `7 * 2^mu` 个符号额外增加 `16` 单位；
   - 扩展 CP（`EXTENDED`，仅 `mu=2`，每时隙 12 符号）：每符号 `512 >> mu` 单位；
   - 样本数换算：`(units * dft_size * 2^mu) // 2048`，要求采样率可整除标准 CP 长度。
2. **频域资源网格与 DFT Bin 映射**：
   - 有效子载波数 `nsubc = 12 * bw_rb`，满足 `nsubc < dft_size <= 65536`；
   - 负频半区 `grid[..., :nsubc//2]` 映射到 DFT bin `[dft_size - nsubc//2 .. dft_size - 1]`；
   - 正频半区 `grid[..., nsubc//2:]` 映射到 DFT bin `[0 .. nsubc//2 - 1]`；其余保护带 bin 补零。
3. **载波相位补偿**（TS 38.211 §5.4）：
   - 令 $t_l$ 为子帧起点到第 $l$ 个符号**去掉 CP 后有效体起点**的累计时间（秒）：
     - 调制（TX）：乘以 $\exp(-j 2\pi f_0 t_l)$；
     - 解调（RX）：乘以 $\exp(+j 2\pi f_0 t_l)$。
4. **缩放与解调窗口提前偏移**：
   - 调制执行**不归一化**的 IDFT，乘以 `scale` 与 TX 相位系数后拼接 CP；
   - 解调以 `cp_len - window_offset` 为起点截取长度为 `dft_size` 的符号窗执行 DFT，乘以 `scale`、RX 相位系数及频域相移 $\exp(+j 2\pi \cdot \text{window\_offset} \cdot k / N_{\text{DFT}})$ 后提取 RE。

### 2.3 GPU 实现与缓存策略

- 核心计算采用 `cupy.RawKernel` 融合映射/清零与相位/缩放/CP 拼接，配合可复用的 `cufft` Plan 与按 `(device, stream, shape)` 区分的轻量缓存（最多保留 4 组形状），避免热路径反复向 GPU 上传索引表与相位表，也避免逐符号零碎拷贝。
- 所有功能均保留等价的纯 NumPy 实现，确保 `SRSRAN_CUPY_BACKEND=numpy` 与 GPU 数值一致。

## 3. 对照 srsRAN

- 对应上游 `lib/phy/lower/modulation/ofdm_modulator_impl.*` 与 `ofdm_demodulator_impl.*`。
- **已知接口差异**：
  1. srsRAN 资源网格以 `cbf16_t` 存储，本模块内部与对外接口统一采用 `complex64`；比对官方向量时由测试脚本对输入网格显式执行 `cbf16` round-to-nearest-even 量化，不采用事后缩放或拟合。
  2. srsRAN 使用输出 span 原地写入，本模块改为返回独立设备数组，并新增多时隙多端口批处理接口以发挥 GPU 并行度。

## 4. 验收

详见 [`docs/ofdm.md`](../docs/ofdm.md) 与一键验收入口 `bench/verify.py`：

1. **官方向量回归**（`tests/lower_phy/test_ofdm_vectors.py`）：
   - 调制 25 组 + 解调 25 组（覆盖 $\mu \in \{0,1,2,3\}$、RB $\in \{12,24,48,96,192\}$、$N_{\text{DFT}} \in \{256 \dots 4096\}$、Normal/Extended CP、多种 `slot_idx` 与 `window_offset`）；
   - 严格校验样本长度、CP 长度、RE 唯一性与坐标边界，误差严格小于 $\max(\text{peak}/4096, \text{floor})$（调制 floor=$10^{-6}$，解调 floor=$10^{-5}$）；
   - 原版记录：CuPy 与 NumPy 均 **50/50 PASS**。
2. **独立数学参考单测**（`tests/lower_phy/test_ofdm.py`）：
   - 直接按 DFT/IDFT 求和公式构造参考（不调用任何 FFT 库），覆盖 DC 与边缘子载波、随机 CP 样本与提前窗、非零中心频率、负缩放、30 组随机回环、跨子帧变长多端口、错误输入校验、显存所有权与热路径零主机上传检查；
   - 原版记录：GPU 12/12 PASS，CPU 10/10 PASS（2 项 GPU 专用跳过）。
3. **性能实测记录**：
   - 桌面 RTX 3050 实测 v2 (`9b495c0`) 较 v1 (`d0fd0c7`) 加速 **6.91×–17.71×**（4096 点调制 0.296 ms、解调 0.332 ms）；
   - Jetson Orin NX 8GB（15 W 模式）原版 v2 三方结果已归档，见 [OFDM 历史结果](../docs/ofdm.md)。

## 5. 备选方案

- **维持逐符号切片拷贝 + 每次调用上传查找表（v1 `d0fd0c7` 做法）**：在 Orin 15 W 下仅 4096 解调每次就重复上传 896 KiB 且调制产生 28 次零碎拷贝，中位耗时 0.87–2.40 ms，慢于原生 C++，已淘汰。
- **默认强制开启 CUDA Graph**：在桌面实测中收益不稳定且限制固定形状、额外占用缓冲区，改为保留可选接口、默认关闭。

## 6. 签收范围与证据

2026-12-16，1 号在 #25 中[确认范围](https://github.com/Triwalt/srsran-cupy/pull/25#issuecomment-7771345867)，随后在对 `5aa7fd6` 的[正式评审](https://github.com/Triwalt/srsran-cupy/pull/25#pullrequestreview-6372304332)中同意 OFDM 模块级契约及验收范围定稿。[合入提交 `6a3d6bb`](https://github.com/Triwalt/srsran-cupy/commit/6a3d6bb1ca84a588e9fb7edd38dca34762df7022)保留了受审原文。接口兼容问题继续在 [#5](https://github.com/Triwalt/srsran-cupy/issues/5) 跟进。

签收覆盖上述数学定义和模块验收判据。跨模块单时隙接口保留端口轴 `[P,S,K] ↔ [P,T]`，批量网格 `[B,P,S,K]` 的波形按时隙沿时间轴拼接，原单端口入口保持兼容。发端使用未归一化 IDFT，无噪声回环只在接收端补一次 `1/N`。OFDM 返回数组独立于内部复用工作区。

真实处理器装配、整链正确性、信道损伤、性能与 RF 实机验证均需另行验收。

- [端口测试](../tests/lower_phy/test_public.py)检查单、双端口轴与旧 API 的逐端口输出；[导频回环](../tests/integration/test_dmrs_ofdm.py)检查 4 → 3 的坐标和值；[预编码回环](../tests/integration/test_precoding_layout.py)检查 8 → 3 的复权重和端口布局。
- [9 号 OfflineSlot](../src/srsran_cupy/channel_processors/offline.py) 在批量入口添加时隙轴，接收端只补一次 `1/N`。`tx_grid` 引用调用者输入，不能当作 OFDM 新分配的结果。
- [Orin 回归 `0b1aa3f`](https://github.com/Triwalt/srsran-cupy/actions/runs/49760959333) 的 `group3` 为 NumPy 14/14、CuPy 16/16；这是测试项计数，包含两项向量入口，不能再叠加 50 组内部向量。
- 真实 5 号估计/均衡接入、全公共链路和整链时限留给 [RFC 0005](0005-public-chain-acceptance.md)。传输块能否恢复不能仅凭 OFDM 回环判定。
