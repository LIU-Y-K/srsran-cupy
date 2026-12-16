# Group 2：信道调制解调、扰码与比特工具 (`modulation`)

对应 [Issue #4](https://github.com/Triwalt/srsran-cupy/issues/4)，参照 srsRAN Project `release_25_10` 的 `lib/phy/upper/channel_modulation/` 与 TS 38.211 第 5.1、5.2.1 节。

## 1. 交付范围与公共接口

入口统一为 `from srsran_cupy.modulation import ...`，两端导入路径、签名和返回结构相同，调用方不需要传入 `xp` 或选择 CPU、GPU 变体。

| 入口 | 输入 | 输出 |
|---|---|---|
| `ModulationMapper.modulate(bits, scheme)` | 逐位 `uint8` 或 `BitBuffer` | `complex64[N]` |
| `ModulationMapper.modulate_ci8(bits, scheme)` | 同上 | `int8[N, 2]` 与缩放系数 |
| `DemodulationMapper.demodulate_soft(symbols, noise_vars, scheme)` | `complex64[N]`、`float32[N]` | `int8[N * Qm]` 软比特 |
| `DemodulationMapper.demodulate_hard(...)` | 同上 | 逐位或打包的硬判决 |
| `EvmCalculator.calculate(soft_bits, symbols, scheme)` | 软比特与接收符号 | EVM 浮点数 |
| `Scrambler`、`Descrambler`、`GoldSequenceGenerator` | 比特、软比特或 `BitBuffer`，`c_init` 与偏移 | 同长度结果 |
| `bit_pack`、`bit_unpack`、`bits_to_uint`、`uint_to_bits`、`copy_offset`、`BitBuffer` | 逐位或打包字节 | 打包时 MSB 在前 |
| `quantize_llr`、`hard_decision`、`llr_sum` 等 | `int8` LLR | srsRAN `log_likelihood_ratio` 语义 |

调制方式为 `ModulationScheme` 的 `PI_2_BPSK`、`BPSK`、`QPSK`、`QAM16`、`QAM64`、`QAM256`，`ModulationScheme.from_name` 同时接受 `16QAM` 和 `QAM16` 两种写法，便于与 6、9 号的命名衔接。

软比特遵循 RFC 0001：`int8`，正值偏向比特 0，有限值范围为 `[-120, 120]`。BPSK、pi/2-BPSK 与 QPSK 以 24 映射到 120，16QAM 及以上以 20 映射到 120，就近取整后饱和。恰好落在半整数上的值目前**向偶数舍入**（`rint` 与 `rintf`），srsRAN 标量 `quantize` 和 9 号参考实现则向远离 0 的方向舍入，见第 4 节。噪声方差为 0、负数、无穷或 NaN 时，该符号的软比特全部输出 0。解扰时 `-128` 先按 `-127` 处理，避免取反溢出。

## 2. 后端实现

- CuPy 端保留原交付的 CUDA 核：软解调每种调制一个核，Gold 序列按 2 的幂跳表并行生成，扰码与软解扰在同一个核中完成。核在首次调用时编译，CuPy 只在 `backend.GPU` 为真时导入。
- Gold 核按每线程 32 位、31 位移位寄存器写死，`GoldSequenceGenerator` 在两端构造时都拒绝 `bits_per_thread != 32`、`register_bits != 31` 以及超出 `[1, 63]` 的 `max_jump_pow2`。
- NumPy 端的软解调按 CUDA 核的 float32 运算顺序逐步实现，分段线性的乘加按一次舍入处理，与 GPU 端结果逐位一致。Gold 序列直接调用 4 号公共的 `sequences.gold_bits`，扰码结果因此与公共序列逐位相同。
- 调制、比特工具、LLR 工具和 EVM 两端共用同一份 `xp` 代码。
- 结果留在当前后端，模块不清空公共内存池。

## 3. 测试与向量

`tests/vectors/modulation/` 保存 `release_25_10` 外层归档中的 `modulation_mapper_test_data.tar.gz` 与 `demodulation_mapper_test_data.tar.gz` 原件，以及同版本的参数头和 C++ 测试源，来源与 SHA-256 见 [旁表](../../tests/vectors/modulation.json)。测试在会话临时目录中解出 68 个数据文件。

- 10 组调制向量与 12 组软、硬解调向量要求逐位一致，软比特差异数必须为 0。
- 原交付的异常边界测试：无穷、NaN 符号和非法噪声方差，在 6 种调制下逐一执行。
- 独立参考：TS 38.211 Gold 递推、pi/2-BPSK 公式、MSB 打包参考、LLR 加法规则逐项对照。
- 无噪声闭环与 AWGN 闭环，QPSK 误码率与理论 erfc 曲线对照。
- `test_public.py`：扰码与 `sequences.gold_bits` 一致、输出留在当前后端、LLR 有限范围，以及仅在 GPU 上运行的 CUDA 核与 NumPy 实现逐位比对。

```bash
SRSRAN_CUPY_BACKEND=numpy python -B -m pytest -q -ra -m "not gpu" tests/modulation
SRSRAN_CUPY_BACKEND=cupy python -B -m pytest -q -ra -m "not cpu" tests/modulation
```

## 4. 后续事项

- LLR 量化尺度与 6 号速率恢复输入的衔接，按 Issue #1 Q3 与 6 号共同确认后再定稿。
- 半整数舍入规则待 Issue #1 Q3 一并确定。两个联调输入记录在 `test_llr_quantization_rounds_half_to_even_pending_issue1_q3`：`float32[-0.1, 0.1]` 在范围 24 下，本模块得到 `[0, 0]`，同版 C++ 得到 `[-1, 1]`；BPSK 符号 `0.03535534`、噪声方差 1，本模块得到 LLR 0、硬判决 1，同版 C++ 得到 LLR +1、硬判决 0。规则改定后同步修改实现与该用例。
- 短块占位值 254、255 与 LDPC 填充位 254 目前不经过本模块的扰码入口，联调时由 9 号按链路顺序处理，需要时再补充约定。
- 目前以 `pytest_only` 接入，统一框架的注册项、Orin 实机回归和性能数据待合入后补充。
