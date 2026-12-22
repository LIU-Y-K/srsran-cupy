# Group 2 信道调制解调与比特工具

对应 [Issue #4](https://github.com/Triwalt/srsran-cupy/issues/4)，参照 srsRAN Project `release_25_10` 的 `lib/phy/upper/channel_modulation/` 与 TS 38.211 第 5.1、5.2.1 节实现。

## 交付范围与公共接口

模块入口统一为 `from srsran_cupy.modulation import ...`，NumPy 与 CuPy 两端导入路径、函数签名和返回结构保持一致，调用方不需要传入 `xp` 或手动切换后端变体。

| 入口 | 输入 | 输出 |
|---|---|---|
| `ModulationMapper.modulate(bits, scheme)` 与 `modulate(...)` | 逐位 `uint8` 或 `BitBuffer` | `complex64[N]` |
| `ModulationMapper.modulate_ci8(bits, scheme)` 与 `modulate_ci8(...)` | 同上 | `int8[N, 2]` 与缩放系数 |
| `DemodulationMapper.demodulate_soft(symbols, noise_vars, scheme)` 与 `demodulate_soft(...)` | `complex64[N]`、`float32[N]` | `int8[N * Qm]` 软比特 |
| `DemodulationMapper.demodulate_hard(...)` 与 `demodulate_hard(...)` | 同上 | 逐位或打包的硬判决 |
| `EvmCalculator.calculate(soft_bits, symbols, scheme)` 与 `calculate_evm(...)` | 软比特与接收符号 | EVM 浮点数 |
| `Scrambler`、`Descrambler`、`GoldSequenceGenerator` 与 `gold_sequence`、`scramble_bits`、`scramble_packed`、`descramble_soft`、`descramble_bits`、`descramble_packed` | 比特、软比特或 `BitBuffer`，`c_init` 与偏移 | 同长度结果 |
| `bit_pack`、`bit_unpack`、`bits_to_uint`、`uint_to_bits`、`copy_offset`、`BitBuffer` | 逐位或打包字节 | 打包时 MSB 在前 |
| `quantize_llr`、`hard_decision`、`llr_sum` 等 | `int8` LLR | srsRAN `log_likelihood_ratio` 语义 |

调制方式通过 `ModulationScheme` 枚举提供 `PI_2_BPSK`、`BPSK`、`QPSK`、`QAM16`、`QAM64` 与 `QAM256`，`ModulationScheme.from_name` 同时接受 `16QAM` 与 `QAM16` 两种写法，便于与 6 号和 9 号模块衔接。

## LLR 量化与舍入规则

公共 `quantize_llr` 与 `DemodulationMapper.demodulate_soft`（全部 6 种调制方式共用同一套量化逻辑）均遵循 RFC 0001-D2（[Issue #49](https://github.com/Triwalt/srsran-cupy/issues/49)）并与 `release_25_10` C++ 标量 `log_likelihood_ratio::quantize` 逐项一致。

1. 公共 LLR 类型为 `int8`，正值偏向比特 0，负值偏向比特 1，有限值范围为 `[-120, 120]`，固定标记 `±127` 单独处理。
2. BPSK、pi/2-BPSK 与 QPSK 使用 `range_limit = 24.0`，16QAM、64QAM 与 256QAM 使用 `range_limit = 20.0`。
3. 量化运算顺序在 `float32` 下先裁剪到 `[-range_limit, range_limit]`，再先执行 `clipped / range_limit`，随后乘以 `120.0f`（而非预先合并系数再相乘），最后就近取整，恰为半整数时向远离零方向舍入。
4. GPU 端 `quantize_llr_device` 使用 `__fmul_rn(__fdiv_rn(clipped, range_limit), llr_max_f)` 与 `roundf`；NumPy 及通用 `xp` 端通过拆分绝对值的整数与小数部分判断 `(abs(scaled) - floor(abs(scaled))) >= 0.5f`，避免 `0x3effffff` 加 `0.5f` 在 `float32` 下发生二次舍入误判。
5. `NaN` 量化为 `0`，噪声方差为 0、负数、无穷或 `NaN` 时该符号软比特全部输出 `0`。硬判决中零 LLR 判为 `1`。`llr_sum` 按两两相加立即饱和到 `[-120, 120]`，且满足 `+127` 与 `-120` 得 `+127`、`+127` 与 `-127` 得 `0`。解扰时 `-128` 先按 `-127` 处理以避免取反溢出。

## 后端实现与内存边界

1. CuPy 端将星座调制（`modulate` 与 `modulate_ci8`，含逐位 `uint8` 与打包 `BitBuffer` 入口）、软解调 6 个独立 CUDA 核、Gold 序列 2 的幂跳表并行核以及外部序列异或与符号翻转核均编译为惰性 `cupy.RawModule`，源码采用纯标准 CUDA C，不包含外部头文件与隐式数学宏，仅在 `backend.GPU` 为真时导入 `cupy`。其中调制单核按每符号单线程在寄存器内完成比特打包索引、`pi/2-BPSK` 奇偶相位选择与常量表查表写入，将原先多核派发合并为单次内核发射，非连续输入在入核前统一经 `xp.ascontiguousarray` 归一化。
2. Gold 核固定为每线程 32 位与 31 位移位寄存器，`GoldSequenceGenerator` 在两端构造时均拒绝 `bits_per_thread != 32`、`register_bits != 31` 以及超出 `[1, 63]` 的 `max_jump_pow2`。
3. NumPy 端软解调严格按 CUDA 核的 `float32` 运算顺序实现，分段线性乘加保持一次舍入，与 GPU 端逐位一致。NumPy 端 Gold 序列直接调用 4 号公共 `sequences.gold_bits`，与 4 号公共序列在 `c_init` 31 位掩码、`nc_skip = 1600`、任意非负 `offset` 与 MSB 打包位序上逐位对齐。
4. 遵循 RFC 0001 Q4 内存与生命周期契约，本模块不保留跨调用可变输出工作区，也不调用 `free_all_blocks()` 清空全局内存池。只读常量表、已编译内核句柄与模块级便捷入口（`modulate`、`modulate_ci8`、`demodulate_soft`、`demodulate_hard`、`calculate_evm`、`gold_sequence`、`scramble_bits`、`scramble_packed`、`descramble_soft`、`descramble_bits`、`descramble_packed`）的默认无状态实例按 `(device, stream, spec)` 做有界 LRU 复用（CuPy 端区分每线程默认流 `ptds` 线程标识，NumPy 端键为 `("cpu", 0, 0)`，单表容量上限 16 项，溢出时淘汰最旧项），避免重复构造 Gold 跳表与常量表上传，同时防止临时流无限增长。
5. 只读常量表体积极小，`ModulationMapper` 持有 6 种调制的 `cf_table` 与 `ci8_table`（单槽 3460 B），`DemodulationMapper` 在 GPU 与主机端各持有 QAM64（160 B）与 QAM256（448 B）分段表（单槽 608 B），`GoldSequenceGenerator` 在 GPU 端持有跳表（默认单槽 5952 B，最大配置 15624 B）。即便全部 16 个槽位占满，常驻只读显存占用也低于 0.2 MiB，远低于 Q4 预算上限，且跨设备与跨流严格隔离。
6. `modulate`、`modulate_ci8`、`demodulate_soft`、`demodulate_hard`、`GoldSequenceGenerator`、`Scrambler`、`Descrambler`、`quantize_llr`、`llr_sum` 与 `BitBuffer.to_packed_aligned()` 每次调用均返回新分配数组或副本，`get_constellation` 也返回副本，输出生命周期独立。共享底层数组或原地改写边界仅限于 `BitBuffer.slice`（共享 `self.data`）、`BitBuffer.from_bytes`（直接包装 1D `uint8` 数组）以及原地写入的 `copy_offset` 与 `BitBuffer.insert`。

## 扰码与占位符契约边界

遵循 RFC 0001-D3（[Issue #50](https://github.com/Triwalt/srsran-cupy/issues/50)），普通扰码与调制入口仅按协议语义接收 `0` 和 `1` 比特，不解释短块 UCI 占位值 `x = 255`、`y = 254` 或 LDPC 填充位 `254`。上述特殊占位符的发端替换与收端软信息修正由 9 号处理器与信道编码链路在进入本模块前或离开本模块后完成。当前 `Scrambler.scramble_bits`、`GoldSequenceGenerator.apply_xor_unpacked` 与 `ModulationMapper` 在热路径采用 `& 1` 掩码而未引入额外的设备同步校验，调用方需保证输入为合法 `0`/`1` 比特。

## 测试与官方向量

`tests/vectors/modulation/` 保存 `release_25_10` 外层归档中的 `modulation_mapper_test_data.tar.gz` 与 `demodulation_mapper_test_data.tar.gz` 原件，以及同版本的参数头和 C++ 测试源，来源与 SHA-256 见 [旁表](../../tests/vectors/modulation.json)。测试在会话临时目录中解出 68 个数据文件。

1. 10 组调制向量与 12 组软、硬解调向量要求逐位一致，软比特与硬比特差异数均为 0。
2. 异常边界覆盖无穷、`NaN`、零符号以及非法噪声方差，在全部 6 种调制下逐一执行。
3. 独立参考覆盖 TS 38.211 Gold 递推、pi/2-BPSK 解析公式、MSB 打包参考、LLR 加法饱和规则，以及基于精确十进制半整数远离零舍入的 720 项 `float32` 直接量化与符号级解调边界回归（含 `0x3effffff` 二次舍入边界与 `range_limit` 24 与 20 双档）。
4. `test_public.py` 验证扰码与 `sequences.gold_bits` 一致、输出留在当前后端、LLR 有限范围、长序列缓冲复用覆写，以及 GPU 核与 NumPy 参考逐位一致。其中 `test_llr_quantization_rounds_half_away_from_zero` 与历史用例名 `test_llr_quantization_rounds_half_to_even_pending_issue1_q3` 同时保留在双端核心清单（NumPy 1683 项、CuPy 1692 项）中，后者仅为满足 Orin 宿主机历史核心 ID 单调递增校验兼容而保留，断言同样严格执行 RFC 0001-D2 的 `float32` 先除后乘与半整数远离零规则，并针对 `range_limit` 24 与 20 双档的独立正负半整数、相邻 `float32` 边界及 QPSK 与 16QAM 符号级输出做独立回归。

```bash
SRSRAN_CUPY_BACKEND=numpy python -B -m pytest -q -ra -m "not gpu" tests/modulation
SRSRAN_CUPY_BACKEND=cupy python -B -m pytest -q -ra -m "not cpu" tests/modulation
python -B tools/run_tests.py --modules group2 --backend both --no-bench
```

## 性能基准与复现命令

2 号模块已接入统一基准入口 `bench/modulation/cases.py`，由 `tools/modules.json` 注册 `operations = 30`，所有输入均在主机端固定随机种子确定性生成并按主输入数组计算 `input_sha256` 进行双端配对，每项在计时前执行闭环或自逆校验，所有基准算子返回当前后端驻留的 `xp.ndarray`。

1. 计时口径中，EVM 基准通过 `EvmCalculator.calculate` 计算 Python 浮点标量后再封装为长度为 1 的后端 `float32` 数组，因此在 CuPy 端包含标量主机回读与单元素重新上传开销。
2. 指纹与校验分工中，框架记录的 `input_sha256` 仅覆盖每个操作声明的主输入数组（例如 `demodulate_soft` 与 `evm` 对应的 `rx_symbols`），而全部参与计算的输入数组（含 `noise_vars` 与 `soft_bits` 等辅助张量）均在计时前由固定种子确定性构造并完成形状、类型、设备与闭环数值校验，双端一致性同步由基准自测覆盖。

| 算子类别 | 覆盖配置 | 规模 | 计时项数 |
|---|---|---|---:|
| `modulate` 与 `demodulate_soft` | `pi/2-BPSK`、`QPSK`、`16QAM`、`64QAM`、`256QAM` | `N=2880`（24 RB 小槽）、`N=27648`（192 RB 满槽） | 20 |
| `scramble_bits` 与 `descramble_soft` | PDSCH Gold 序列融合异或与软比特符号翻转 | `L=2880`、`L=16384` | 4 |
| `bit_pack` 与 `bit_unpack` | MSB 位序打包与解包 | `L=11520`、`L=165888` | 4 |
| `evm` | 软判决重调与误差矢量幅度计算 | `64QAM N=2880`、`256QAM N=27648` | 2 |

```bash
python -B tools/run_tests.py --check-registry --backend numpy
python -B tools/run_tests.py --check-registry --backend cupy
python -B tools/run_tests.py --modules group2 --backend numpy --warmup 5 --repeats 20
python -B tools/run_tests.py --modules group2 --backend both --warmup 5 --repeats 20
python -I -B bench/verify.py --cpu-only --output artifacts/ci-cpu-results
```

## 注册状态与后续事项

本模块已按 RFC 0002 版本 2 正式注册于 `tools/modules.json`（`group2`），配套维护 `tools/adapters/modulation.py`、`tools/coverage/modulation-{numpy,cupy}.json` 与 `bench/modulation/cases.py`，并接入 `tests/integration/test_modulation_link.py` 与 `tests/integration/test_siso_public.py` 跨组联调。新增的 `tests/modulation/test_bench_cases.py` 按版本 2 作为增量测试自动纳入双端收集与执行，未改动既有核心覆盖清单。Jetson Orin NX 8GB 实机性能耗时与加速比结论待 Orin 实机复测。
