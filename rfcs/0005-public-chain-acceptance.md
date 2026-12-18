# RFC 0005 全公共模块端到端集成与验收

草案 · Triwalt（3 号） · 2026-12-16 · 1–9 号评审 · [集中讨论 #24](https://github.com/Triwalt/srsran-cupy/issues/24)

**要回答的问题：** 一份新的传输块能否经过指定公共模块，在接收端逐比特恢复？分别记录模块入库、公共路径接通、Orin 正确性和资源验收。任何一项通过都不自动推出下一项。

## 1. 基线与边界

以 `5d279b5` 的 [注册清单](../tools/modules.json) 和 [集成测试](../tests/integration/) 为起点。1 号负责框架，3、4、6、7、8、9 号已正式注册，2、5 号随全仓 pytest 执行。注册状态不是链路调用证明。

9 号现有离线对端使用 3 号 OFDM，已有公共 Gold、CRC 生成桥接及短 UCI 对照。现有人工对齐的单层 QPSK 跨向用例保留，但 PDSCH 与 PUSCH 不是天然互为收发对端。本轮不把跨向高阶 QAM、真实射频或整栈实时性当成通过条件。

## 2. 提议的最小交付

| 阶段 | 牵头与参与 | 要交付的证据 |
|---|---|---|
| A 接口 | 1 号协调，2/4/5/6/7/8/9 号确认 | [RFC 0001](0001-common-interface.md) D1–D3 的反例、预期输出与双端实测；对仍有差异的输入单独列项 |
| B 同向 SISO | 9 号装配，1 号集成，各组提供公共入口 | 下行 `pdsch_tx → OFDM → pdsch_rx_offline`、上行 `pusch_tx_offline → OFDM → pusch_rx` 两条独立链；不借用参考输出构造接收输入 |
| C 两层联调 | 5/8 号，9 号核对功率 | 先测已知等效信道下的真实 ZF，再测基于 DMRS 的信道估计；两项分报，不能用真值代替估计器 |
| D 板端验收 | 1 号安排，3 号复核波形边界 | 同一 SHA 下的 [正确性记录](0002-ci-and-hardware-verification.md)、阶段重读与整链资源报告。每项标明已测、失败、未测 |

### B：先证明实际走了公共路径

建议从普通 CP、单层单端口、QPSK、单位信道、不叠加噪声、无 UCI 起步。下表摘自 `5d279b5` 的 [9 号现有闭环](../tests/channel_processors/verify.py)配置，待 9 号确认。两行是独立的同向测试，不将两者直接串联。

| 方向与用例（从 0 编号） | 网格 / 分配（RB） | 时隙 / DMRS 符号 | TB | 保留条件 |
|---|---|---|---:|---|
| `pdsch` 1 | 26 / 2 | 10 / 2 | 336 bit | 保留原预留 RE、显式单位权重及 PRB0 参考点 |
| `pusch` 0 | 270 / 12 | 6 / 2 | 1,032 bit | 接收端口 0、DC 位置 3068、CRB0 参考点 |

以原始配置为准，额外记录符号分配、导频功率、扰码种子、RV 和配置指纹。载荷使用新的固定种子，并增加同配置不同载荷的检查。

- 1 号维护 `tests/integration/` 下的集成入口；9 号给出每个方向的调用清单。按适用阶段列明：7 号 CRC，6 号分段、LDPC 与速率匹配，2 号扰码与调制解调，4 号序列与导频，8 号层映射与预编码，3 号 OFDM，5 号估计与均衡。1 号是调度方，不是额外的信号处理步骤。
- 测试在实际调用位置记录委托次数或使用可注入的委托对象，兼容实现替换为一旦执行即报错的哨兵。每个必需阶段必须被调用，其输出必须供下游使用；断开其中一项时测试应失败。不得只断言能够导入、同名或返回值相似。确实不适用的步骤在固定配置中事先标明，不能运行后补豁免。
- 逐段检查后端、形状、dtype、位序、长度、RE 顺序与端口功率。整数逐元素相同，浮点沿用各模块原有判据，不拟合增益。最终同时要求 TB 原始有效位完全恢复、CRC 通过。加入错误 RNTI 或受控比特翻转作为负例。旧路径可继续用于兼容回归，但必须单独报告。

### C：5/8 号接口最小示例（提案，非已合入测试）

当前 `run_2x2_joint_chain` 默认用 8 号内置参考。直接传入 5 号 `equalize` 会因 `noise_var_est` 等参数不匹配而失败。以下示例仅适用于 5 号当前固定的 cbf16 输入路径。使用 Python 3.10，在仓库根目录分别设 `PYTHONPATH=src`、`SRSRAN_CUPY_BACKEND=numpy` 或 `cupy` 后执行：

```python
import numpy as np
from srsran_cupy import channel_estimation as ce, precoding as pc
from srsran_cupy.common.backend import xp, to_host


def bridge(rx, h, *, noise_var_est, tx_scaling, quantize_inputs_cbf16):
    if not quantize_inputs_cbf16:
        raise ValueError('this example requires the cbf16 path')
    symbols, noise = ce.equalize(rx, h.transpose(0, 2, 1), noise_var=noise_var_est,
                                algorithm='ZF', tx_scaling=tx_scaling)
    return symbols.T.reshape(-1), noise.T.reshape(-1)


rng = np.random.default_rng(20261216)
word = xp.asarray(rng.choice(np.array([1+1j, -1+1j, 1-1j, -1-1j], np.complex64), 480))
weights = pc.PrecodingWeightMatrix(2, 2, [[0.5, 0.25j], [0.125, -0.5]])
channel = xp.asarray([[0.85+0.25j, -0.40+0.55j], [0.30-0.50j, 0.90+0.15j]], dtype=xp.complex64)
r = pc.run_2x2_joint_chain([word], weights, channel, noise_variance=0.0,
                           quantize_cbf16=True, equalizer_fn=bridge)
assert r['max_mse'] < 1e-3
x, y = to_host(word), to_host(r['recovered_codewords'][0])
np.testing.assert_array_equal(np.sign(x.real), np.sign(y.real))
np.testing.assert_array_equal(np.sign(x.imag), np.sign(y.imag))
```

示例采用每层 240 个 RE、非对称复权重、已知信道。无注入噪声时验证函数给均衡器正的方差下限。正式测试还应以独立参考核对逐层等效噪声、增加逐 RE 变化的信道和有噪声用例，并在支持范围内增加非方阵用例。9 号尚不支持的配置不能宣称已联通。

### C：如何区分信道估计误差和均衡误差

按 [1 号评审意见](https://github.com/Triwalt/srsran-cupy/pull/25#issuecomment-7771345867)，分别报告已知信道、DMRS 估计、逐 RE 变化或加噪、9 号实际装配四种场景。双层四发两收 ZF 等配置中，病态等效信道会放大估计误差，单看最终符号偏差无法判断哪个阶段出了问题。

对每个有效 RE 保留同一接收向量 $y$、真实等效信道 $H$、估计器输出 $\hat H$、均衡器实际输入 $H_q,y_q$（含既定量化）和发送符号 $x$。设 $F$ 为受测均衡器，$R$ 为同算法、同缩放、同噪声约定的独立双精度参考。各阶段独立判定：

| 检查 | 对照方式 | 失败时优先定位 |
|---|---|---|
| 信道估计 | 比较 $\hat H$ 与 $H$，同一端口、层和 RE；导频与插值位置分报 | 导频功率、权重方向、插值 |
| 同输入求解 | 比较 $F(H_q,y_q)$ 与 $R(H_q,y_q)$，同时核对逐层等效噪声；参考端不可换成理想信道 | 均衡计算、量化位置、输出交织 |
| 误差传播 | 固定 $y$，比较 $R(\hat H,y)$ 与 $R(H,y)$；另列 $R(H_q,y_q)$ 与 $R(\hat H,y)$ 的量化影响 | 估计偏差的放大与量化损失 |
| 端到端 | 比较实际输出与 $x$，记录最差 RE、误码数及适用的 TB/CRC；加噪时另列理想信道参考自身误差 | 整链表现；不得用求解通过代替恢复通过 |

- 在看结果之前固定用例、误差度量、阈值、秩判定和无效输入预期。保留原固定误差线的超限数与最坏值；上游向量和模块门限不变。若引入与条件数相关的传播界，另附推导、正常/病态/秩亏反例和判据自身测试，评审前只作诊断，不得事后调阈值或删除困难样本。
- 已知信道回调示例只验证第一种场景。1 号报告的八种拓扑和六种调制闭环属于独立开发版本，待后续 PR 给出提交与测试入口，再登记为主线证据。

## 3. 验收与报告

- **PR**：保留原向量与既有断言。新增跨模块用例使用 `integration` 标记，纳入现有全仓 pytest，并同步更新相关清单。记录实际用例 ID；目标用例必须被选中、零跳过。用例数不与注册报告重复相加。
- **合入后**：按新 SHA 复跑 Orin 双端。未启用或未产出有效摘要即待查，不当作通过。9 号 `--check-stages` 专项仍独立执行，见 [工具说明](../tools/README.md)；阶段重读不能证明调用了全部公共实现。
- **正式验收**：另记同一配置和输入的 SHA-256、预热与重复数、同步点、是否包含传输、功耗模式、时延中位数/P95/P99、超期数及总样本、进程常驻内存和测量方法。CuPy 池、进程与整机占用分列；2 GB 是常驻目标，不是池快照的结论。未覆盖的原生 C++ 项写未测，不外推性能。

## 4. 待决定

请在 #24 确认两条同向链的冻结配置、公共调用清单及例外、适配器归属、板端资源度量口径。接口争议在 #1 解决，处理器替换在 #11 跟进。建议先定契约，再分 PR 接线，不在本 RFC 中改算法或放宽阈值。
