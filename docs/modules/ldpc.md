# 6号 LDPC 信道编码

负责人：6号 · 关联 [Issue #8](https://github.com/Triwalt/srsran-cupy/issues/8)

对应上游：srsRAN Project `release_25_10`（`d2f4b70`）

上游输入：7号公共 CRC、待定 2号软解调 LLR、9号信道链配置

下游输出：2号扰码/调制及 9号 PDSCH/PUSCH 链

## 范围

`srsran_cupy.channel_coding.ldpc` 实现 BG1/BG2 LDPC 编码、TX/RX 码块分段、
速率匹配/反匹配、layered min-sum 译码和批量译码。NumPy 与 CuPy 具有相同
公共入口；通过 `SRSRAN_CUPY_BACKEND=numpy|cupy` 在导入前选择。

公共比特为逐位 `uint8`，CRC 和 filler 语义为：普通 bit=0/1，filler=254。
公共 LLR 为 `int8`，正值倾向 bit 0，负值倾向 bit 1，0 未知，有限范围
`[-120,120]`，`±127` 表示固定 bit；内部可用更宽整数计算。

filler 生命周期按阶段约定：`segment_tx()` 保留 254 标记；`encode()` 接受
0/1/254 并把 filler 当已知零参与校验生成，输出码字只含 0/1；
`rate_match()` 按 `nof_filler_bits` 推导的位置跳过 filler，不要求码字数组
继续携带 254；`rate_dematch()` 在相同位置输出 +127 固定约束；`decode()`
按上游规则将输入软值统一限幅到 ±64，filler 数量只限定有效信息位范围。

## 公共入口

```python
from srsran_cupy.channel_coding import ldpc

ldpc.segment_tx(transport_block, config)
ldpc.segment_rx(codeword_llrs, tbs, config)
ldpc.encode(codeblock_bits, config)
ldpc.rate_match(encoded_bits, metadata)
ldpc.rate_dematch(rate_matched_llrs, metadata, new_data=True)
ldpc.decode(codeword_llrs, config)
ldpc.decode_batch(codeword_llrs, config)
```

配置和返回类型由 `ldpc` 导出：`SegmenterConfig`、`EncoderConfig`、
`DecoderConfig`、`CodeBlockMetadata`、`SegmentationResult`、
`RateMatchedCodeBlock`、`DematchedCodeBlock` 和 `DecodeResult`。

| 入口 | 输入 | 输出 |
|---|---|---|
| `segment_tx` | TB 逐位 uint8、分段配置 | CB 数组（含 TB/CB CRC 和 filler）及元数据 |
| `segment_rx` | CW LLR 向量、TBS、分段配置 | RX CB 视图及元数据 |
| `encode` | K×Zc 比特、BG/Zc/Nref | 去除前 2×Zc 打孔位后的完整码块 |
| `rate_match` | 完整码块、RV/Qm/Nref/filler 元数据 | E 比特 |
| `rate_dematch` | E 个 int8 LLR、`new_data` | 完整长度 int8 LLR |
| `decode` | 缩短码块 LLR、BG/Zc/filler/迭代配置 | 硬比特、成功、收敛、迭代次数 |
| `decode_batch` | `[B,L]` 等长 LLR | 每个 CB 的 `DecodeResult` |

## 后端、内存与缓存

- 公共入口由 `srsran_cupy.common.backend` 选库，模块不读取私有后端环境变量。
- NumPy 后端可在未安装 CuPy 的 Python 3.10 CPU 环境导入和运行。
- 显式请求 CuPy 失败时在公共后端入口报错，不回退到 NumPy。
- GPU 数组保留在设备上；输入可以是主机数组或所选后端的数组。
- TB/CB CRC 调用 7号 `crc_bits`；本模块不复制生产 CRC。
- 静态基图、shift 和节点索引按 BG/Zc 私有缓存；未验证多设备并发。
- 6 号同意整链常驻目标 2 GB，不按模块平分。NumPy 只按元数据键保留 HARQ
  软缓冲；CuPy 还按 `(BG,Zc)` 缓存图、节点和 shift。`clear_cache()` 会
  清空 HARQ；CuPy 同时释放图与索引，但不清理公共 CUDA 内存池，也没有单独
  释放静态表的公共入口。只读基图源表是进程级 LRU，常驻大小有界。
- 与 srsRAN `release_25_10` 的 `allot_llrs()` 一致：首次映射复制 LLR，
  之后每次绕回或 HARQ 写回都执行一次饱和加法，有限结果裁剪到
  `[-120,120]`。±127 按标量 `log_likelihood_ratio` 规则处理：相反符号
  抵消，其余情况固定标记优先；filler 始终输出 +127。
- 6 号确认 D2 采用逐次写回饱和约定：对每个观测先应用固定标记规则，
  普通有限值按观测顺序逐次裁剪到 `[-120,120]`，不改为整段宽累加后只裁剪
  一次。因此 `[100,100,-100]` 在同传输重复映射和三次 HARQ 写回中均为 20。
- `rate_match()` 与 `rate_dematch()` 使用同一有效 `Nref` 校验：拒绝终止于
  filler 区域内部的配置，避免无法推进的映射循环。位于 filler 之前或无
  filler 的短缓冲区在收发两端都按实际 `buffer_length` 分段绕回，确保同一
  元数据生成对应的速率匹配与恢复位置。
- CuPy 的批量译码使用单个融合核完成全部层迭代与收敛检查；单码块编码使用
  一个融合核完成信息位装载、前四个校验位、尾部校验行和输出写回，输入合法性
  也在该核内核对。`rate_match()` 在主机侧生成紧凑选位索引，再由单个设备核
  完成全码块合法性检查、选位与输出，避免按循环片段逐次发射小算子。
- 译码初始化按 srsRAN `release_25_10` 将输入软值截到 `[-64,64]`，因此
  filler 的 +127 进入译码时也变为 +64；filler 数量只用于限定信息位/CRC
  范围。分层迭代保存并替换每一层的 check-to-var 消息，每步先由
  `soft - old_c2v` 饱和恢复 v2c，再计算归一化 min-sum 的 c2v，最后用
  promotion sum 更新 soft。有限缩放系数为 0.8，加法为整数饱和运算，
  超过 ±120 的 soft 提升为 ±127 固定标记。
- `DecodeResult.converged` 表示当前硬判决满足全部有效校验层的奇偶校验，
  是本模块的诊断语义，不等同于 CRC 校验通过。`success` 当前与其一致，
  `crc_ok` 保留为 `None`；需要 CRC 结论时由调用方对返回比特调用 7号公共
  CRC 接口。
- HARQ 重传通过 `new_data=False` 对同一元数据键的私有缓冲做饱和合并；
  `new_data=True` 只用本次数据重建该键。当前键包含 BG、Zc、RV、调制、
  Nref、full_length 和 cw_offset，因此不同 RV 或这些配置会使用独立状态，
  不跨 RV 自动合并。缓存保存的是输出副本；返回给调用方的 LLR 数组不会因
  后续调用被改写。`segment_rx()` 返回输入切片的视图，长期保留或修改前应
  复制；其他数组入口返回本次调用独立数组或共享本次批量输出的切片。

## 独立参考与测试

- `tests/ldpc/test_official_vectors.py`：Encoder 102 组、Segmenter 11 组、
  Rate matcher 25 组、Decoder 102 组及全零/近零 102 组；保留逐比特断言。
- `tests/ldpc/test_public.py`：公共入口/后端类型、独立 `H·cᵀ=0`、经 7号公共
  CRC 的无噪声闭环、同传输与 HARQ LLR 合并、早停最小迭代约束和全零 LLR
  失败语义；另覆盖 ±120 有限饱和、多圈混合正负合并、±127 固定标记、filler
  及固定种子加噪分层译码回归。
- 官方 `.dat`、参数头和哈希清单只在测试中读取，运行时不依赖向量文件。

```bash
SRSRAN_CUPY_BACKEND=numpy python -B -m pytest -q -ra -m 'not gpu' tests/ldpc
SRSRAN_CUPY_BACKEND=cupy python -B -m pytest -q -ra -m 'not cpu' tests/ldpc
python -B tools/run_tests.py --modules group6 --backend both --no-cpp
```

## 来源复现

```bash
python tools/vectors/ldpc/extract_lifting_tables.py "$UPSTREAM/lib/phy/upper/channel_coding/ldpc/ldpc_luts_impl.cpp"
python tools/vectors/ldpc/build_vector_manifest.py
```

来源、哈希和许可见 `docs/modules/ldpc/NOTICE.md`。9号当前的内部 LDPC 使用
`release_24_10` 表及 `0.75` 归一化；切换到本模块 `release_25_10` 和 `0.8`
前需单独做链路回归。
