# 7 号公共信道编码移交

7 号维护 [公共编码包](../../src/srsran_cupy/channel_coding)、原 unittest、参考向量与 UCI 用例。1 号调整导入、默认数组库、测试数据路径与循环记录，新增公共调用验证。代码保留上游版权和[许可](channel_coding/LICENSE)。`srsran_cupy.channel_coding` 的公开调用由公共后端选库，旧函数可显式传入 xp 供原测试使用。原专用环境变量不再参与调度。

- `crc_remainder`、`crc_bits`、`crc_append`、`crc_check` 按名字选择多项式。在最后一维处理逐位 uint8，保留批维。CRC24A 和 CRC24B 不可按位宽互换。
- `short_block_encode`、`short_block_detect` 保留特殊占位值 254（重复）和 255（固定 1）。接入扰码前先协商处理顺序。
- Polar 按 [公开导出](../../src/srsran_cupy/channel_coding/__init__.py)分配、编码、交织、匹配、恢复和译码。`uci_encode(bits, rate_length, qm)` 将 [A] 或 [B,A] 变为 [E] 或 [B,E]。`uci_decode(llrs, payload_length, qm)` 接收正值偏向 0 的 LLR，返回消息和有效标志。CuPy 实现保留模块内 GPU 内核和表，调用方负责批量和返回数组寿命。

```python
from srsran_cupy.channel_coding import uci_encode, uci_decode
from srsran_cupy.common.backend import xp

x = (xp.arange(40) % 2).astype(xp.uint8).reshape(2, 20)
y = uci_encode(x, 312, 2)
bits, valid = uci_decode(xp.where(y == 0, 100, -100).astype(xp.int8), 20, 2)
assert bool(valid.all())
xp.testing.assert_array_equal(bits, x)
```

[向量旁表](../../tests/vectors/channel_coding.json)对应 release_25_10 的三个原子包、三个参数头、两个 C++ 测试源、Polar 参考 JSON。原 9 个 TestCase 方法仍按逐位、CRC 和有效标志断言，内部共 458 次输入记录。保留种子 25、46、47，逐类计数见[适配器](../../tools/adapters/channel_coding.py)。pytest 的 subtests 单列，新增 1 个公共批量用例。16 项 UCI 延迟按原批量 1、32 分列。

作者接管前请复核双端输入摘要、Polar 各阶段、短块特殊值与 UCI 无效路径。[6 号 LDPC](https://github.com/Triwalt/srsran-cupy/issues/8) 已由独立 PR 接入并通过本包的 `crc_bits`/`crc_check` 对接 CRC；6 号侧的同输入验证见 [LDPC 测试](../../tests/ldpc/test_public.py)。[9 号联调](../../tests/integration/test_processor_bridges.py)另测公共 CRC16、CRC24A 和 CRC24B。

## UCI 批量处理

当 A ≥ 1013 或同时满足 A ≥ 360、E ≥ 1088 时，每条消息分成两个码块。奇数 A 在首块前补 1 位零，两块等长，各自附加 CRC11。将每条消息的两块排在相邻两行，一次处理 2B 行。每块分配 ⌊E/2⌋ 位，奇数 E 末尾补零。接收时先忽略尾位，再逐块译码和校验。相邻两块的有效标志取逻辑与，拼回消息后去掉首部补位。返回值与输入不共享存储。

CuPy 端按设备、当前流和构造参数复用 CRC 权重（长度不超过 1024）、Polar 排列、数据位置及 SSC 步骤。首用时在当前流上传，只在同一流复用。每线程默认流绕过缓存。模块内部 LRU 总计最多 96 项，持有相应流和只读表，不保留调用方数组。需要提前释放引用时，由维护者在各使用流完成后调用模块内部的 `_arrays._device_table.cache_clear()`，不清空全局内存池。NumPy 路径不建 GPU 表。

[分段测试](../../tests/channel_coding/test_uci_batch.py)独立构造正确及错误 CRC 码块，核对首块、末块、两块同时失败和同批正确消息。[GPU 测试](../../tests/channel_coding/test_cache.py)检查同流复用、跨流隔离和淘汰。共选中 NumPy 13 项、CuPy 14 项，原 9 个方法的 458 条输入保持独立计数。

## 独立复核

在根目录准备 [Python 3.10 环境](../../README.md)，按可用设备执行。必测项不允许跳过。覆盖、设备检查和三方计时见[统一框架](../../tools/README.md)，本轮实测见[迁移记录](../migration.md)。

~~~bash
SRSRAN_CUPY_BACKEND=numpy python -m pytest -q -ra -m 'not gpu' tests/channel_coding
SRSRAN_CUPY_BACKEND=cupy python -m pytest -q -ra -m 'not cpu' tests/channel_coding
python -B tools/run_tests.py --modules group7 --backend both --no-bench
~~~
