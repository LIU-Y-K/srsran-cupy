# LDPC 来源与许可

本模块固定对齐 srsRAN Project `release_25_10`（`d2f4b70`），代码按仓库
AGPL-3.0-or-later 许可提供。上游版权归 Software Radio Systems Limited 及贡献者。

## 静态提升表

`src/srsran_cupy/channel_coding/ldpc/_tables.json` 由
`tools/vectors/ldpc/extract_lifting_tables.py` 从以下只读上游文件提取：

- 文件：`lib/phy/upper/channel_coding/ldpc/ldpc_luts_impl.cpp`
- SHA-256：`e8b0ad6560ca32d9dd50c05e59f04fa1553ab6c6c465a8b064fac5f4dda55919`
- 内容：51 个 lifting-size 的索引映射、BG1/BG2 各 8 张基图矩阵。
- 变换：行优先保存整数矩阵，`NO_EDGE` 转为 `-1`；不包含测试载荷或上游 C++ 实现。

JSON 的 `_provenance.copyright_and_license` 保留原文件版权和许可证头。

## 官方测试数据

`tests/vectors/ldpc/` 中 276 个 `.dat` 和三份参数头来自 release_25_10 的
`phy_testvectors.tar` 与同版源码，逐文件路径、字节数与 SHA-256 见
`tests/vectors/ldpc.json`。这些文件只用于正确性测试，运行时代码不读取向量。

## 独立实现边界

NumPy 与 CuPy 后端均为本模块独立实现，不导入旧参考工程。CRC 由 7号公共
`srsran_cupy.channel_coding.crc` 提供；本模块不保留第二套生产 CRC。

## 速率恢复参考路径

`rate_dematch()` 的复制、饱和加法与软缓冲写回顺序对齐 srsRAN `release_25_10`：

- `lib/phy/upper/channel_coding/ldpc/ldpc_rate_dematcher_impl.cpp`
- `include/srsran/phy/upper/log_likelihood_ratio.h`
- `lib/phy/upper/log_likelihood_ratio.cpp`

固定标记采用标量 `log_likelihood_ratio::operator+=` 语义。上游 AVX/NEON
向量路径对 ±127 使用先饱和到 int8 极值再裁剪到 ±120，与标量特殊值规则
不同；本模块以公开类型文档和标量路径为准，不复制该 SIMD 路径差异。

## 译码参考路径

译码初始化、分层消息替换、归一化 min-sum、promotion sum 与舍入规则对齐
srsRAN `release_25_10` 的通用标量实现：

- `lib/phy/upper/channel_coding/ldpc/ldpc_decoder_impl.cpp`
- `lib/phy/upper/channel_coding/ldpc/ldpc_decoder_impl.h`
- `lib/phy/upper/channel_coding/ldpc/ldpc_decoder_generic.cpp`

其中输入软值裁剪到 ±64、归一化系数 0.8，均由上游头文件直接定义。
通用实现使用 `std::round(value * 0.8)`；AVX2/AVX512/NEON 以定点近似因子
乘法截断，其中 NEON 等价于 `floor(value * 204 / 256)`。本模块采用通用
标量路径的精确 0.8 就近舍入，不复制 SIMD 的近似量化差异。
