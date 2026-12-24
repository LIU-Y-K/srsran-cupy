# RFC 目录

跨模块对齐的工程决策（公共接口、数据布局、CI 与硬件验证、模块验收口径）统一通过 RFC（Request for Comments）沉淀在本目录，避免口头约定在联调阶段出现偏差。模块内部实现细节无需写成 RFC。

## 协作流程

1. 复制 [`0000-template.md`](0000-template.md) 新建 `NNNN-short-title.md`。
2. 提 PR 并关联对应的 RFC 讨论 Issue，邀请受影响模块的负责人评审。
3. 达成一致并清空「未决问题」后，由 **1 号模块负责人（整体联调）** 合并，状态更新为「已接受」。
4. 已接受的 RFC 原则上不再原地修改；如需重大变更，请提交新 RFC 并标注取代关系。

## RFC 索引

| 编号 | 标题 | 状态 | 受影响范围 | 起草人 |
|---|---|---|---|---|
| [0000](0000-template.md) | RFC 写作模板 | 模板 | 全部 | Triwalt |
| [0001](0001-common-interface.md) | 公共接口与边界用例 | 评审中 · [#1](https://github.com/Triwalt/srsran-cupy/issues/1)、[#48](https://github.com/Triwalt/srsran-cupy/issues/48)、[#49](https://github.com/Triwalt/srsran-cupy/issues/49)、[#50](https://github.com/Triwalt/srsran-cupy/issues/50)（Q4/D2/D3 已收齐共识；D1 待 8 号在 #48 补签） | 1–9 号 | Triwalt（代拟） |
| [0002](0002-ci-and-hardware-verification.md) | 分层 CI 与实机验证 | 已接受 · [#2](https://github.com/Triwalt/srsran-cupy/issues/2) | 全组 | Triwalt |
| [0003](0003-lower-phy-ofdm.md) | OFDM 模块契约 | 已接受 · [#5](https://github.com/Triwalt/srsran-cupy/issues/5) | 1、3、4、5、8、9 号 | Triwalt（3 号） |
| [0004](0004-channel-processors.md) | 共享信道处理器与离线链路 | 评审中 · [#11](https://github.com/Triwalt/srsran-cupy/issues/11) | 1–9 号 | 9 号 |
| [0005](0005-public-chain-acceptance.md) | 全公共模块端到端集成与验收 | 草案 · [#24](https://github.com/Triwalt/srsran-cupy/issues/24) | 1–9 号 | Triwalt（3 号） |
| [0006](0006-waveform-channel.md) | 统一时域信道仿真与同步损伤注入 | 草案 · [#35](https://github.com/Triwalt/srsran-cupy/issues/35) | 1、3、4、5、8、9 号 | Triwalt（3 号） |
| [0007](0007-link-benchmark.md) | 端到端通信性能与实时性 Benchmark | 草案 · [#36](https://github.com/Triwalt/srsran-cupy/issues/36) | 1–9 号 | Triwalt（3 号） |
| [0008](0008-rf-stream-acceptance.md) | 真实射频接口与连续采样流验收 | 草案 · [#75](https://github.com/Triwalt/srsran-cupy/issues/75) | 1、3、5、9 号 | Triwalt（3 号） |

2026-12-18 补录 #25 的[1 号正式评审](https://github.com/Triwalt/srsran-cupy/pull/25#pullrequestreview-6372304332)与[合入提交 `6a3d6bb`](https://github.com/Triwalt/srsran-cupy/commit/6a3d6bb1ca84a588e9fb7edd38dca34762df7022)。2026-12-16 的定稿仅覆盖 RFC 0002 的分层 CI 与实机验收规则、RFC 0003 的 OFDM 模块级契约及验收范围。其他 RFC 和执行任务分别跟进。

2026-12-22 同步 RFC 0001：Q4（[#1](https://github.com/Triwalt/srsran-cupy/issues/1)，8/8 组）、D2（[#49](https://github.com/Triwalt/srsran-cupy/issues/49)，实现已随 #58/#59/#62 合入主线）与 D3（[#50](https://github.com/Triwalt/srsran-cupy/issues/50)，5/5 组）已收齐共识；D1（[#48](https://github.com/Triwalt/srsran-cupy/issues/48)）已由 5、9 号确认，待 8 号同步补签后整体定稿。

提请定稿不等于已接受；各项独立表决，不要求其他 RFC 同时结案。请在表内对应讨论中回复“同意范围 / 反例和建议 / 验证记录”。1 号确认后同步修改正文和索引，附决议链接。执行类任务另按验收证据关闭。
