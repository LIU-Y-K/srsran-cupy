# 9 号 SISO 离线专项

在仓库根运行，先按仓库说明配置 NumPy 或 CuPy 环境。仅使用官方配置几何和自建载荷。脚本读取并校验原向量清单，输出到新的本地目录，已有目录不能复用。无需 #54 的私有装配。

~~~sh
export SRSRAN_CUPY_BACKEND=numpy
python -I -B bench/channel_processors/link.py quality artifacts/dl-ref --direction pdsch --snr -10 --seed 37262220 --count 10
export SRSRAN_CUPY_BACKEND=cupy
python -I -B bench/channel_processors/link.py quality artifacts/dl-gpu --direction pdsch --snr -10 --seed 37262220 --count 10 --reference artifacts/dl-ref
python -I -B bench/channel_processors/link.py report artifacts/dl-gpu --reference artifacts/dl-ref
python -I -B bench/channel_processors/link.py rx_only artifacts/ul-rx --direction pusch --warmup 20 --count 100
python -I -B bench/channel_processors/link.py rx_only artifacts/ul-rx-lite --direction pusch --warmup 20 --count 100 --no-audit
python -I -B bench/channel_processors/link.py report artifacts/ul-rx-lite
python -I -B bench/channel_processors/link.py load artifacts/ul-load --direction pusch --warmup 20 --count 10000
~~~

默认保留完整审计。仅 PUSCH 的 `rx_only`、`link_resident`、`link_host` 和 `load` 可加
`--no-audit`，省去独立重算的估计器诊断阶段。实际信道估计、均衡、译码和 CRC 检查照常执行。
新记录的 `plan.json` 与汇总均含布尔字段 `audit`。旧记录无此字段，按完整审计解释。
`report` 只读归档，不能覆盖模式。对照时固定提交、后端、种子、预热和样本量，分目录报告，
不合并两种模式的分位数。质量扫点、官方向量及阶段重读始终使用完整审计。

## 独立试验

- quality 每次一个方向和一个接收样点 SNR（dB）。固定 PDSCH 1 或 PUSCH 0、单位单径、QPSK、无 HARQ 合并。按 seed + id 生成独立 TB 和含 CP 复 AWGN。噪声按无噪接收波形的样本均方功率标定，不强行归一化。跨端复放使用参考行功率，并逐次核对载荷和噪声哈希。不同点应分配不重叠的种子区间。正式首轮每点 1000 TB，示例仅快测。
- report 从 plan.json 和 rows.jsonl 重算，拒绝缺行、重复编号和后端标识不符。quality 复用 tools/link_metrics.py 计算 BLER、Wilson 区间、译码后 BER 和未检出错误。缺失完整 TB 单列，译码后 BER 只统计完整 TB。前端指标按可用字段独立累计，frontend_frames 分别列出 pre、evm、pilot 和 data 的参与帧数，其他程序异常终止。pre_ber 为反扰后、译码前，排除上行 13 个 DC 擦除 RE。evm 为均衡数据 RMS 百分数，pilot、data 为导频与非擦除数据位置线性 NMSE，均先累加能量，信道真值仅用于事后统计。接收机不读取噪声和抽头。
- 计时与负载使用无噪声、32 组循环输入、单流、批量 1。rx_only 从已就绪的接收 IQ 起含 OFDM 解调，link_resident 从设备 TB 到设备结果，link_host 含双向传输。两种 link 计时均包含零延迟单位信道。每项前后同步，核验在计时外。负编号为预热；上分位取升序第 ceil(pN) 项。正式单次计时每边界至少三轮轮换、每轮预热 20 次和测量 1000 次，输出目录按轮次分开。
- load 按 1 ms 周期预排到达，串行服务，32 个等待位，队满尾丢弃，末尾排空。记录到达编号、开始及完成相对时间、队列水位和丢弃；同一记录重算 1/2/4/8 ms 期限。plan.json 记录 service=rx_only 和 busy_wait=true。仅执行接收端，空闲时忙等可能占满单核并影响板端功耗、温度与频率。正式任务返回完整 TB 即记录 complete、CRC、错位数和时间并继续，即使 CRC 失败或载荷有误。缺失 TB 或执行异常终止，预热和单次计时仍严格要求 CRC 通过且零错位。等待项复用 IQ，主机核验影响后续调度。仅评估软件队列，不推断真实空口或 Orin 达标。
- 从干净 Git 检出运行。分别归档输出及环境、功耗模式、温度等外部信息。脚本不测 C++、功耗和冷启动，长测不加入默认 CI。调用 python -B -m pytest -q bench/channel_processors/test_link.py 单独验证报告反例。
