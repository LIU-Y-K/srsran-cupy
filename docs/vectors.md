# 测试向量来源与复核

运行公共测试只需要仓库中的数据。以下下载仅用于从上游独立复核。所有路径相对检出根目录。参考 srsRAN Project 的 [release_25_10](https://github.com/srsran/srsRAN_Project/releases/tag/release_25_10)，上游版权归 Software Radio Systems Limited 及贡献者。保留 [AGPL 许可文本](modules/channel_coding/LICENSE)、[来源说明](modules/sequences/NOTICE.md)、[原始清单](modules/sequences/upstream_manifest.json)及文件头。模块来源记录标注 AGPL-3.0-or-later，原始数据按上游发布包追踪。

| 下载项 | SHA-256 |
|---|---|
| [官方 PHY 测试向量](https://github.com/srsran/srsRAN_Project/releases/download/release_25_10/phy_testvectors.tar) | `816d75db7c0d175ea906cae1c515a6ea5295d91e1db14b5285a950c452fa70b5` |
| [同版源码 ZIP](https://github.com/srsran/srsRAN_Project/archive/refs/tags/release_25_10.zip) | `621e4a3fe562208c11eb431a946737483cc95ebe2c75c795271f26d3a3818aba` |

## 仓库中有哪些数据

| 旁表 | 原文件数 | 范围 |
|---|---:|---|
| [调制解调](../tests/vectors/modulation.json) | 6 | 两个官方子包共 68 份数据，调制 10 组、解调 12 组，另有两份参数头和两份上游 C++ 测试源 |
| [OFDM](../tests/vectors/lower_phy.json) | 100 | 上游 `tests/unittests/phy/lower/modulation/` 中的 `ofdm_modulator_test_data.tar.gz`、`ofdm_demodulator_test_data.tar.gz`。各有 25 对输入与输出，沿用公共提交 `9b495c0` |
| [序列](../tests/vectors/sequences.json) | 585 | 458 个 DMRS 文件、118 个低 PAPR 文件、6 个参数头、2 份提取清单和 1 份 [Gold 依据](../tests/vectors/sequences/gold/README.md)。Gold 的[独立递推](../tests/sequences/test_gold.py)在线生成 60 组期望值 |
| [信道估计与均衡](../tests/vectors/channel_estimation.json) | 1 | 均衡器归档含 126 组共 504 个数据文件。另核对[来源说明](../tests/vectors/channel_estimation/NOTICE.md)。估计器使用独立闭环测试 |
| [LDPC](../tests/vectors/ldpc.json) | 279 | srsRAN `ldpc_*_test_input/output*.dat` 共 276 个，覆盖 102 个编码/译码、11 个分段和 25 个速率匹配参数组；另含 3 个官方参数头 |
| [公共编码](../tests/vectors/channel_coding.json) | 9 | 3 个官方子包、3 个参数头、2 份上游 C++ 测试源和 1 份 [Polar 生成结果](../tests/vectors/channel_coding/polar_release_25_10.json)。短块编码、检测与 UCI 译码分别包含 19、19、160 对输入和输出 |
| [预编码](../tests/vectors/precoding.json) | 1,001 | 均衡参考 504、PUSCH 解调 280、变换预编码 212，以及 5 份上游头文件和测试源码 |
| [共享信道处理器](../tests/vectors/channel_processors.json) | 4 | 两份参数头与两个归档，含 183 个数据文件，覆盖 PDSCH 24 例及 PUSCH 27 例 |

统一框架按[模块清单](../tools/modules.json)核验八组共 1,985 个原文件和 8 份旁表。5 号旁表只列向量归档，[框架](../tools/registry.py)另行固定同目录下来源说明的长度和 SHA-256，一并计入文件指纹。9 号的归档内部另由[处理器测试](../tests/channel_processors/test_processor_vectors.py)验证。旁表记录原相对路径、仓库路径、大小和原始 SHA-256。原文中的旧路径保留在原件内，实际导入及目录映射见[序列说明](modules/sequences.md)。LDPC 运行表的来源和重建方式见 [LDPC 说明](modules/ldpc/NOTICE.md)。默认验证同时核对缺失、多余、重复及损坏的文件。

```bash
python -B tools/run_tests.py --backend numpy --no-bench
git ls-files -z 'tests/vectors/*' | xargs -0 sha256sum | sha256sum
```

## 独立重建

将 VECTORS 和 SOURCE_ZIP 设为上述文件的绝对路径，UPSTREAM 指向解压后的源码根目录。核实两个摘要后，按[框架说明](../tools/README.md)运行提取器和 Polar 生成器，输出位于 `artifacts/rebuild/`。原始输入保留在 `tests/vectors/`。以下命令在 Bash 下比较 OFDM、序列及公共编码输入。Polar 生成需要 g++。Gold 说明、上游许可和说明中的原路径由维护者单独核对。

```bash
sha256sum "$VECTORS" "$SOURCE_ZIP"
python - "$VECTORS" <<'PY'
from pathlib import Path
import io, sys, tarfile

vectors = Path("tests/vectors")
with tarfile.open(sys.argv[1]) as outer:
    for name, folder in (("modulator", "ofdm_mod"), ("demodulator", "ofdm_dem")):
        path = f"./tests/unittests/phy/lower/modulation/ofdm_{name}_test_data.tar.gz"
        with tarfile.open(fileobj=io.BytesIO(outer.extractfile(path).read())) as archive:
            files = [f for f in archive if f.isfile()]
            assert len(files) == len({Path(f.name).name for f in files}) == 50
            for f in files:
                assert archive.extractfile(f).read() == (vectors / folder / Path(f.name).name).read_bytes()
for folder in ("sequences", "channel_coding"):
    for original in (vectors / folder).rglob("*"):
        if not original.is_file() or original.parent.name == "gold":
            continue
        rebuilt = Path("artifacts/rebuild") / original.relative_to(vectors)
        raw = original.read_bytes()
        if original == vectors / "sequences/low_papr/manifest.json":
            assert raw.replace(b"\r\n", b"\n") == rebuilt.read_bytes().replace(b"\r\n", b"\n")
        else:
            assert raw == rebuilt.read_bytes(), original
PY
```

本次核对了完整外层归档及源码 ZIP 的 SHA-256。两个 OFDM 子包解出的 100 个文件均一致。4 号保留原始低 PAPR 清单的 CRLF，Linux 重建产生 LF，只有这份派生清单在重建比较时按行末归一化。入库检查仍按原始字节执行。7 号的 3 个子包与上游逐字节相同，内部 396 个普通数据文件与参数头一一对应。由同版 C++ 生成的 Polar JSON 也逐字节一致。
