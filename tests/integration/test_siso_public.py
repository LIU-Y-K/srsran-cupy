"""9 号两条同向链的公共调用、数据依赖和错误传播。"""
from pathlib import Path

import pytest

from srsran_cupy import channel_estimation, modulation, precoding, sequences
from srsran_cupy.channel_coding import ldpc
from srsran_cupy.channel_processors import _coding, dl
from srsran_cupy.common.backend import xp

pytestmark = pytest.mark.integration


@pytest.fixture
def link(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "channel_processors"))
    import audit_siso
    return audit_siso


@pytest.mark.parametrize("direction", ["pdsch", "pusch"])
def test_siso_no_private_coding(link, direction):
    result = link.audit(direction)
    assert result["passed"] and result["tb_crc_ok"]


@pytest.mark.parametrize("owner,name", [
    (ldpc, "encode"), (ldpc, "rate_dematch"), (ldpc, "decode"),
    (modulation.Scrambler, "scramble_bits"), (modulation.Descrambler, "descramble_soft"),
    (modulation.ModulationMapper, "modulate"), (modulation.DemodulationMapper, "demodulate_soft"),
    (precoding, "apply_precoding"), (sequences, "dmrs_generate"),
    (channel_estimation, "estimate_channel"), (channel_estimation, "equalize"),
    (_coding, "_public_crc_check"),
])
def test_public_errors_propagate(link, monkeypatch, owner, name):
    error = RuntimeError(name)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(owner, name, fail)
    with pytest.raises(RuntimeError) as caught:
        link.loopback("pdsch")
    assert caught.value is error


@pytest.mark.parametrize("direction", ["pdsch", "pusch"])
def test_erasing_public_equalizer_output_breaks_link(link, monkeypatch, direction):
    real = channel_estimation.equalize

    def erase(*args, **kwargs):
        symbols, noise = real(*args, **kwargs)
        return xp.zeros_like(symbols), noise

    monkeypatch.setattr(channel_estimation, "equalize", erase)
    with pytest.raises(ValueError, match="TB/CRC"):
        link.loopback(direction)


def test_weight_adapter_is_plain_transpose():
    # 非方阵只用于单测适配边界，处理器本身仍只接受缩放单位阵。
    weights = xp.asarray([[1, 2j], [3+1j, -4], [5j, 6]], dtype=xp.complex64)
    layers = xp.asarray([[1, 0], [0, 1]], dtype=xp.complex64)
    actual = precoding.apply_precoding(layers, dl._public_weights(weights), quantize_cbf16=False)
    xp.testing.assert_array_equal(actual, weights)
