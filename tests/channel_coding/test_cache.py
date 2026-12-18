"""Device constant lifetime and stream isolation for channel coding."""
import pytest

from srsran_cupy.channel_coding._arrays import _device_table, constant_table
from srsran_cupy.channel_coding.crc import _weights, POLYNOMIALS
from srsran_cupy.common.backend import xp


@pytest.mark.gpu
def test_stream_local_tables():
    def weights(length, kind="CRC11"):
        return constant_table(xp, _weights, length, POLYNOMIALS[kind], dtype=xp.uint32)

    streams = [xp.cuda.Stream(non_blocking=True) for _ in range(2)]
    tables = []
    try:
        for stream in streams:
            with stream:
                table = weights(180)
                assert table.device.id == xp.cuda.runtime.getDevice()
                assert weights(180) is table
                assert weights(180, "CRC6") is not table
                tables.append(table)
            stream.synchronize()
        assert tables[0] is not tables[1]
        xp.testing.assert_array_equal(*tables)
        limit = _device_table.cache_info().maxsize
        with streams[0]:
            for length in range(1, limit + 1):
                weights(length)
            assert _device_table.cache_info().currsize == limit
            assert weights(180) is not tables[0]
        streams[0].synchronize()
    finally:
        _device_table.cache_clear()
