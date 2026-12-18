"""Regression checks for two-block UCI segmentation and per-message CRC."""
import numpy as np
import pytest

from srsran_cupy import channel_coding as coding
from srsran_cupy.common.backend import xp


def _encode_block(payload, length, bad_crc):
    protected = coding.crc_append(payload, "CRC11")
    protected[:, -1] ^= xp.asarray(bad_crc, dtype=xp.uint8)
    k = protected.shape[1]
    allocated = coding.polar_allocate(protected, k, length)
    encoded = coding.polar_encode_allocated(allocated)
    return coding.polar_rate_match(encoded, k, length, ibil=True)


@pytest.mark.parametrize("a,e", [(360, 1200), (1013, 3000), (361, 1089)])
def test_two_blocks(a, e):
    rng = np.random.default_rng(7007)
    bits = xp.asarray(rng.integers(0, 2, (4, a), dtype=np.uint8))
    # Construct both reference blocks independently of the UCI batch layout.
    first = xp.zeros((4, (a + 1) // 2), dtype=xp.uint8)
    first[:, a % 2:] = bits[:, :a // 2]
    second = bits[:, a // 2:]
    tail = xp.zeros((4, e % 2), dtype=xp.uint8)

    def combine(left, right):
        return xp.concatenate((_encode_block(first, e // 2, left),
                               _encode_block(second, e // 2, right), tail), axis=1)

    expected = combine([0] * 4, [0] * 4)
    encoded = coding.uci_encode(bits, e, 2)
    assert isinstance(encoded, xp.ndarray) and encoded.dtype == xp.uint8
    xp.testing.assert_array_equal(encoded, expected)
    xp.testing.assert_array_equal(coding.uci_encode(bits[2], e, 2), expected[2])

    # Good, first bad, second bad, both bad. Flip a CRC bit before Polar
    # encoding so the decoder cannot correct it as an ordinary channel error.
    damaged = combine([0, 1, 0, 1], [0, 0, 1, 1])
    llr = xp.where(damaged == 0, 100, -100).astype(xp.int8)
    if e % 2:
        llr[:, -1] = -100  # The residual position carries no codeword bits.
    decoded, valid = coding.uci_decode(llr, a, 2)
    assert isinstance(decoded, xp.ndarray) and decoded.dtype == xp.uint8
    assert isinstance(valid, xp.ndarray) and valid.dtype == xp.bool_
    xp.testing.assert_array_equal(decoded, bits)
    xp.testing.assert_array_equal(valid, xp.asarray([True, False, False, False]))
    single, ok = coding.uci_decode(llr[1], a, 2)
    xp.testing.assert_array_equal(single, bits[1])
    assert ok.shape == () and not bool(ok)
