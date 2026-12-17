# Copyright 2021-2025 Software Radio Systems Limited (upstream reference).
# SPDX-License-Identifier: AGPL-3.0-or-later
"""MSB-first NR CRCs over unpacked bits, with zero initial state."""

from functools import lru_cache

from ._arrays import array_module, constant_table, rows, xor_reduce


POLYNOMIALS = {
    "CRC24A": 0x1864CFB,
    "CRC24B": 0x1800063,
    "CRC24C": 0x1B2B117,
    "CRC16": 0x11021,
    "CRC11": 0xE21,
    "CRC6": 0x61,
}


@lru_cache(maxsize=64)
def _weights(length, polynomial):
    # The i-th contribution is x**(order + length - 1 - i) mod g(x).
    top = 1 << (polynomial.bit_length() - 1)
    power = polynomial ^ top
    weights = [0] * length
    for index in range(length - 1, -1, -1):
        weights[index] = power
        power <<= 1
        if power & top:
            power ^= polynomial
    return tuple(weights)


def _remainder(bits, polynomial, xp):
    if bits.shape[-1] == 0:
        return xp.zeros(bits.shape[0], dtype=xp.uint32)
    length = bits.shape[-1]
    # Bound device storage even for callers supplying unrestricted transport blocks.
    if length <= 1024:
        weights = constant_table(xp, _weights, length, polynomial, dtype=xp.uint32)
    else:
        weights = xp.asarray(_weights(length, polynomial), dtype=xp.uint32)
    return xor_reduce(xp.where(bits != 0, weights, xp.uint32(0)), -1, xp)


def crc_remainder(bits, kind, *, xp=None):
    """Return a device scalar or a vector of uint32 remainders."""
    xp = array_module(xp)
    bits, single = rows(bits, xp, xp.uint8)
    result = _remainder(bits, POLYNOMIALS[kind], xp)
    return result[0] if single else result


def crc_bits(bits, kind, *, xp=None):
    """Return CRC bits in transmission order."""
    xp = array_module(xp)
    polynomial = POLYNOMIALS[kind]
    shifts = xp.arange(polynomial.bit_length() - 2, -1, -1, dtype=xp.int32).astype(xp.uint32)
    return ((crc_remainder(bits, kind, xp=xp)[..., None] >> shifts) & 1).astype(xp.uint8)


def crc_append(bits, kind, *, xp=None):
    """Append CRC bits along the last axis."""
    xp = array_module(xp)
    bits = xp.asarray(bits, dtype=xp.uint8)
    return xp.concatenate((bits, crc_bits(bits, kind, xp=xp)), axis=-1)


def crc_check(codeword, kind, *, xp=None):
    """Return the device boolean indicating a zero CRC syndrome."""
    xp = array_module(xp)
    codeword = xp.asarray(codeword, dtype=xp.uint8)
    if codeword.ndim == 0 or codeword.shape[-1] < POLYNOMIALS[kind].bit_length() - 1:
        raise ValueError("Codeword is shorter than its CRC")
    return crc_remainder(codeword, kind, xp=xp) == 0
