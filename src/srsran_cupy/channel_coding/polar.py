# Copyright 2021-2025 Software Radio Systems Limited (upstream reference tables).
# SPDX-License-Identifier: AGPL-3.0-or-later
"""5G NR Polar code construction, transform, interleaving and rate recovery."""

from functools import lru_cache

from ._arrays import array_module, constant_table, llr_add, rows, xor_reduce
from ._polar_gpu import ssc_decode
from ._polar_tables import BLOCK_INTERLEAVER, INPUT_INTERLEAVER, MOTHER


def _shape(k, e, n_max):
    if n_max not in (9, 10) or not 0 < k < 1 << n_max or not 0 < e <= 8192:
        raise ValueError("Polar requires 0 < K < 2**n_max, E <= 8192 and n_max 9 or 10")
    if n_max == 9 and not 36 <= k <= 164:
        raise ValueError("Downlink K must be between 36 and 164")
    if n_max == 10 and (k < 18 or 26 <= k <= 30 or k > 1023):
        raise ValueError("Uplink K is outside the supported range")
    n_pc = 3 if k <= 25 else 0
    n_wm_pc = int(n_pc > 0 and e > k + 189)
    if k + n_pc >= e:
        raise ValueError("E must be greater than K plus the parity-check bits")
    e_log = (e - 1).bit_length()
    n1 = e_log - 1 if (8 * e <= 9 * (1 << (e_log - 1)) and 16 * k < 9 * e) else e_log
    n2 = (k - 1).bit_length() + 3
    n = max(5, min(n1, n2, n_max))
    if (1 << n) <= k:
        raise ValueError("Polar information length must be less than N")
    return 1 << n, n_pc, n_wm_pc


@lru_cache(maxsize=256)
def _sets(k, e, n_max):
    n, n_pc, n_wm_pc = _shape(k, e, n_max)
    n_log = n.bit_length() - 1
    mother = MOTHER[n_log]
    permutation = BLOCK_INTERLEAVER[n_log]
    threshold = 0
    if e < n:
        removed_count = n - e
        if 16 * k <= 7 * e:
            threshold = 3 * n // 4 - (e >> 1) - 1 if e >= 3 * n // 4 else 9 * n // 16 - (e >> 2)
            removed = set(permutation[:removed_count])
        else:
            removed = set(permutation[e:])
        available = [index for index in mother if index not in removed and index > threshold]
        information = available[-(k + n_pc):]
    else:
        information = mother[-(k + n_pc):]
    checks = information[: n_pc - n_wm_pc]
    if n_wm_pc:
        checks.append(252 if k <= 21 else 248)
    return n, information, sorted(checks)


def polar_interleave(bits, inverse=False, *, xp=None):
    """Apply the 164-position TS 38.212 input interleaver or its inverse."""
    xp = array_module(xp)
    values, single = rows(bits, xp, xp.uint8)
    length = values.shape[-1]
    limit = len(INPUT_INTERLEAVER)
    if not 1 <= length <= limit:
        raise ValueError("Polar input interleaver supports lengths 1 through 164")
    start = limit - length
    indices = xp.asarray(
        [index - start for index in INPUT_INTERLEAVER if index >= start],
        dtype=xp.int32,
    )
    result = xp.zeros_like(values)
    if inverse:
        result[:, indices] = values
    else:
        result[:] = values[:, indices]
    return result[0] if single else result


def polar_encode_allocated(bits, *, xp=None):
    """Polar-transform bits whose information and frozen positions are already allocated."""
    xp = array_module(xp)
    values, single = rows(bits, xp, xp.uint8)
    size = values.shape[-1]
    if size < 32 or size > 1024 or size & (size - 1):
        raise ValueError("Polar encoder length must be a power of two between 32 and 1024")
    result = values.copy()
    stride = size // 2
    while stride:
        view = result.reshape(result.shape[0], -1, 2, stride)
        view[:, :, 0, :] ^= view[:, :, 1, :]
        stride //= 2
    return result[0] if single else result


def _block_indices(size):
    return BLOCK_INTERLEAVER[size.bit_length() - 1]


def polar_rate_match(encoded, k, e, *, n_max=10, ibil=True, xp=None):
    """Apply the standardized block permutation, rate selection and channel interleaver."""
    xp = array_module(xp)
    values, single = rows(encoded, xp, xp.uint8)
    n_size, _, _ = _shape(k, e, n_max)
    if values.shape[-1] != n_size:
        raise ValueError("Encoder input length does not match the selected Polar N")
    selected = values[:, constant_table(xp, _block_indices, n_size, dtype=xp.int32)]
    if e < n_size and 16 * k <= 7 * e:
        selected = selected[:, n_size - e:]
    elif e < n_size:
        selected = selected[:, :e]
    else:
        selected = selected[:, xp.arange(e) % n_size]
    if ibil:
        indices = constant_table(xp, _channel_indices, e, dtype=xp.int32)
        selected = selected[:, indices]
    return selected[0] if single else selected


@lru_cache(maxsize=128)
def _channel_indices(length):
    rows_count = 1
    while rows_count * (rows_count + 1) // 2 < length:
        rows_count += 1
    indices = []
    for row in range(rows_count):
        index = row
        for column in range(rows_count - row):
            if index >= length:
                break
            indices.append(index)
            index += rows_count - column
    return indices


def _inverse_channel_indices(length):
    inverse = [0] * length
    for output, source in enumerate(_channel_indices(length)):
        inverse[source] = output
    return inverse


def polar_rate_dematch(llr, k, e, *, n_max=10, ibil=True, xp=None):
    """Undo rate matching, using srsRAN saturation and fixed-bit LLR conventions."""
    xp = array_module(xp)
    soft, single = rows(llr, xp, xp.int8)
    n_size, _, _ = _shape(k, e, n_max)
    if soft.shape[-1] != e:
        raise ValueError("Rate-matched LLR length must equal E")
    if ibil:
        inverse = constant_table(xp, _inverse_channel_indices, e, dtype=xp.int32)
        soft = soft[:, inverse]
    interleaved = xp.zeros((soft.shape[0], n_size), dtype=xp.int8)
    if e < n_size and 16 * k <= 7 * e:
        interleaved[:, n_size - e:] = soft
    elif e < n_size:
        interleaved[:, :e] = soft
        interleaved[:, e:] = 127
    else:
        interleaved[...] = soft[:, :n_size]
        for offset in range(n_size, e, n_size):
            part = soft[:, offset : offset + n_size]
            prefix = interleaved[:, : part.shape[-1]]
            prefix[...] = llr_add(prefix, part, xp, promote=True)
    result = xp.zeros_like(interleaved)
    indices = constant_table(xp, _block_indices, n_size, dtype=xp.int32)
    result[:, indices] = interleaved
    return result[0] if single else result


@lru_cache(maxsize=256)
def _data_indices(k, e, n_max):
    _, information, checks = _sets(k, e, n_max)
    check_set = set(checks)
    return tuple(index for index in sorted(information) if index not in check_set)


def polar_allocate(bits, k, e, *, n_max=10, xp=None):
    """Place K bits in their selected Polar subchannels, including PC bits."""
    xp = array_module(xp)
    values, single = rows(bits, xp, xp.uint8)
    if values.shape[-1] != k:
        raise ValueError("Polar message length must equal K")
    n_size, _, checks = _sets(k, e, n_max)
    output = xp.zeros((values.shape[0], n_size), dtype=xp.uint8)
    data = constant_table(xp, _data_indices, k, e, n_max, dtype=xp.int32)
    output[:, data] = values
    for position in checks:
        # Five rotations bring the same register to the output again.
        terms = [index for index in _data_indices(k, e, n_max)
                 if index < position and (position - index) % 5 == 0]
        if terms:
            output[:, position] = xor_reduce(output[:, terms], -1, xp)
    return output[0] if single else output


def polar_deallocate(bits, k, e, *, n_max=10, xp=None):
    """Read K data positions back from the selected subchannels."""
    xp = array_module(xp)
    values, single = rows(bits, xp, xp.uint8)
    n_size, _, _ = _sets(k, e, n_max)
    if values.shape[-1] != n_size:
        raise ValueError("Polar deallocator input length must equal N")
    data = constant_table(xp, _data_indices, k, e, n_max, dtype=xp.int32)
    result = values[:, data]
    return result[0] if single else result

def polar_decode_allocated(llr, *, xp=None, information=None):
    """Recover the allocated bits with the srsRAN simplified SC decoder."""
    xp = array_module(xp)
    values, single = rows(llr, xp, xp.int8)
    size = values.shape[-1]
    if size < 32 or size > 1024 or size & (size - 1):
        raise ValueError("Polar decoder length must be a power of two between 32 and 1024")
    information_set = set(range(size) if information is None else information)
    if xp.__name__ == "cupy":
        result = ssc_decode(values, information_set, xp)
        return result[0] if single else result
    information_count = [0]
    for position in range(size):
        information_count.append(information_count[-1] + (position in information_set))

    def decode_node(soft, offset):
        width = soft.shape[-1]
        active = information_count[offset + width] - information_count[offset]
        if active == 0:
            return xp.zeros_like(soft, dtype=xp.uint8)
        if active == width:
            return (soft <= 0).astype(xp.uint8)
        half = width // 2
        left_soft, right_soft = soft[:, :half].astype(xp.int16), soft[:, half:].astype(xp.int16)
        sign_left = xp.where(left_soft < 0, -1, 1)
        sign_right = xp.where(right_soft < 0, -1, 1)
        left = sign_left * sign_right * xp.minimum(xp.abs(left_soft), xp.abs(right_soft))
        left = left.astype(xp.int8)
        left_bits = decode_node(left, offset)
        right = llr_add(
            right_soft.astype(xp.int8),
            ((1 - 2 * left_bits.astype(xp.int16)) * left_soft).astype(xp.int8),
            xp,
        )
        right_bits = decode_node(right, offset + half)
        output = xp.empty_like(soft, dtype=xp.uint8)
        output[:, :half] = left_bits ^ right_bits
        output[:, half:] = right_bits
        return output

    result = decode_node(values, 0)
    result = polar_encode_allocated(result, xp=xp)
    return result[0] if single else result


def polar_decode(llr, k, e, *, n_max=10, ibil=True, xp=None):
    """Undo rate matching, SSC decode, and remove PC/frozen subchannels."""
    xp = array_module(xp)
    soft, single = rows(llr, xp, xp.int8)
    recovered = polar_rate_dematch(soft, k, e, n_max=n_max, ibil=ibil, xp=xp)
    _, information, _ = _sets(k, e, n_max)
    allocated = polar_decode_allocated(recovered, xp=xp, information=information)
    output = polar_deallocate(allocated, k, e, n_max=n_max, xp=xp)
    return output[0] if single else output
