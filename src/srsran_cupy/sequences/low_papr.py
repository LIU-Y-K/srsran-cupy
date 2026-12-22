"""CPU and GPU low-PAPR sequence generators compatible with srsRAN.

The implementation follows TS 38.211 section 5.2.2 and the generic
``low_papr_sequence_generator_impl`` shipped in srsRAN Project
``release_25_10``.  The four short-sequence phase tables below are a compact
encoding of the official srsRAN/3GPP tables.  They are decoded on first use
to keep this source file reviewable.

This module is derived from the srsRAN Project implementation, which is
licensed under AGPL-3.0-or-later.  Preserve the upstream attribution when
redistributing this file.
"""

from __future__ import annotations

import base64
from functools import lru_cache
from typing import Any, Literal

import numpy as np


# Sequence sizes accepted by srsRAN release_25_10.  Keeping the same allowlist
# catches accidental use of unsupported DFT/transform-precoding sizes early.
SUPPORTED_SEQUENCE_SIZES = frozenset(
    {
        6,
        12,
        18,
        24,
        30,
        36,
        48,
        54,
        60,
        72,
        84,
        90,
        96,
        108,
        120,
        132,
        144,
        150,
        156,
        162,
        168,
        180,
        192,
        204,
        216,
        228,
        240,
        252,
        264,
        270,
        276,
        288,
        300,
        312,
        324,
        336,
        360,
        384,
        396,
        408,
        432,
        450,
        456,
        480,
        486,
        504,
        528,
        540,
        552,
        576,
        600,
        624,
        648,
        672,
        720,
        750,
        768,
        792,
        810,
        816,
        864,
        900,
        912,
        960,
        972,
        1008,
        1056,
        1080,
        1104,
        1152,
        1200,
        1248,
        1296,
        1344,
        1350,
        1440,
        1458,
        1500,
        1536,
        1584,
        1620,
        1632,
    }
)


# Values {-3, -1, 1, 3} are encoded as bytes {0, 1, 2, 3} in row-major
# order.  Each table has 30 rows, one per sequence group u.
_PHI_B64 = {
    6: (
        "AAEDAwEAAAMBAQMAAAAAAwIAAgICAwEAAgICAAEDAAIBAAAAAAIDAAAAAAECAAIBAAEA"
        "AgAAAAACAAMAAAIDAgAAAAEAAgIAAgIDAQADAgIDAwEDAgICAAMBAgICAQMAAAEBAQMBAA"
        "ABAgEAAAAAAgABAAICAAEAAAMAAgIAAAIAAAABAgIAAwIDAgIAAAIAAgIDAQMDAgIAAgMD"
        "AgIBAQMBAgIBAwEBAgIBAwABAgIAAgEB"
    ),
    12: (
        "AAIAAAADAAECAgIAAAMCAAIDAQECAwMDAAMDAgADAQIDAAMAAAABAwMDAAMAAgEAAAEBAg"
        "MCAgECAQACAAADAgAAAAEDAQIDAgEDAQEBAAECAgIAAQADAQAAAAECAQIAAAEDAgABAAMCA"
        "wMCAAEBAAABAAMCAwEAAAMAAwMAAQEDAwIAAAEAAQEAAwMBAQIAAAEDAAABAAIBAAMDAAI"
        "BAQMDAAEBAAEAAgMAAgMDAwIBAgEDAAIDAQEAAAEBAwIAAQEBAQIAAQMDAQACAQICAQIDAw"
        "EBAAIAAAIDAwEBAAMDAAMAAAADAAEDAwMBAAIAAwIDAgMAAQIDAgEAAAMCAwACAgICAwADA"
        "AMDAwEAAAEAAgMAAwEAAwABAwMDAAEAAAECAAIDAwMBAAMDAAMCAQMDAAIBAgECAQIDAAIB"
        "AgEBAAIBAAADAwMAAQIAAwIAAgEDAgIBAQECAwACAAMAAwAAAwEBAgMA"
    ),
    18: (
        "AQMBAAMCAAEDAAEBAgICAQEBAwADAQIDAAEAAAEAAwIBAwADAAMCAQEDAAECAgICAgEDAQA"
        "BAAADAwMCAAIDAwIAAAMBAAECAgIBAQABAgAAAAIAAQECAQMCAwACAgMBAgEBAAICAQMDAA"
        "MBAAMBAgMCAAECAgACAwMBAAAAAgIAAwMCAwADAQICAQIAAAEDAAIAAAIAAAMCAAEAAAABA"
        "gIDAwEDAgAAAQIAAAMDAwIDAAMAAAAAAgADAgIDAAACAwEDAAADAAADAwMBAQABAQEDAgAAA"
        "QMBAAEAAAICAQABAAEBAwMBAwIDAgIAAAAAAgMAAwMCAAEDAQACAAMBAAEAAgIAAAEBAwACA"
        "wICAwIAAgADAwEAAAEAAAMAAQIDAAEAAQACAwABAwMDAgEAAwEAAAEDAwEDAQABAgEAAQEB"
        "AwMCAAIAAQEDAgAAAAEAAAICAgEBAwMDAAEAAQMBAgEAAgAAAQMDAAICAAICAwABAAEDAAMB"
        "AQEAAgABAAMDAQACAAABAAECAwMDAAACAQECAgABAwMDAwEDAgMCAwEAAgAAAAMDAQIAAQMC"
        "AgMDAwEBAgABAAEAAAEAAgICAAADAAACAAMDAwEDAgIAAAADAAEBAAEBAAIAAwEBAAMDAAE"
        "DAQEBAAADAwACAwEAAgEAAwABAQEDAQACAAAAAgIDAwADAwABAwACAAMCAQEBAQIBAwMAAQI"
        "DAQMB"
    ),
    24: (
        "AQADAQMCAwECAAEAAQIDAAEAAwMDAAAAAQADAgIAAgAAAgABAQMAAwMDAAIDAwAAAQAAAgE"
        "BAAIDAQABAQACAgMCAAEBAwAAAgADAQABAwMCAQICAwABAAAAAQMAAQAAAQMAAAEDAQECAw"
        "IDAQEAAgMCAQACAQAAAAECAAACAgADAQEAAgMCAQABAAIAAAAAAAMCAwECAAIAAgEAAQAAAA"
        "ABAQECAgAAAAIDAQIBAwADAQABAAMBAQEAAQEAAwMAAAIAAwEBAQADAgEAAQIDAQIBAgAAAA"
        "AAAgIBAAECAgACAQIAAwAAAwEAAgMAAgAAAAAAAQMAAwIDAgABAQACAgMCAQADAgMAAAMBAw"
        "IBAQEDAwICAgMDAgAAAQIAAgMAAwADAQACAwIBAQABAwADAQEDAwAAAwAAAAMBAwEDAwICAA"
        "IDAAMAAAECAwABAQAAAAIAAQEDAgMAAgEDAwEAAwABAQAAAAMAAAEBAAIAAAEBAwECAQMCAA"
        "EDAgIBAQAAAAACAQMDAAECAQECAgEBAwACAAIBAQEAAwEDAQIAAgIAAAMAAQEBAQEAAAECAg"
        "AAAAIAAgAAAgACAAAAAAACAAACAgACAgAAAAADAwIBAQECAAECAQMAAQABAQIAAwEAAAABAQ"
        "EAAgEAAQMAAgADAAMDAgEBAgAAAwECAQMAAgIDAQADAgADAQEBAQIAAAAAAAIAAwACAAMCAQ"
        "ABAAAAAAIDAQIDAwMAAAECAAEBAgICAwMBAgECAQEAAAADAgEAAAMBAAEBAQMBAQMAAQMAAw"
        "ABAwICAQAAAAIBAAABAgABAAICAQICAwMDAQIBAgEAAQMBAQMDAQEBAwEAAgMCAgAAAAEAAQ"
        "AAAwAAAQMDAAEDAgICAwEDAAEDAQMCAQAAAAIAAgACAgMCAAABAgMBAAMCAQAAAAAAAwABAg"
        "MBAQABAwEAAQADAQMCAgADAAAA"
    ),
}


@lru_cache(maxsize=None)
def _short_phi_table(m_zc: int) -> np.ndarray:
    encoded = _PHI_B64[m_zc]
    packed = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
    expected_size = 30 * m_zc
    if packed.size != expected_size:  # pragma: no cover - protects source corruption.
        raise RuntimeError(f"Corrupt M_zc={m_zc} phase table: {packed.size} values")
    alphabet = np.asarray([-3, -1, 1, 3], dtype=np.int16)
    table = alphabet[packed].reshape(30, m_zc)
    table.flags.writeable = False
    return table


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    divisor = 3
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


@lru_cache(maxsize=None)
def _prime_lower_than(value: int) -> int:
    candidate = value - 1
    while candidate >= 2 and not _is_prime(candidate):
        candidate -= 1
    if candidate < 2:  # pragma: no cover - all supported long sizes are >= 36.
        raise ValueError(f"No prime exists below {value}")
    return candidate


def _n_zc(m_zc: int) -> int:
    if m_zc >= 36:
        return _prime_lower_than(m_zc)
    if m_zc == 30:
        return 31
    return 4


def _host_integer_array(value: Any, name: str) -> np.ndarray:
    """Convert a scalar/array parameter to a validated host int64 array."""

    # Importing CuPy is deliberately avoided on CPU-only machines.  A CuPy
    # input is copied to the host because these configuration arrays are tiny.
    module_name = type(value).__module__.split(".", 1)[0]
    if module_name == "cupy":
        try:
            import cupy as cp
        except ImportError as exc:  # pragma: no cover - impossible for a CuPy object.
            raise RuntimeError("CuPy input received, but CuPy cannot be imported") from exc
        value = cp.asnumpy(value)

    raw = np.asarray(value)
    if raw.dtype.kind not in "biu":
        if raw.dtype.kind not in "f" or not np.all(np.isfinite(raw)) or not np.all(raw == np.floor(raw)):
            raise TypeError(f"{name} must contain integers")
    return raw.astype(np.int64, copy=False)


def _validated_parameters(
    u: Any, v: Any, n_cs: Any, n_cs_max: Any, m_zc: int, *, single_gpu: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]:
    try:
        m_zc_int = int(m_zc)
    except (TypeError, ValueError) as exc:
        raise TypeError("m_zc must be an integer") from exc
    if m_zc_int != m_zc or m_zc_int not in SUPPORTED_SEQUENCE_SIZES:
        raise ValueError(f"Unsupported m_zc={m_zc!r}")

    try:
        u_h, v_h, n_cs_h, n_cs_max_h = np.broadcast_arrays(
            _host_integer_array(u, "u"),
            _host_integer_array(v, "v"),
            _host_integer_array(n_cs, "n_cs"),
            _host_integer_array(n_cs_max, "n_cs_max"),
        )
    except ValueError as exc:
        raise ValueError("u, v, n_cs and n_cs_max are not broadcast-compatible") from exc

    # For a single GPU sequence, skip five NumPy reductions on host scalars.
    # Invalid inputs still go through the common checks for precise diagnostics.
    if single_gpu and u_h.size == 1:
        cs, limit = n_cs_h.item(), n_cs_max_h.item()
        if (0 <= u_h.item() <= 29 and v_h.item() in (0, 1) and cs >= 0
                and limit > 0 and (cs == 0 or 24 % limit == 0)):
            return u_h, v_h, n_cs_h, n_cs_max_h, u_h.shape

    if np.any((u_h < 0) | (u_h > 29)):
        raise ValueError("u must be in [0, 29]")
    if np.any((v_h < 0) | (v_h > 1)):
        raise ValueError("v must be 0 or 1")
    if np.any(n_cs_h < 0):
        raise ValueError("n_cs must be non-negative")
    if np.any(n_cs_max_h <= 0):
        raise ValueError("n_cs_max must be positive")

    # The upstream implementation uses a 24-entry cyclic-shift table.  It
    # performs this divisibility check only when the shift is non-zero.
    nonzero_shift = n_cs_h != 0
    if np.any(nonzero_shift & ((24 % n_cs_max_h) != 0)):
        raise ValueError("a non-zero cyclic shift requires n_cs_max to divide 24")

    return u_h, v_h, n_cs_h, n_cs_max_h, u_h.shape


def _q_values(u: np.ndarray, v: np.ndarray, n_zc: int) -> np.ndarray:
    """Reproduce srsRAN's single-precision q selection exactly."""

    q_hat = np.float32(n_zc) * (u.astype(np.float32) + np.float32(1.0)) / np.float32(31.0)
    even = (np.trunc(np.float32(2.0) * q_hat).astype(np.uint32) % 2) == 0
    q = np.where(even, q_hat + np.float32(0.5) + v, q_hat + np.float32(0.5) - v)
    return np.trunc(q).astype(np.int64)


def _generate(
    xp: Any, u_h: np.ndarray, v_h: np.ndarray, n_cs_h: np.ndarray, n_cs_max_h: np.ndarray, m_zc: int
) -> Any:
    batch_shape = u_h.shape
    u_flat = u_h.reshape(-1)
    v_flat = v_h.reshape(-1)
    n_cs_flat = n_cs_h.reshape(-1)
    n_cs_max_flat = n_cs_max_h.reshape(-1)
    batch_size = u_flat.size

    n = xp.arange(m_zc, dtype=xp.int64)[None, :]
    n_zc = _n_zc(m_zc)

    if m_zc in _PHI_B64:
        phi = _short_phi_table(m_zc)[u_flat]
        argument = xp.asarray(phi, dtype=xp.int64)
    elif m_zc == 30:
        u_device = xp.asarray(u_flat, dtype=xp.int64)[:, None]
        argument = -xp.mod((u_device + 1) * (n + 1) * (n + 2), 2 * n_zc)
    else:
        q_device = xp.asarray(_q_values(u_flat, v_flat, n_zc), dtype=xp.int64)[:, None]
        m = xp.mod(n, n_zc)
        argument = -xp.mod(q_device * m * (m + 1), 2 * n_zc)

    phase = xp.asarray(2.0 * np.pi / (2 * n_zc), dtype=xp.float64) * argument
    sequence = xp.exp(xp.asarray(1j, dtype=xp.complex128) * phase).astype(xp.complex64)

    if np.any(n_cs_flat != 0):
        alpha = (
            xp.asarray(2.0 * np.pi, dtype=xp.float64)
            * xp.asarray(n_cs_flat, dtype=xp.float64)[:, None]
            / xp.asarray(n_cs_max_flat, dtype=xp.float64)[:, None]
        )
        shift = xp.exp(xp.asarray(1j, dtype=xp.complex128) * alpha * n).astype(xp.complex64)
        sequence *= shift

    return sequence.reshape(batch_shape + (m_zc,)) if batch_size else sequence.reshape(batch_shape + (m_zc,))


def low_papr_generate_cpu(
    u: Any,
    v: Any,
    n_cs: Any,
    n_cs_max: Any,
    m_zc: int,
) -> np.ndarray:
    """Generate one or a batch of low-PAPR sequences using NumPy.

    Scalar parameters return shape ``(m_zc,)``.  Broadcast array parameters
    return ``broadcast_shape + (m_zc,)``.  The output dtype is always
    ``numpy.complex64``.
    """

    u_h, v_h, n_cs_h, n_cs_max_h, _ = _validated_parameters(u, v, n_cs, n_cs_max, m_zc)
    return _generate(np, u_h, v_h, n_cs_h, n_cs_max_h, int(m_zc))


@lru_cache(maxsize=1)
def _single_sequence_kernel(cp):
    """One launch for B=1. Only the kernel object is retained across calls."""
    return cp.RawKernel(r"""
    extern "C" __global__
    void low_papr_single(float2* out, int length, int n_zc, long long root,
                         double phase_step, double alpha) {
        const int n = blockIdx.x * blockDim.x + threadIdx.x;
        if (n >= length) return;

        int argument;
        if (length <= 24) {
            // The short-sequence root argument holds 2 bits per phase index.
            argument = 2 * int((root >> (2 * n)) & 3) - 3;
        } else {
            const int m = length == 30 ? n + 1 : n % n_zc;
            // The product can exceed signed int32 for the largest sequences.
            argument = -int((root * m * (m + 1)) % (2 * n_zc));
        }

        // Match _generate: compute angles in double, round both phasors
        // to complex64 before multiplying by the cyclic shift.
        double s, c;
        sincos(phase_step * argument, &s, &c);
        const float re = float(c), im = float(s);
        if (alpha == 0.0) {
            out[n] = make_float2(re, im);
        } else {
            sincos(alpha * n, &s, &c);
            out[n] = make_float2(re * float(c) - im * float(s),
                                 im * float(c) + re * float(s));
        }
    }
    """, "low_papr_single")


def _single_q(u: int, v: int, n_zc: int) -> int:
    # _q_values rounds q_hat to nearest and adds (-1)^floor(2*q_hat) * v.
    # At denominator 31, a noninteger is at least 1/62 from any integer
    # or half-integer, well above float32 roundoff for the supported lengths.
    whole, remainder = divmod(n_zc * (u + 1), 31)
    return whole + (v if remainder < 16 else 1 - v)


def _generate_single_gpu(cp, u, v, n_cs, n_cs_max, m_zc):
    n_zc = _n_zc(m_zc)
    if m_zc in _PHI_B64:
        # A row takes at most 48 bits. Pass it by value to avoid a table upload.
        row = _short_phi_table(m_zc)[u.item()]
        root = sum(((int(phi) + 3) // 2) << (2 * i) for i, phi in enumerate(row))
    elif m_zc == 30:
        root = u.item() + 1
    else:
        root = _single_q(u.item(), v.item(), n_zc)
    alpha = 2.0 * np.pi * n_cs.item() / n_cs_max.item()
    out = cp.empty(u.shape + (m_zc,), dtype=cp.complex64)
    _single_sequence_kernel(cp)(
        ((m_zc + 127) // 128,), (128,),
        (out, np.int32(m_zc), np.int32(n_zc), np.int64(root),
         np.float64(np.pi / n_zc), np.float64(alpha)),
    )
    return out


def low_papr_generate_gpu(
    u: Any,
    v: Any,
    n_cs: Any,
    n_cs_max: Any,
    m_zc: int,
) -> Any:
    """Generate low-PAPR sequences on a CUDA GPU using CuPy.

    The return value is a ``cupy.ndarray`` with ``complex64`` dtype.  CuPy is
    imported lazily so the CPU reference remains usable on systems without a
    CUDA installation.
    """

    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError("low_papr_generate_gpu requires CuPy") from exc

    u_h, v_h, n_cs_h, n_cs_max_h, _ = _validated_parameters(
        u, v, n_cs, n_cs_max, m_zc, single_gpu=True
    )
    if u_h.size == 1:
        return _generate_single_gpu(cp, u_h, v_h, n_cs_h, n_cs_max_h, int(m_zc))
    return _generate(cp, u_h, v_h, n_cs_h, n_cs_max_h, int(m_zc))


def low_papr_generate(
    u: Any,
    v: Any,
    n_cs: Any,
    n_cs_max: Any,
    m_zc: int,
    *,
    backend: Literal["cpu", "gpu"] = "cpu",
) -> Any:
    """Generate a low-PAPR sequence with an explicitly selected backend."""

    if backend == "cpu":
        return low_papr_generate_cpu(u, v, n_cs, n_cs_max, m_zc)
    if backend == "gpu":
        return low_papr_generate_gpu(u, v, n_cs, n_cs_max, m_zc)
    raise ValueError("backend must be 'cpu' or 'gpu'")


__all__ = [
    "SUPPORTED_SEQUENCE_SIZES",
    "low_papr_generate",
    "low_papr_generate_cpu",
    "low_papr_generate_gpu",
]
