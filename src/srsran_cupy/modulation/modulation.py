from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from srsran_cupy.common import backend
from srsran_cupy.common.backend import xp

from ._cache import cache_registry, device_key, execution_context_key
from .bit_tools import BitBuffer, bits_to_uint
from .types import ChannelModulationConfig, ModulationScheme, QuantizedModulationResult


@dataclass(frozen=True)
class ModulationTable:
    cf_table: xp.ndarray
    ci8_table: xp.ndarray
    scaling: float


@dataclass(frozen=True)
class ModulationKernelSpec:
    block_size: int = 256
    source: str = (
        'extern "C" {\n'
        "static __device__ __forceinline__ unsigned int unpacked_symbol_index(\n"
        "    const unsigned char* __restrict__ bits,\n"
        "    long long tid,\n"
        "    int bits_per_symbol,\n"
        "    int is_pi_2) {\n"
        "  if (is_pi_2) {\n"
        "    return (((unsigned int)(tid & 1LL)) << 1) | (unsigned int)(bits[tid] & 1u);\n"
        "  }\n"
        "  unsigned int sym_idx = 0u;\n"
        "  long long base = tid * (long long)bits_per_symbol;\n"
        "  for (int b = 0; b < bits_per_symbol; ++b) {\n"
        "    sym_idx = (sym_idx << 1) | (unsigned int)(bits[base + b] & 1u);\n"
        "  }\n"
        "  return sym_idx;\n"
        "}\n"
        "\n"
        "static __device__ __forceinline__ unsigned int packed_symbol_index(\n"
        "    const unsigned char* __restrict__ packed,\n"
        "    long long bit_offset,\n"
        "    long long tid,\n"
        "    int bits_per_symbol,\n"
        "    int is_pi_2) {\n"
        "  if (is_pi_2) {\n"
        "    long long pos = bit_offset + tid;\n"
        "    unsigned int bit = ((unsigned int)packed[pos >> 3] >> (7u - (unsigned int)(pos & 7LL))) & 1u;\n"
        "    return (((unsigned int)(tid & 1LL)) << 1) | bit;\n"
        "  }\n"
        "  unsigned int sym_idx = 0u;\n"
        "  long long base = bit_offset + tid * (long long)bits_per_symbol;\n"
        "  for (int b = 0; b < bits_per_symbol; ++b) {\n"
        "    long long pos = base + (long long)b;\n"
        "    unsigned int bit = ((unsigned int)packed[pos >> 3] >> (7u - (unsigned int)(pos & 7LL))) & 1u;\n"
        "    sym_idx = (sym_idx << 1) | bit;\n"
        "  }\n"
        "  return sym_idx;\n"
        "}\n"
        "\n"
        "__global__ void modulate_cf_kernel(\n"
        "    const unsigned char* __restrict__ bits,\n"
        "    const float2* __restrict__ cf_table,\n"
        "    float2* __restrict__ out,\n"
        "    int nof_symbols,\n"
        "    int bits_per_symbol,\n"
        "    int is_pi_2) {\n"
        "  int tid = blockDim.x * blockIdx.x + threadIdx.x;\n"
        "  if (tid >= nof_symbols) {\n"
        "    return;\n"
        "  }\n"
        "  unsigned int sym_idx = unpacked_symbol_index(bits, (long long)tid, bits_per_symbol, is_pi_2);\n"
        "  out[tid] = cf_table[sym_idx];\n"
        "}\n"
        "\n"
        "__global__ void modulate_ci8_kernel(\n"
        "    const unsigned char* __restrict__ bits,\n"
        "    const signed char* __restrict__ ci8_table,\n"
        "    signed char* __restrict__ out,\n"
        "    int nof_symbols,\n"
        "    int bits_per_symbol,\n"
        "    int is_pi_2) {\n"
        "  int tid = blockDim.x * blockIdx.x + threadIdx.x;\n"
        "  if (tid >= nof_symbols) {\n"
        "    return;\n"
        "  }\n"
        "  unsigned int sym_idx = unpacked_symbol_index(bits, (long long)tid, bits_per_symbol, is_pi_2);\n"
        "  long long src = (long long)(sym_idx << 1);\n"
        "  long long dst = ((long long)tid) << 1;\n"
        "  out[dst] = ci8_table[src];\n"
        "  out[dst + 1] = ci8_table[src + 1];\n"
        "}\n"
        "\n"
        "__global__ void modulate_packed_cf_kernel(\n"
        "    const unsigned char* __restrict__ packed,\n"
        "    const float2* __restrict__ cf_table,\n"
        "    float2* __restrict__ out,\n"
        "    long long bit_offset,\n"
        "    int nof_symbols,\n"
        "    int bits_per_symbol,\n"
        "    int is_pi_2) {\n"
        "  int tid = blockDim.x * blockIdx.x + threadIdx.x;\n"
        "  if (tid >= nof_symbols) {\n"
        "    return;\n"
        "  }\n"
        "  unsigned int sym_idx = packed_symbol_index(packed, bit_offset, (long long)tid, bits_per_symbol, is_pi_2);\n"
        "  out[tid] = cf_table[sym_idx];\n"
        "}\n"
        "\n"
        "__global__ void modulate_packed_ci8_kernel(\n"
        "    const unsigned char* __restrict__ packed,\n"
        "    const signed char* __restrict__ ci8_table,\n"
        "    signed char* __restrict__ out,\n"
        "    long long bit_offset,\n"
        "    int nof_symbols,\n"
        "    int bits_per_symbol,\n"
        "    int is_pi_2) {\n"
        "  int tid = blockDim.x * blockIdx.x + threadIdx.x;\n"
        "  if (tid >= nof_symbols) {\n"
        "    return;\n"
        "  }\n"
        "  unsigned int sym_idx = packed_symbol_index(packed, bit_offset, (long long)tid, bits_per_symbol, is_pi_2);\n"
        "  long long src = (long long)(sym_idx << 1);\n"
        "  long long dst = ((long long)tid) << 1;\n"
        "  out[dst] = ci8_table[src];\n"
        "  out[dst + 1] = ci8_table[src + 1];\n"
        "}\n"
        "}\n"
    )


def _build_host_qam_table(bits_per_symbol: int) -> tuple[np.ndarray, np.ndarray, float]:
    table_size = 1 << bits_per_symbol
    indices = np.arange(table_size, dtype=np.uint32)
    real = np.zeros(table_size, dtype=np.float32)
    imag = np.zeros(table_size, dtype=np.float32)
    offset = np.float32(-1.0)

    for bit_pair in range(bits_per_symbol // 2):
        real = real + offset
        imag = imag + offset
        offset = np.float32(offset * np.float32(2.0))
        real_mask = (indices & np.uint32(1 << (2 * bit_pair + 1))) != 0
        imag_mask = (indices & np.uint32(1 << (2 * bit_pair))) != 0
        real = np.where(real_mask, real, -real)
        imag = np.where(imag_mask, imag, -imag)

    avg_power = np.float32(np.mean(real * real + imag * imag, dtype=np.float32))
    scaling = np.float32(np.sqrt(np.float32(1.0) / avg_power))

    ci8_host = np.ascontiguousarray(np.stack([real.astype(np.int8), imag.astype(np.int8)], axis=1))
    cf_host = np.empty(table_size, dtype=np.complex64)
    cf_host.real = real * scaling
    cf_host.imag = imag * scaling
    return cf_host, ci8_host, float(scaling)


def _build_all_host_tables() -> dict[ModulationScheme, tuple[np.ndarray, np.ndarray, float]]:
    sqrt_half = np.float32(1.0 / math.sqrt(2.0))

    bpsk_ci8 = np.ascontiguousarray(np.array([[1, 1], [-1, -1]], dtype=np.int8))
    bpsk_cf = np.empty(2, dtype=np.complex64)
    bpsk_cf.real = bpsk_ci8[:, 0].astype(np.float32) * sqrt_half
    bpsk_cf.imag = bpsk_ci8[:, 1].astype(np.float32) * sqrt_half

    pi_2_ci8 = np.ascontiguousarray(np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]], dtype=np.int8))
    pi_2_cf = np.empty(4, dtype=np.complex64)
    pi_2_cf.real = pi_2_ci8[:, 0].astype(np.float32) * sqrt_half
    pi_2_cf.imag = pi_2_ci8[:, 1].astype(np.float32) * sqrt_half

    tables: dict[ModulationScheme, tuple[np.ndarray, np.ndarray, float]] = {
        ModulationScheme.PI_2_BPSK: (pi_2_cf, pi_2_ci8, float(sqrt_half)),
        ModulationScheme.BPSK: (bpsk_cf, bpsk_ci8, float(sqrt_half)),
    }
    for scheme in (
        ModulationScheme.QPSK,
        ModulationScheme.QAM16,
        ModulationScheme.QAM64,
        ModulationScheme.QAM256,
    ):
        tables[scheme] = _build_host_qam_table(scheme.bits_per_symbol)
    return tables


def _get_backend_tables() -> dict[ModulationScheme, ModulationTable]:
    ctx_key = execution_context_key()
    return cache_registry.device_tables.get_or_create(
        (ctx_key, "modulation_tables"),
        _materialize_backend_tables,
    )


def _materialize_backend_tables() -> dict[ModulationScheme, ModulationTable]:
    host_tables = cache_registry.host_tables.get_or_create(
        ("modulation_host_tables",),
        _build_all_host_tables,
    )
    return {
        scheme: ModulationTable(
            cf_table=xp.ascontiguousarray(xp.asarray(cf_host, dtype=xp.complex64)),
            ci8_table=xp.ascontiguousarray(xp.asarray(ci8_host, dtype=xp.int8)),
            scaling=scaling,
        )
        for scheme, (cf_host, ci8_host, scaling) in host_tables.items()
    }


def _get_gpu_kernels(spec: ModulationKernelSpec) -> dict:
    dev_key = device_key()

    def _compile() -> dict:
        import cupy

        module = cupy.RawModule(code=spec.source)
        return {
            "cf": module.get_function("modulate_cf_kernel"),
            "ci8": module.get_function("modulate_ci8_kernel"),
            "packed_cf": module.get_function("modulate_packed_cf_kernel"),
            "packed_ci8": module.get_function("modulate_packed_ci8_kernel"),
        }

    return cache_registry.kernels.get_or_create((dev_key, "modulation_kernels"), _compile)


def _as_contiguous_1d_uint8(bits: xp.ndarray) -> xp.ndarray:
    if isinstance(bits, xp.ndarray) and bits.dtype == xp.uint8 and bits.ndim == 1 and bits.flags.c_contiguous:
        return bits
    return xp.ascontiguousarray(xp.asarray(bits, dtype=xp.uint8).ravel(), dtype=xp.uint8)


class ModulationMapper:
    def __init__(self, config: ChannelModulationConfig | None = None) -> None:
        self._config = config if config is not None else ChannelModulationConfig()
        self._kernel_spec = ModulationKernelSpec()
        self._tables: dict[ModulationScheme, ModulationTable] = _get_backend_tables()
        self._kernels = None

    def _gpu_kernels(self) -> dict:
        if self._kernels is None:
            self._kernels = _get_gpu_kernels(self._kernel_spec)
        return self._kernels

    def _prepare_indices(self, bits: xp.ndarray | BitBuffer, scheme: ModulationScheme) -> tuple[xp.ndarray, int]:
        if isinstance(bits, BitBuffer):
            unpacked = bits.to_unpacked()
        else:
            unpacked = xp.asarray(bits, dtype=xp.uint8).ravel()

        nof_bits = int(unpacked.size)
        bits_per_symbol = scheme.bits_per_symbol
        if nof_bits % bits_per_symbol != 0:
            raise ValueError(
                f"Input bit length {nof_bits} is not a multiple of bits_per_symbol {bits_per_symbol} for {scheme.label}."
            )

        nof_symbols = nof_bits // bits_per_symbol
        if nof_symbols == 0:
            return xp.empty(0, dtype=xp.int32), 0

        if scheme == ModulationScheme.PI_2_BPSK:
            bit_vals = unpacked.astype(xp.int32) & xp.int32(1)
            parity = xp.arange(nof_symbols, dtype=xp.int32) & xp.int32(1)
            return (parity << xp.int32(1)) | bit_vals, nof_symbols

        if scheme == ModulationScheme.BPSK:
            return unpacked.astype(xp.int32) & xp.int32(1), nof_symbols

        return bits_to_uint(unpacked, bits_per_symbol).astype(xp.int32), nof_symbols

    def _modulate_gpu_cf(self, bits: xp.ndarray | BitBuffer, scheme: ModulationScheme) -> xp.ndarray:
        bits_per_symbol = scheme.bits_per_symbol
        is_pi_2 = 1 if scheme == ModulationScheme.PI_2_BPSK else 0
        table = self._tables[scheme]
        block_size = self._kernel_spec.block_size

        if isinstance(bits, BitBuffer):
            nof_bits = bits.length_bits
            if nof_bits % bits_per_symbol != 0:
                raise ValueError(
                    f"Input bit length {nof_bits} is not a multiple of bits_per_symbol {bits_per_symbol} for {scheme.label}."
                )
            nof_symbols = nof_bits // bits_per_symbol
            if nof_symbols == 0:
                return xp.empty(0, dtype=xp.complex64)
            packed = _as_contiguous_1d_uint8(bits.data)
            out = xp.empty(nof_symbols, dtype=xp.complex64)
            grid = ((nof_symbols + block_size - 1) // block_size,)
            self._gpu_kernels()["packed_cf"](
                grid,
                (block_size,),
                (
                    packed,
                    table.cf_table,
                    out,
                    np.int64(bits.bit_offset),
                    np.int32(nof_symbols),
                    np.int32(bits_per_symbol),
                    np.int32(is_pi_2),
                ),
            )
            return out

        unpacked = _as_contiguous_1d_uint8(bits)
        nof_bits = int(unpacked.size)
        if nof_bits % bits_per_symbol != 0:
            raise ValueError(
                f"Input bit length {nof_bits} is not a multiple of bits_per_symbol {bits_per_symbol} for {scheme.label}."
            )
        nof_symbols = nof_bits // bits_per_symbol
        if nof_symbols == 0:
            return xp.empty(0, dtype=xp.complex64)
        out = xp.empty(nof_symbols, dtype=xp.complex64)
        grid = ((nof_symbols + block_size - 1) // block_size,)
        self._gpu_kernels()["cf"](
            grid,
            (block_size,),
            (
                unpacked,
                table.cf_table,
                out,
                np.int32(nof_symbols),
                np.int32(bits_per_symbol),
                np.int32(is_pi_2),
            ),
        )
        return out

    def _modulate_gpu_ci8(self, bits: xp.ndarray | BitBuffer, scheme: ModulationScheme) -> QuantizedModulationResult:
        bits_per_symbol = scheme.bits_per_symbol
        is_pi_2 = 1 if scheme == ModulationScheme.PI_2_BPSK else 0
        table = self._tables[scheme]
        block_size = self._kernel_spec.block_size

        if isinstance(bits, BitBuffer):
            nof_bits = bits.length_bits
            if nof_bits % bits_per_symbol != 0:
                raise ValueError(
                    f"Input bit length {nof_bits} is not a multiple of bits_per_symbol {bits_per_symbol} for {scheme.label}."
                )
            nof_symbols = nof_bits // bits_per_symbol
            if nof_symbols == 0:
                return QuantizedModulationResult(
                    symbols_ci8=xp.empty((0, 2), dtype=xp.int8),
                    scaling=table.scaling,
                )
            packed = _as_contiguous_1d_uint8(bits.data)
            out = xp.empty((nof_symbols, 2), dtype=xp.int8)
            grid = ((nof_symbols + block_size - 1) // block_size,)
            self._gpu_kernels()["packed_ci8"](
                grid,
                (block_size,),
                (
                    packed,
                    table.ci8_table,
                    out,
                    np.int64(bits.bit_offset),
                    np.int32(nof_symbols),
                    np.int32(bits_per_symbol),
                    np.int32(is_pi_2),
                ),
            )
            return QuantizedModulationResult(symbols_ci8=out, scaling=table.scaling)

        unpacked = _as_contiguous_1d_uint8(bits)
        nof_bits = int(unpacked.size)
        if nof_bits % bits_per_symbol != 0:
            raise ValueError(
                f"Input bit length {nof_bits} is not a multiple of bits_per_symbol {bits_per_symbol} for {scheme.label}."
            )
        nof_symbols = nof_bits // bits_per_symbol
        if nof_symbols == 0:
            return QuantizedModulationResult(
                symbols_ci8=xp.empty((0, 2), dtype=xp.int8),
                scaling=table.scaling,
            )
        out = xp.empty((nof_symbols, 2), dtype=xp.int8)
        grid = ((nof_symbols + block_size - 1) // block_size,)
        self._gpu_kernels()["ci8"](
            grid,
            (block_size,),
            (
                unpacked,
                table.ci8_table,
                out,
                np.int32(nof_symbols),
                np.int32(bits_per_symbol),
                np.int32(is_pi_2),
            ),
        )
        return QuantizedModulationResult(symbols_ci8=out, scaling=table.scaling)

    def modulate(self, bits: xp.ndarray | BitBuffer, scheme: ModulationScheme) -> xp.ndarray:
        if backend.GPU:
            return self._modulate_gpu_cf(bits, scheme)
        indices, nof_symbols = self._prepare_indices(bits, scheme)
        if nof_symbols == 0:
            return xp.empty(0, dtype=xp.complex64)
        table = self._tables[scheme]
        return table.cf_table[indices]

    def modulate_ci8(self, bits: xp.ndarray | BitBuffer, scheme: ModulationScheme) -> QuantizedModulationResult:
        if backend.GPU:
            return self._modulate_gpu_ci8(bits, scheme)
        indices, nof_symbols = self._prepare_indices(bits, scheme)
        table = self._tables[scheme]
        if nof_symbols == 0:
            return QuantizedModulationResult(
                symbols_ci8=xp.empty((0, 2), dtype=xp.int8),
                scaling=table.scaling,
            )
        return QuantizedModulationResult(
            symbols_ci8=table.ci8_table[indices],
            scaling=table.scaling,
        )

    def get_constellation(self, scheme: ModulationScheme) -> xp.ndarray:
        table = self._tables[scheme]
        if scheme == ModulationScheme.PI_2_BPSK:
            return table.cf_table[:2].copy()
        return table.cf_table.copy()

    def get_pi_2_bpsk_constellations(self) -> tuple[xp.ndarray, xp.ndarray]:
        table = self._tables[ModulationScheme.PI_2_BPSK]
        return table.cf_table[:2].copy(), table.cf_table[2:4].copy()

    def get_ci8_constellation(self, scheme: ModulationScheme) -> xp.ndarray:
        table = self._tables[scheme]
        if scheme == ModulationScheme.PI_2_BPSK:
            return table.ci8_table[:2].copy()
        return table.ci8_table.copy()

    def get_scaling(self, scheme: ModulationScheme) -> float:
        return self._tables[scheme].scaling


def _default_modulation_mapper(config: ChannelModulationConfig | None = None) -> ModulationMapper:
    resolved = config if config is not None else ChannelModulationConfig()
    ctx_key = execution_context_key()
    return cache_registry.instances.get_or_create(
        (ctx_key, "modulation_mapper", resolved),
        lambda: ModulationMapper(config=resolved),
    )


def modulate(
    bits: xp.ndarray | BitBuffer,
    scheme: ModulationScheme,
    config: ChannelModulationConfig | None = None,
) -> xp.ndarray:
    return _default_modulation_mapper(config).modulate(bits, scheme)


def modulate_ci8(
    bits: xp.ndarray | BitBuffer,
    scheme: ModulationScheme,
    config: ChannelModulationConfig | None = None,
) -> QuantizedModulationResult:
    return _default_modulation_mapper(config).modulate_ci8(bits, scheme)
