from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from srsran_cupy.common import backend
from srsran_cupy.common.backend import xp
from srsran_cupy.sequences import gold_bits

from ._cache import cache_registry, device_key, execution_context_key
from .bit_tools import BitBuffer, bit_pack
from .reference import gold_sequence_reference
from .types import GoldSequenceSpec


@dataclass(frozen=True)
class GoldKernelSpec:
    block_size: int = 256
    source: str = (
        'extern "C" {\n'
        "static __device__ __forceinline__ unsigned int gf2_apply_table("
        "unsigned int state, const unsigned int* table_row) {\n"
        "    unsigned int out = 0u;\n"
        "    unsigned int tmp = state;\n"
        "    while (tmp != 0u) {\n"
        "        int bit = __ffs(tmp) - 1;\n"
        "        out ^= table_row[bit];\n"
        "        tmp &= (tmp - 1u);\n"
        "    }\n"
        "    return out;\n"
        "}\n"
        "static __device__ __forceinline__ unsigned int gold_word32("
        "unsigned int x1_init, unsigned int x2_init, "
        "unsigned long long steps, int max_pow2, "
        "const unsigned int* x1_tables, const unsigned int* x2_tables) {\n"
        "    unsigned int x1 = x1_init;\n"
        "    unsigned int x2 = x2_init;\n"
        "    unsigned long long max_step = 1ULL << (max_pow2 - 1);\n"
        "    int top_row = (max_pow2 - 1) * 31;\n"
        "    while (steps >= max_step) {\n"
        "        x1 = gf2_apply_table(x1, x1_tables + top_row);\n"
        "        x2 = gf2_apply_table(x2, x2_tables + top_row);\n"
        "        steps -= max_step;\n"
        "    }\n"
        "    for (int p = 0; p < max_pow2; ++p) {\n"
        "        if ((steps >> p) & 1ULL) {\n"
        "            int row = p * 31;\n"
        "            x1 = gf2_apply_table(x1, x1_tables + row);\n"
        "            x2 = gf2_apply_table(x2, x2_tables + row);\n"
        "        }\n"
        "    }\n"
        "    unsigned int out28 = (x1 ^ x2) & 0x0FFFFFFFu;\n"
        "    unsigned int x1_new = (x1 ^ (x1 >> 3)) & 0x0FFFFFFFu;\n"
        "    unsigned int x2_new = (x2 ^ (x2 >> 1) ^ (x2 >> 2) ^ (x2 >> 3)) & 0x0FFFFFFFu;\n"
        "    unsigned int x1_next = (x1 >> 28) | (x1_new << 3);\n"
        "    unsigned int x2_next = (x2 >> 28) | (x2_new << 3);\n"
        "    unsigned int out4 = (x1_next ^ x2_next) & 0xFu;\n"
        "    return out28 | (out4 << 28);\n"
        "}\n"
        "__global__ void gold_generate_bits("
        "unsigned char* out, unsigned long long length, "
        "unsigned int x1_init, unsigned int x2_init, "
        "unsigned long long base_steps, int max_pow2, "
        "const unsigned int* x1_tables, const unsigned int* x2_tables) {\n"
        "    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    unsigned long long start = tid * 32ULL;\n"
        "    if (start >= length) return;\n"
        "    unsigned int word = gold_word32("
        "x1_init, x2_init, base_steps + start, max_pow2, x1_tables, x2_tables);\n"
        "    unsigned long long limit = length - start;\n"
        "    unsigned int count = (limit < 32ULL) ? (unsigned int)limit : 32u;\n"
        "    for (unsigned int i = 0u; i < count; ++i) {\n"
        "        out[start + i] = (unsigned char)((word >> i) & 1u);\n"
        "    }\n"
        "}\n"
        "__global__ void gold_generate_packed("
        "unsigned char* out, unsigned long long length_bits, unsigned long long nof_bytes, "
        "unsigned int x1_init, unsigned int x2_init, "
        "unsigned long long base_steps, int max_pow2, "
        "const unsigned int* x1_tables, const unsigned int* x2_tables) {\n"
        "    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    unsigned long long start_byte = tid * 4ULL;\n"
        "    if (start_byte >= nof_bytes) return;\n"
        "    unsigned long long start_bit = tid * 32ULL;\n"
        "    unsigned int word = gold_word32("
        "x1_init, x2_init, base_steps + start_bit, max_pow2, x1_tables, x2_tables);\n"
        "    for (unsigned int b = 0u; b < 4u; ++b) {\n"
        "        unsigned long long byte_idx = start_byte + b;\n"
        "        if (byte_idx >= nof_bytes) break;\n"
        "        unsigned int chunk = (word >> (b * 8u)) & 0xFFu;\n"
        "        unsigned int rev = __brev(chunk) >> 24;\n"
        "        unsigned long long bit_end = (byte_idx + 1ULL) * 8ULL;\n"
        "        if (bit_end > length_bits) {\n"
        "            unsigned int valid = (unsigned int)(length_bits - byte_idx * 8ULL);\n"
        "            rev &= (0xFFu << (8u - valid)) & 0xFFu;\n"
        "        }\n"
        "        out[byte_idx] = (unsigned char)rev;\n"
        "    }\n"
        "}\n"
        "__global__ void gold_xor_unpacked("
        "const unsigned char* inp, unsigned char* out, unsigned long long length, "
        "unsigned int x1_init, unsigned int x2_init, "
        "unsigned long long base_steps, int max_pow2, "
        "const unsigned int* x1_tables, const unsigned int* x2_tables) {\n"
        "    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    unsigned long long start = tid * 32ULL;\n"
        "    if (start >= length) return;\n"
        "    unsigned int word = gold_word32("
        "x1_init, x2_init, base_steps + start, max_pow2, x1_tables, x2_tables);\n"
        "    unsigned long long limit = length - start;\n"
        "    unsigned int count = (limit < 32ULL) ? (unsigned int)limit : 32u;\n"
        "    for (unsigned int i = 0u; i < count; ++i) {\n"
        "        unsigned char bit = (unsigned char)((word >> i) & 1u);\n"
        "        out[start + i] = (unsigned char)((inp[start + i] & 1u) ^ bit);\n"
        "    }\n"
        "}\n"
        "__global__ void gold_xor_soft("
        "const signed char* inp, signed char* out, unsigned long long length, "
        "unsigned int x1_init, unsigned int x2_init, "
        "unsigned long long base_steps, int max_pow2, "
        "const unsigned int* x1_tables, const unsigned int* x2_tables) {\n"
        "    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    unsigned long long start = tid * 32ULL;\n"
        "    if (start >= length) return;\n"
        "    unsigned int word = gold_word32("
        "x1_init, x2_init, base_steps + start, max_pow2, x1_tables, x2_tables);\n"
        "    unsigned long long limit = length - start;\n"
        "    unsigned int count = (limit < 32ULL) ? (unsigned int)limit : 32u;\n"
        "    for (unsigned int i = 0u; i < count; ++i) {\n"
        "        signed char v = inp[start + i];\n"
        "        if (v == (signed char)-128) v = (signed char)-127;\n"
        "        unsigned int flip = (word >> i) & 1u;\n"
        "        out[start + i] = flip ? (signed char)(-v) : v;\n"
        "    }\n"
        "}\n"
        "__global__ void gold_xor_bits_seq("
        "const unsigned char* __restrict__ inp, const unsigned char* __restrict__ seq, "
        "unsigned char* __restrict__ out, unsigned long long length) {\n"
        "    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    if (idx >= length) return;\n"
        "    out[idx] = (unsigned char)((inp[idx] & 1u) ^ (seq[idx] & 1u));\n"
        "}\n"
        "__global__ void gold_xor_soft_seq("
        "const signed char* __restrict__ inp, const unsigned char* __restrict__ seq, "
        "signed char* __restrict__ out, unsigned long long length) {\n"
        "    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    if (idx >= length) return;\n"
        "    signed char v = inp[idx];\n"
        "    if (v == (signed char)-128) v = (signed char)-127;\n"
        "    out[idx] = (seq[idx] & 1u) ? (signed char)(-v) : v;\n"
        "}\n"
        "}\n"
    )


class GoldCudaKernels:
    @staticmethod
    def build_kernels() -> dict:
        spec = GoldKernelSpec()

        def _compile() -> dict:
            import cupy

            module = cupy.RawModule(code=spec.source)
            return {
                "generate_bits": module.get_function("gold_generate_bits"),
                "generate_packed": module.get_function("gold_generate_packed"),
                "xor_unpacked": module.get_function("gold_xor_unpacked"),
                "xor_soft": module.get_function("gold_xor_soft"),
                "xor_bits_seq": module.get_function("gold_xor_bits_seq"),
                "xor_soft_seq": module.get_function("gold_xor_soft_seq"),
            }

        return cache_registry.kernels.get_or_create((device_key(), "gold_kernels"), _compile)


def _step_gold_once(state: int, reg_bits: int, is_x2: bool) -> int:
    if is_x2:
        new_bit = ((state >> 3) ^ (state >> 2) ^ (state >> 1) ^ state) & 1
    else:
        new_bit = ((state >> 3) ^ state) & 1
    return (state >> 1) | (new_bit << (reg_bits - 1))


def _apply_table_host(state: int, row: np.ndarray) -> int:
    out = 0
    tmp = state
    bit = 0
    while tmp:
        if tmp & 1:
            out ^= int(row[bit])
        tmp >>= 1
        bit += 1
    return out


def _build_host_jump_table(reg_bits: int, max_pow2: int, is_x2: bool) -> np.ndarray:
    tables = np.zeros((max_pow2, reg_bits), dtype=np.uint32)
    for j in range(reg_bits):
        tables[0, j] = np.uint32(_step_gold_once(1 << j, reg_bits, is_x2))
    for p in range(1, max_pow2):
        prev = tables[p - 1]
        for j in range(reg_bits):
            tables[p, j] = np.uint32(_apply_table_host(int(prev[j]), prev))
    return np.ascontiguousarray(tables.ravel(), dtype=np.uint32)


def _get_device_jump_tables(reg_bits: int, max_pow2: int) -> tuple[xp.ndarray, xp.ndarray]:
    ctx_key = execution_context_key()

    def _materialize() -> tuple[xp.ndarray, xp.ndarray]:
        x1_host, x2_host = cache_registry.host_tables.get_or_create(
            ("gold_host_tables", reg_bits, max_pow2),
            lambda: (
                _build_host_jump_table(reg_bits, max_pow2, is_x2=False),
                _build_host_jump_table(reg_bits, max_pow2, is_x2=True),
            ),
        )
        return (
            xp.ascontiguousarray(xp.asarray(x1_host, dtype=xp.uint32)),
            xp.ascontiguousarray(xp.asarray(x2_host, dtype=xp.uint32)),
        )

    return cache_registry.device_tables.get_or_create(
        (ctx_key, "gold_device_tables", reg_bits, max_pow2),
        _materialize,
    )


def _as_contiguous_1d(arr, dtype):
    if isinstance(arr, xp.ndarray) and arr.dtype == dtype and arr.ndim == 1 and arr.flags.c_contiguous:
        return arr
    return xp.ascontiguousarray(xp.asarray(arr, dtype=dtype).ravel(), dtype=dtype)


class GoldSequenceGenerator:
    def __init__(self, spec: GoldSequenceSpec = GoldSequenceSpec()) -> None:
        if spec.bits_per_thread != 32:
            raise ValueError(f"bits_per_thread must be 32 to match the CUDA kernels, got {spec.bits_per_thread}")
        if spec.register_bits != 31:
            raise ValueError(f"register_bits must be 31 for the TS 38.211 Gold sequence, got {spec.register_bits}")
        if not 1 <= spec.max_jump_pow2 <= 63:
            raise ValueError(f"max_jump_pow2 must be in [1, 63], got {spec.max_jump_pow2}")
        self._spec = spec
        self._block_size = GoldKernelSpec().block_size
        self._x1_tables = None
        self._x2_tables = None
        self._kernels = None
        if backend.GPU:
            self._x1_tables, self._x2_tables = _get_device_jump_tables(
                spec.register_bits,
                spec.max_jump_pow2,
            )
            self._kernels = GoldCudaKernels.build_kernels()

    @property
    def spec(self) -> GoldSequenceSpec:
        return self._spec

    def _host_bits(self, c_init: int, length: int, offset: int) -> np.ndarray:
        masked = int(c_init) & self._spec.state_mask
        shifted = offset + self._spec.nc_skip - 1600
        if shifted >= 0:
            return gold_bits(masked, length, shifted)
        return gold_sequence_reference(masked, length, offset=offset, nc_skip=self._spec.nc_skip)

    def _grid_for_threads(self, nof_threads: int) -> tuple[int]:
        return ((nof_threads + self._block_size - 1) // self._block_size,)

    def generate_bits(self, c_init: int, length: int, offset: int = 0) -> xp.ndarray:
        if length < 0:
            raise ValueError(f"length must be non-negative, got {length}")
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}")
        if length == 0:
            return xp.empty(0, dtype=xp.uint8)
        if not backend.GPU:
            return self._host_bits(c_init, length, offset)
        out = xp.empty(length, dtype=xp.uint8)
        nof_threads = (length + self._spec.bits_per_thread - 1) // self._spec.bits_per_thread
        base_steps = np.uint64(self._spec.nc_skip + offset)
        x1_init = np.uint32(1)
        x2_init = np.uint32(int(c_init) & self._spec.state_mask)
        self._kernels["generate_bits"](
            self._grid_for_threads(nof_threads),
            (self._block_size,),
            (
                out,
                np.uint64(length),
                x1_init,
                x2_init,
                base_steps,
                np.int32(self._spec.max_jump_pow2),
                self._x1_tables,
                self._x2_tables,
            ),
        )
        return out

    def generate_packed(self, c_init: int, length_bits: int, offset: int = 0) -> BitBuffer:
        if length_bits < 0:
            raise ValueError(f"length_bits must be non-negative, got {length_bits}")
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}")
        if length_bits == 0:
            return BitBuffer(data=xp.empty(0, dtype=xp.uint8), length_bits=0, bit_offset=0)
        if not backend.GPU:
            return BitBuffer(data=bit_pack(self._host_bits(c_init, length_bits, offset)), length_bits=length_bits)
        nof_bytes = (length_bits + 7) // 8
        out = xp.empty(nof_bytes, dtype=xp.uint8)
        nof_threads = (nof_bytes + 3) // 4
        base_steps = np.uint64(self._spec.nc_skip + offset)
        x1_init = np.uint32(1)
        x2_init = np.uint32(int(c_init) & self._spec.state_mask)
        self._kernels["generate_packed"](
            self._grid_for_threads(nof_threads),
            (self._block_size,),
            (
                out,
                np.uint64(length_bits),
                np.uint64(nof_bytes),
                x1_init,
                x2_init,
                base_steps,
                np.int32(self._spec.max_jump_pow2),
                self._x1_tables,
                self._x2_tables,
            ),
        )
        return BitBuffer(data=out, length_bits=length_bits, bit_offset=0)

    def apply_xor_unpacked(self, bits: xp.ndarray, c_init: int, offset: int = 0) -> xp.ndarray:
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}")
        arr = _as_contiguous_1d(bits, xp.uint8)
        length = int(arr.size)
        if length == 0:
            return xp.empty(0, dtype=xp.uint8)
        if not backend.GPU:
            return xp.bitwise_xor(arr & xp.uint8(1), self._host_bits(c_init, length, offset)).astype(xp.uint8)
        out = xp.empty(length, dtype=xp.uint8)
        nof_threads = (length + self._spec.bits_per_thread - 1) // self._spec.bits_per_thread
        base_steps = np.uint64(self._spec.nc_skip + offset)
        x1_init = np.uint32(1)
        x2_init = np.uint32(int(c_init) & self._spec.state_mask)
        self._kernels["xor_unpacked"](
            self._grid_for_threads(nof_threads),
            (self._block_size,),
            (
                arr,
                out,
                np.uint64(length),
                x1_init,
                x2_init,
                base_steps,
                np.int32(self._spec.max_jump_pow2),
                self._x1_tables,
                self._x2_tables,
            ),
        )
        return out

    def apply_xor_packed(self, bit_buf: BitBuffer, c_init: int, offset: int = 0) -> BitBuffer:
        if bit_buf.length_bits == 0:
            return BitBuffer(data=xp.empty(0, dtype=xp.uint8), length_bits=0, bit_offset=0)
        aligned = bit_buf.to_packed_aligned()
        seq_buf = self.generate_packed(c_init, bit_buf.length_bits, offset=offset)
        xored = xp.bitwise_xor(aligned, seq_buf.data).astype(xp.uint8, copy=False)
        return BitBuffer(data=xored, length_bits=bit_buf.length_bits, bit_offset=0)

    def apply_xor_soft(self, soft_bits: xp.ndarray, c_init: int, offset: int = 0) -> xp.ndarray:
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}")
        arr = _as_contiguous_1d(soft_bits, xp.int8)
        length = int(arr.size)
        if length == 0:
            return xp.empty(0, dtype=xp.int8)
        if not backend.GPU:
            safe = xp.maximum(arr, xp.int8(-127))
            flip = self._host_bits(c_init, length, offset) != 0
            return xp.where(flip, -safe, safe).astype(xp.int8)
        out = xp.empty(length, dtype=xp.int8)
        nof_threads = (length + self._spec.bits_per_thread - 1) // self._spec.bits_per_thread
        base_steps = np.uint64(self._spec.nc_skip + offset)
        x1_init = np.uint32(1)
        x2_init = np.uint32(int(c_init) & self._spec.state_mask)
        self._kernels["xor_soft"](
            self._grid_for_threads(nof_threads),
            (self._block_size,),
            (
                arr,
                out,
                np.uint64(length),
                x1_init,
                x2_init,
                base_steps,
                np.int32(self._spec.max_jump_pow2),
                self._x1_tables,
                self._x2_tables,
            ),
        )
        return out

    def apply_xor_bits_sequence(self, bits: xp.ndarray, sequence: xp.ndarray) -> xp.ndarray:
        arr = _as_contiguous_1d(bits, xp.uint8)
        seq = _as_contiguous_1d(sequence, xp.uint8)
        length = int(arr.size)
        if int(seq.size) != length:
            raise ValueError(f"Sequence length {seq.size} does not match bits length {arr.size}")
        if length == 0:
            return xp.empty(0, dtype=xp.uint8)
        if not backend.GPU:
            return xp.bitwise_xor(arr & xp.uint8(1), seq & xp.uint8(1)).astype(xp.uint8, copy=False)
        out = xp.empty(length, dtype=xp.uint8)
        self._kernels["xor_bits_seq"](
            self._grid_for_threads(length),
            (self._block_size,),
            (arr, seq, out, np.uint64(length)),
        )
        return out

    def apply_xor_soft_sequence(self, soft_bits: xp.ndarray, sequence: xp.ndarray) -> xp.ndarray:
        arr = _as_contiguous_1d(soft_bits, xp.int8)
        seq = _as_contiguous_1d(sequence, xp.uint8)
        length = int(arr.size)
        if int(seq.size) != length:
            raise ValueError(f"Sequence length {seq.size} does not match soft_bits length {arr.size}")
        if length == 0:
            return xp.empty(0, dtype=xp.int8)
        if not backend.GPU:
            safe = xp.maximum(arr, xp.int8(-127))
            return xp.where((seq & xp.uint8(1)) != 0, -safe, safe).astype(xp.int8)
        out = xp.empty(length, dtype=xp.int8)
        self._kernels["xor_soft_seq"](
            self._grid_for_threads(length),
            (self._block_size,),
            (arr, seq, out, np.uint64(length)),
        )
        return out


class Scrambler:
    def __init__(self, generator: GoldSequenceGenerator | None = None) -> None:
        self._generator = generator if generator is not None else GoldSequenceGenerator()

    @property
    def generator(self) -> GoldSequenceGenerator:
        return self._generator

    def scramble_bits(
        self,
        bits: xp.ndarray,
        c_init: int | None = None,
        offset: int = 0,
        sequence: xp.ndarray | None = None,
    ) -> xp.ndarray:
        if (c_init is None) == (sequence is None):
            raise ValueError("Provide exactly one of c_init or sequence")
        if sequence is not None:
            return self._generator.apply_xor_bits_sequence(bits, sequence)
        return self._generator.apply_xor_unpacked(bits, int(c_init), offset=offset)

    def scramble_packed(
        self,
        bit_buf: BitBuffer,
        c_init: int | None = None,
        offset: int = 0,
        sequence: xp.ndarray | BitBuffer | None = None,
    ) -> BitBuffer:
        if (c_init is None) == (sequence is None):
            raise ValueError("Provide exactly one of c_init or sequence")
        if sequence is not None:
            if bit_buf.length_bits == 0:
                seq_len = sequence.length_bits if isinstance(sequence, BitBuffer) else int(xp.asarray(sequence).size)
                if seq_len != 0:
                    raise ValueError(f"Sequence length {seq_len} does not match empty BitBuffer")
                return BitBuffer(data=xp.empty(0, dtype=xp.uint8), length_bits=0, bit_offset=0)
            aligned = bit_buf.to_packed_aligned()
            if isinstance(sequence, BitBuffer):
                if sequence.length_bits != bit_buf.length_bits:
                    raise ValueError(
                        f"Sequence BitBuffer length {sequence.length_bits} != {bit_buf.length_bits}"
                    )
                seq_packed = sequence.to_packed_aligned()
            else:
                seq_arr = xp.asarray(sequence, dtype=xp.uint8).ravel()
                if int(seq_arr.size) != bit_buf.length_bits:
                    raise ValueError(f"Sequence length {seq_arr.size} != {bit_buf.length_bits}")
                seq_packed = bit_pack(seq_arr, offset=0)
            xored = xp.bitwise_xor(aligned, seq_packed).astype(xp.uint8, copy=False)
            return BitBuffer(data=xored, length_bits=bit_buf.length_bits, bit_offset=0)
        return self._generator.apply_xor_packed(bit_buf, int(c_init), offset=offset)


class Descrambler:
    def __init__(self, generator: GoldSequenceGenerator | None = None) -> None:
        self._generator = generator if generator is not None else GoldSequenceGenerator()
        self._scrambler = Scrambler(self._generator)

    @property
    def generator(self) -> GoldSequenceGenerator:
        return self._generator

    def descramble_soft(
        self,
        soft_bits: xp.ndarray,
        c_init: int | None = None,
        offset: int = 0,
        sequence: xp.ndarray | None = None,
    ) -> xp.ndarray:
        if (c_init is None) == (sequence is None):
            raise ValueError("Provide exactly one of c_init or sequence")
        if sequence is not None:
            return self._generator.apply_xor_soft_sequence(soft_bits, sequence)
        return self._generator.apply_xor_soft(soft_bits, int(c_init), offset=offset)

    def descramble_bits(
        self,
        bits: xp.ndarray,
        c_init: int | None = None,
        offset: int = 0,
        sequence: xp.ndarray | None = None,
    ) -> xp.ndarray:
        return self._scrambler.scramble_bits(bits, c_init=c_init, offset=offset, sequence=sequence)

    def descramble_packed(
        self,
        bit_buf: BitBuffer,
        c_init: int | None = None,
        offset: int = 0,
        sequence: xp.ndarray | BitBuffer | None = None,
    ) -> BitBuffer:
        return self._scrambler.scramble_packed(bit_buf, c_init=c_init, offset=offset, sequence=sequence)


def _default_gold_generator(spec: GoldSequenceSpec = GoldSequenceSpec()) -> GoldSequenceGenerator:
    ctx_key = execution_context_key()
    return cache_registry.instances.get_or_create(
        (ctx_key, "gold_generator", spec),
        lambda: GoldSequenceGenerator(spec=spec),
    )


def _default_scrambler(spec: GoldSequenceSpec = GoldSequenceSpec()) -> Scrambler:
    ctx_key = execution_context_key()
    return cache_registry.instances.get_or_create(
        (ctx_key, "scrambler", spec),
        lambda: Scrambler(generator=_default_gold_generator(spec)),
    )


def _default_descrambler(spec: GoldSequenceSpec = GoldSequenceSpec()) -> Descrambler:
    ctx_key = execution_context_key()
    return cache_registry.instances.get_or_create(
        (ctx_key, "descrambler", spec),
        lambda: Descrambler(generator=_default_gold_generator(spec)),
    )


def gold_sequence(
    c_init: int,
    length: int,
    offset: int = 0,
    packed: bool = False,
    spec: GoldSequenceSpec = GoldSequenceSpec(),
) -> xp.ndarray | BitBuffer:
    generator = _default_gold_generator(spec)
    if packed:
        return generator.generate_packed(c_init, length, offset=offset)
    return generator.generate_bits(c_init, length, offset=offset)


def scramble_bits(
    bits: xp.ndarray,
    c_init: int | None = None,
    offset: int = 0,
    sequence: xp.ndarray | None = None,
    spec: GoldSequenceSpec = GoldSequenceSpec(),
) -> xp.ndarray:
    return _default_scrambler(spec).scramble_bits(bits, c_init=c_init, offset=offset, sequence=sequence)


def scramble_packed(
    bit_buf: BitBuffer,
    c_init: int | None = None,
    offset: int = 0,
    sequence: xp.ndarray | BitBuffer | None = None,
    spec: GoldSequenceSpec = GoldSequenceSpec(),
) -> BitBuffer:
    return _default_scrambler(spec).scramble_packed(bit_buf, c_init=c_init, offset=offset, sequence=sequence)


def descramble_soft(
    soft_bits: xp.ndarray,
    c_init: int | None = None,
    offset: int = 0,
    sequence: xp.ndarray | None = None,
    spec: GoldSequenceSpec = GoldSequenceSpec(),
) -> xp.ndarray:
    return _default_descrambler(spec).descramble_soft(soft_bits, c_init=c_init, offset=offset, sequence=sequence)


def descramble_bits(
    bits: xp.ndarray,
    c_init: int | None = None,
    offset: int = 0,
    sequence: xp.ndarray | None = None,
    spec: GoldSequenceSpec = GoldSequenceSpec(),
) -> xp.ndarray:
    return _default_descrambler(spec).descramble_bits(bits, c_init=c_init, offset=offset, sequence=sequence)


def descramble_packed(
    bit_buf: BitBuffer,
    c_init: int | None = None,
    offset: int = 0,
    sequence: xp.ndarray | BitBuffer | None = None,
    spec: GoldSequenceSpec = GoldSequenceSpec(),
) -> BitBuffer:
    return _default_descrambler(spec).descramble_packed(bit_buf, c_init=c_init, offset=offset, sequence=sequence)


def compute_pdsch_c_init(rnti: int, n_id: int, q: int = 0) -> int:
    return (((int(rnti) & 0xFFFF) << 15) + ((int(q) & 1) << 14) + (int(n_id) & 0x3FF)) & 0x7FFFFFFF


def compute_pusch_c_init(rnti: int, n_id: int, n_rapid: int | None = None) -> int:
    if n_rapid is not None:
        return (
            ((int(rnti) & 0xFFFF) << 16) + ((int(n_rapid) & 0x3F) << 10) + (int(n_id) & 0x3FF)
        ) & 0x7FFFFFFF
    return (((int(rnti) & 0xFFFF) << 15) + (int(n_id) & 0x3FF)) & 0x7FFFFFFF


def compute_pdcch_c_init(n_rnti: int, n_id: int) -> int:
    return (((int(n_rnti) & 0xFFFF) << 16) + (int(n_id) & 0xFFFF)) & 0x7FFFFFFF


def compute_pucch_c_init(rnti: int, n_id: int) -> int:
    return (((int(rnti) & 0xFFFF) << 15) + (int(n_id) & 0x3FF)) & 0x7FFFFFFF


def compute_pbch_c_init(phys_cell_id: int) -> int:
    return int(phys_cell_id) & 0x7FFFFFFF


def compute_pbch_offset(ssb_idx: int, m_bit: int = 864, l_max: int = 8) -> int:
    mask = 0x3 if l_max == 4 else 0x7
    return (int(ssb_idx) & mask) * int(m_bit)
