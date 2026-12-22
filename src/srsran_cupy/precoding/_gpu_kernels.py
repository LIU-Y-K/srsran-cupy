# -*- coding: utf-8 -*-
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Fused cuBLAS-free CuPy RawKernels for Group 8 precoding and cbf16 quantization.

Lazy-loads CuPy strictly inside functions so `SRSRAN_CUPY_BACKEND=numpy` works
with zero CuPy dependency and satisfies repository backend-isolation guardrails.
"""

from functools import lru_cache
from typing import Any, Optional

_KERNEL_SOURCE = r"""
__device__ __forceinline__ float _f32_to_bf16(float val) {
    unsigned int u32 = __float_as_uint(val);
    if ((u32 & 0x7F800000u) == 0x7F800000u) {
        return __uint_as_float((u32 & 0x007FFFFFu) != 0u ? u32 : (u32 & 0xFFFF0000u));
    }
    unsigned int bias = 0x7FFFu + ((u32 >> 16) & 1u);
    return __uint_as_float((u32 + bias) & 0xFFFF0000u);
}

extern "C" __global__ void group8_float32_to_bf16(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = _f32_to_bf16(src[idx]);
    }
}

extern "C" __global__ void group8_apply_precoding(
    const float* __restrict__ x,      // (L, N) complex64 interleaved float pairs
    const float* __restrict__ w_lp,   // (L, P) complex64 interleaved float pairs
    float* __restrict__ y,            // (P, N) complex64 interleaved float pairs
    int nof_layers,
    int nof_ports,
    int nof_re,
    int quantize_cbf16
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nof_re) {
        return;
    }

    float xr[4];
    float xi[4];
    for (int l = 0; l < nof_layers; ++l) {
        int x_idx = (l * nof_re + r) * 2;
        xr[l] = x[x_idx];
        xi[l] = x[x_idx + 1];
    }

    for (int p = 0; p < nof_ports; ++p) {
        float acc_r = 0.0f;
        float acc_i = 0.0f;
        for (int l = 0; l < nof_layers; ++l) {
            int w_idx = (l * nof_ports + p) * 2;
            float wr = w_lp[w_idx];
            float wi = w_lp[w_idx + 1];
            acc_r += wr * xr[l] - wi * xi[l];
            acc_i += wr * xi[l] + wi * xr[l];
        }
        if (quantize_cbf16) {
            acc_r = _f32_to_bf16(acc_r);
            acc_i = _f32_to_bf16(acc_i);
        }
        int y_idx = (p * nof_re + r) * 2;
        y[y_idx] = acc_r;
        y[y_idx + 1] = acc_i;
    }
}

extern "C" __global__ void group8_apply_interleaved_c64_precoding(
    const float* __restrict__ x_interleaved, // (N, L) complex64 interleaved float pairs
    const float* __restrict__ w_lp,          // (L, P) complex64 interleaved float pairs
    float* __restrict__ y,                   // (P, N) complex64 interleaved float pairs
    int nof_layers,
    int nof_ports,
    int nof_re,
    int quantize_cbf16
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nof_re) {
        return;
    }

    float xr[4];
    float xi[4];
    int base = r * nof_layers * 2;
    for (int l = 0; l < nof_layers; ++l) {
        xr[l] = x_interleaved[base + l * 2];
        xi[l] = x_interleaved[base + l * 2 + 1];
    }

    for (int p = 0; p < nof_ports; ++p) {
        float acc_r = 0.0f;
        float acc_i = 0.0f;
        for (int l = 0; l < nof_layers; ++l) {
            int w_idx = (l * nof_ports + p) * 2;
            float wr = w_lp[w_idx];
            float wi = w_lp[w_idx + 1];
            acc_r += wr * xr[l] - wi * xi[l];
            acc_i += wr * xi[l] + wi * xr[l];
        }
        if (quantize_cbf16) {
            acc_r = _f32_to_bf16(acc_r);
            acc_i = _f32_to_bf16(acc_i);
        }
        int y_idx = (p * nof_re + r) * 2;
        y[y_idx] = acc_r;
        y[y_idx + 1] = acc_i;
    }
}

extern "C" __global__ void group8_apply_interleaved_ci8_precoding(
    const signed char* __restrict__ x_ci8, // (N * L, 2) int8
    const float* __restrict__ w_lp,        // (L, P) complex64 interleaved float pairs
    float* __restrict__ y,                 // (P, N) complex64 interleaved float pairs
    int nof_layers,
    int nof_ports,
    int nof_re,
    int quantize_cbf16
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nof_re) {
        return;
    }

    float xr[4];
    float xi[4];
    int base = r * nof_layers * 2;
    for (int l = 0; l < nof_layers; ++l) {
        xr[l] = static_cast<float>(x_ci8[base + l * 2]);
        xi[l] = static_cast<float>(x_ci8[base + l * 2 + 1]);
    }

    for (int p = 0; p < nof_ports; ++p) {
        float acc_r = 0.0f;
        float acc_i = 0.0f;
        for (int l = 0; l < nof_layers; ++l) {
            int w_idx = (l * nof_ports + p) * 2;
            float wr = w_lp[w_idx];
            float wi = w_lp[w_idx + 1];
            acc_r += wr * xr[l] - wi * xi[l];
            acc_i += wr * xi[l] + wi * xr[l];
        }
        if (quantize_cbf16) {
            acc_r = _f32_to_bf16(acc_r);
            acc_i = _f32_to_bf16(acc_i);
        }
        int y_idx = (p * nof_re + r) * 2;
        y[y_idx] = acc_r;
        y[y_idx + 1] = acc_i;
    }
}

extern "C" __global__ void group8_apply_precoding_multi_prg(
    const float* __restrict__ x,      // (L, N) complex64 interleaved float pairs
    const float* __restrict__ w_glp,  // (G, L, P) complex64 interleaved float pairs
    float* __restrict__ y,            // (P, N) complex64 interleaved float pairs
    int nof_layers,
    int nof_ports,
    int nof_re,
    int re_per_prg,
    int quantize_cbf16
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nof_re) {
        return;
    }

    int g = r / re_per_prg;
    int w_prg_offset = g * nof_layers * nof_ports;

    float xr[4];
    float xi[4];
    for (int l = 0; l < nof_layers; ++l) {
        int x_idx = (l * nof_re + r) * 2;
        xr[l] = x[x_idx];
        xi[l] = x[x_idx + 1];
    }

    for (int p = 0; p < nof_ports; ++p) {
        float acc_r = 0.0f;
        float acc_i = 0.0f;
        for (int l = 0; l < nof_layers; ++l) {
            int w_idx = (w_prg_offset + l * nof_ports + p) * 2;
            float wr = w_glp[w_idx];
            float wi = w_glp[w_idx + 1];
            acc_r += wr * xr[l] - wi * xi[l];
            acc_i += wr * xi[l] + wi * xr[l];
        }
        if (quantize_cbf16) {
            acc_r = _f32_to_bf16(acc_r);
            acc_i = _f32_to_bf16(acc_i);
        }
        int y_idx = (p * nof_re + r) * 2;
        y[y_idx] = acc_r;
        y[y_idx + 1] = acc_i;
    }
}
"""

_BLOCK_SIZE = 256


@lru_cache(maxsize=None)
def _get_kernels():
    import cupy as cp

    return (
        cp.RawKernel(_KERNEL_SOURCE, "group8_float32_to_bf16"),
        cp.RawKernel(_KERNEL_SOURCE, "group8_apply_precoding"),
        cp.RawKernel(_KERNEL_SOURCE, "group8_apply_interleaved_c64_precoding"),
        cp.RawKernel(_KERNEL_SOURCE, "group8_apply_interleaved_ci8_precoding"),
        cp.RawKernel(_KERNEL_SOURCE, "group8_apply_precoding_multi_prg"),
    )


def float32_to_bf16_fused_gpu(f32: Any) -> Any:
    """Single-kernel bfloat16 rounding on GPU for contiguous float32 array."""
    import cupy as cp

    n = int(f32.size)
    out = cp.empty_like(f32)
    if n == 0:
        return out
    kernel = _get_kernels()[0]
    grid = ((n + _BLOCK_SIZE - 1) // _BLOCK_SIZE,)
    kernel(grid, (_BLOCK_SIZE,), (f32, out, n))
    return out


def apply_precoding_fused_gpu(
    x: Any,
    w_lp: Any,
    nof_layers: int,
    nof_ports: int,
    nof_re: int,
    quantize_cbf16: bool,
    output: Optional[Any] = None,
) -> Any:
    """Single-kernel fused precoding (+ optional cbf16) on GPU."""
    import cupy as cp

    if not x.flags.c_contiguous:
        x = cp.ascontiguousarray(x, dtype=cp.complex64)
    if not w_lp.flags.c_contiguous:
        w_lp = cp.ascontiguousarray(w_lp, dtype=cp.complex64)

    direct_out = (
        output is not None
        and isinstance(output, cp.ndarray)
        and output.dtype == cp.complex64
        and output.flags.c_contiguous
    )
    y = output if direct_out else cp.empty((nof_ports, nof_re), dtype=cp.complex64)
    if nof_re > 0:
        kernel = _get_kernels()[1]
        grid = ((nof_re + _BLOCK_SIZE - 1) // _BLOCK_SIZE,)
        kernel(
            grid,
            (_BLOCK_SIZE,),
            (x, w_lp, y, int(nof_layers), int(nof_ports), int(nof_re), 1 if quantize_cbf16 else 0),
        )
    if output is not None and not direct_out:
        output[...] = y
        return output
    return y


def apply_interleaved_precoding_fused_gpu(
    x_in: Any,
    w_lp: Any,
    nof_layers: int,
    nof_ports: int,
    nof_re: int,
    quantize_cbf16: bool,
    is_ci8: bool,
    output: Optional[Any] = None,
) -> Any:
    """Single-kernel fused interleaved layer-map + precoding (+ optional cbf16) on GPU."""
    import cupy as cp

    if is_ci8:
        if not x_in.flags.c_contiguous:
            x_in = cp.ascontiguousarray(x_in, dtype=cp.int8)
        kernel = _get_kernels()[3]
    else:
        if not x_in.flags.c_contiguous:
            x_in = cp.ascontiguousarray(x_in, dtype=cp.complex64)
        kernel = _get_kernels()[2]

    if not w_lp.flags.c_contiguous:
        w_lp = cp.ascontiguousarray(w_lp, dtype=cp.complex64)

    direct_out = (
        output is not None
        and isinstance(output, cp.ndarray)
        and output.dtype == cp.complex64
        and output.flags.c_contiguous
    )
    y = output if direct_out else cp.empty((nof_ports, nof_re), dtype=cp.complex64)
    if nof_re > 0:
        grid = ((nof_re + _BLOCK_SIZE - 1) // _BLOCK_SIZE,)
        kernel(
            grid,
            (_BLOCK_SIZE,),
            (x_in, w_lp, y, int(nof_layers), int(nof_ports), int(nof_re), 1 if quantize_cbf16 else 0),
        )
    if output is not None and not direct_out:
        output[...] = y
        return output
    return y


def apply_multi_prg_precoding_fused_gpu(
    x: Any,
    w_glp: Any,
    nof_layers: int,
    nof_ports: int,
    nof_re: int,
    re_per_prg: int,
    quantize_cbf16: bool,
) -> Any:
    """Single-kernel fused multi-PRG precoding (+ optional cbf16) on GPU."""
    import cupy as cp

    if not x.flags.c_contiguous:
        x = cp.ascontiguousarray(x, dtype=cp.complex64)
    if not w_glp.flags.c_contiguous:
        w_glp = cp.ascontiguousarray(w_glp, dtype=cp.complex64)

    y = cp.empty((nof_ports, nof_re), dtype=cp.complex64)
    if nof_re > 0:
        kernel = _get_kernels()[4]
        grid = ((nof_re + _BLOCK_SIZE - 1) // _BLOCK_SIZE,)
        kernel(
            grid,
            (_BLOCK_SIZE,),
            (
                x,
                w_glp,
                y,
                int(nof_layers),
                int(nof_ports),
                int(nof_re),
                int(re_per_prg),
                1 if quantize_cbf16 else 0,
            ),
        )
    return y
