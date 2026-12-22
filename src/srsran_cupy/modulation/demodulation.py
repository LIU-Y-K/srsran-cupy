from __future__ import annotations

from dataclasses import dataclass, fields
import math

import numpy as np

from srsran_cupy.common import backend
from srsran_cupy.common.backend import xp

from ._cache import cache_registry, device_key, execution_context_key
from .llr_tools import hard_decision
from .types import ChannelModulationConfig, HardDecisionResult, ModulationScheme


@dataclass(frozen=True)
class Qam64DemodParams:
    slope_01: np.ndarray
    intercept_01: np.ndarray
    slope_23: np.ndarray
    intercept_23: np.ndarray
    slope_45: np.ndarray
    intercept_45: np.ndarray


@dataclass(frozen=True)
class Qam256DemodParams:
    slope_01: np.ndarray
    intercept_01: np.ndarray
    slope_23: np.ndarray
    intercept_23: np.ndarray
    slope_45: np.ndarray
    intercept_45: np.ndarray
    slope_67: np.ndarray
    intercept_67: np.ndarray


@dataclass(frozen=True)
class DemodulationKernelSpec:
    block_size: int = 256
    source: str = (
        "extern \"C\" {\n"
        "static __device__ __forceinline__ signed char quantize_llr_device(\n"
        "    float l_value, float range_limit, float llr_max_f) {\n"
        "  if (isnan(l_value)) {\n"
        "    return (signed char)0;\n"
        "  }\n"
        "  float clipped = fminf(fmaxf(l_value, -range_limit), range_limit);\n"
        "  float scaled = __fmul_rn(__fdiv_rn(clipped, range_limit), llr_max_f);\n"
        "  int rounded = (int)roundf(scaled);\n"
        "  int max_i = (int)llr_max_f;\n"
        "  if (rounded > max_i) {\n"
        "    rounded = max_i;\n"
        "  } else if (rounded < -max_i) {\n"
        "    rounded = -max_i;\n"
        "  }\n"
        "  return (signed char)rounded;\n"
        "}\n"
        "\n"
        "static __device__ __forceinline__ float interval_llr_device(\n"
        "    float value,\n"
        "    float rcp_noise,\n"
        "    float interval_width,\n"
        "    int nof_intervals,\n"
        "    const float* slopes,\n"
        "    const float* intercepts,\n"
        "    float near_zero_thr) {\n"
        "  if (isnan(value) || fabsf(value) <= near_zero_thr) {\n"
        "    return 0.0f;\n"
        "  }\n"
        "  int idx;\n"
        "  if (isinf(value)) {\n"
        "    idx = (value > 0.0f) ? (nof_intervals - 1) : 0;\n"
        "  } else {\n"
        "    float floored = floorf(value / interval_width);\n"
        "    int half = nof_intervals >> 1;\n"
        "    float min_f = (float)(-half);\n"
        "    float max_f = (float)(nof_intervals - 1 - half);\n"
        "    if (floored < min_f) {\n"
        "      idx = 0;\n"
        "    } else if (floored > max_f) {\n"
        "      idx = nof_intervals - 1;\n"
        "    } else {\n"
        "      idx = (int)floored + half;\n"
        "    }\n"
        "  }\n"
        "  return (slopes[idx] * value + intercepts[idx]) * rcp_noise;\n"
        "}\n"
        "\n"
        "__global__ void demod_bpsk_kernel(\n"
        "    const float* symbols_ri,\n"
        "    const float* noise_vars,\n"
        "    signed char* out_llrs,\n"
        "    int nof_symbols,\n"
        "    float range_limit,\n"
        "    float llr_max_f) {\n"
        "  int idx = blockDim.x * blockIdx.x + threadIdx.x;\n"
        "  if (idx >= nof_symbols) {\n"
        "    return;\n"
        "  }\n"
        "  float noise_var = noise_vars[idx];\n"
        "  if (!(noise_var > 0.0f) || !isfinite(noise_var)) {\n"
        "    out_llrs[idx] = (signed char)0;\n"
        "    return;\n"
        "  }\n"
        "  float re = symbols_ri[2 * idx];\n"
        "  float im = symbols_ri[2 * idx + 1];\n"
        "  float gain = 2.0f * 1.4142135623730950488f;\n"
        "  float l_value = gain * (re + im) / noise_var;\n"
        "  out_llrs[idx] = quantize_llr_device(l_value, range_limit, llr_max_f);\n"
        "}\n"
        "\n"
        "__global__ void demod_pi_2_bpsk_kernel(\n"
        "    const float* symbols_ri,\n"
        "    const float* noise_vars,\n"
        "    signed char* out_llrs,\n"
        "    int nof_symbols,\n"
        "    float range_limit,\n"
        "    float llr_max_f) {\n"
        "  int idx = blockDim.x * blockIdx.x + threadIdx.x;\n"
        "  if (idx >= nof_symbols) {\n"
        "    return;\n"
        "  }\n"
        "  float noise_var = noise_vars[idx];\n"
        "  if (!(noise_var > 0.0f) || !isfinite(noise_var)) {\n"
        "    out_llrs[idx] = (signed char)0;\n"
        "    return;\n"
        "  }\n"
        "  float re = symbols_ri[2 * idx];\n"
        "  float im = symbols_ri[2 * idx + 1];\n"
        "  float sum_ri = ((idx & 1) == 0) ? (re + im) : (im - re);\n"
        "  float gain = 2.0f * 1.4142135623730950488f;\n"
        "  float l_value = gain * sum_ri / noise_var;\n"
        "  out_llrs[idx] = quantize_llr_device(l_value, range_limit, llr_max_f);\n"
        "}\n"
        "\n"
        "__global__ void demod_qpsk_kernel(\n"
        "    const float* symbols_ri,\n"
        "    const float* noise_vars,\n"
        "    signed char* out_llrs,\n"
        "    int nof_symbols,\n"
        "    float range_limit,\n"
        "    float llr_max_f) {\n"
        "  int idx = blockDim.x * blockIdx.x + threadIdx.x;\n"
        "  if (idx >= nof_symbols) {\n"
        "    return;\n"
        "  }\n"
        "  int base = 2 * idx;\n"
        "  float noise_var = noise_vars[idx];\n"
        "  if (!(noise_var > 0.0f) || !isfinite(noise_var)) {\n"
        "    out_llrs[base] = (signed char)0;\n"
        "    out_llrs[base + 1] = (signed char)0;\n"
        "    return;\n"
        "  }\n"
        "  float rcp_noise = 1.0f / noise_var;\n"
        "  float gain = 2.0f * 1.4142135623730950488f;\n"
        "  float re = symbols_ri[base];\n"
        "  float im = symbols_ri[base + 1];\n"
        "  out_llrs[base] = quantize_llr_device(gain * re * rcp_noise, range_limit, llr_max_f);\n"
        "  out_llrs[base + 1] = quantize_llr_device(gain * im * rcp_noise, range_limit, llr_max_f);\n"
        "}\n"
        "\n"
        "__global__ void demod_qam16_kernel(\n"
        "    const float* symbols_ri,\n"
        "    const float* noise_vars,\n"
        "    signed char* out_llrs,\n"
        "    int nof_symbols,\n"
        "    float range_limit,\n"
        "    float llr_max_f,\n"
        "    float near_zero_thr) {\n"
        "  int idx = blockDim.x * blockIdx.x + threadIdx.x;\n"
        "  if (idx >= nof_symbols) {\n"
        "    return;\n"
        "  }\n"
        "  int base = 4 * idx;\n"
        "  float noise_var = noise_vars[idx];\n"
        "  if (!(noise_var > 0.0f) || !isfinite(noise_var)) {\n"
        "    out_llrs[base] = (signed char)0;\n"
        "    out_llrs[base + 1] = (signed char)0;\n"
        "    out_llrs[base + 2] = (signed char)0;\n"
        "    out_llrs[base + 3] = (signed char)0;\n"
        "    return;\n"
        "  }\n"
        "  float rcp_noise = 1.0f / noise_var;\n"
        "  float c16 = 1.0f / sqrtf(10.0f);\n"
        "  float gain_first = 4.0f * c16;\n"
        "  float threshold = 2.0f * c16;\n"
        "  float re = symbols_ri[2 * idx];\n"
        "  float im = symbols_ri[2 * idx + 1];\n"
        "  float l_re_01 = 0.0f;\n"
        "  float l_re_23 = 0.0f;\n"
        "  if (!isnan(re) && fabsf(re) > near_zero_thr) {\n"
        "    float first_re = gain_first * re;\n"
        "    float raw_01 = (fabsf(re) > threshold) ? (2.0f * first_re - copysignf(0.8f, re)) : first_re;\n"
        "    float raw_23 = 0.8f - fabsf(first_re);\n"
        "    l_re_01 = raw_01 * rcp_noise;\n"
        "    l_re_23 = raw_23 * rcp_noise;\n"
        "  }\n"
        "  float l_im_01 = 0.0f;\n"
        "  float l_im_23 = 0.0f;\n"
        "  if (!isnan(im) && fabsf(im) > near_zero_thr) {\n"
        "    float first_im = gain_first * im;\n"
        "    float raw_01 = (fabsf(im) > threshold) ? (2.0f * first_im - copysignf(0.8f, im)) : first_im;\n"
        "    float raw_23 = 0.8f - fabsf(first_im);\n"
        "    l_im_01 = raw_01 * rcp_noise;\n"
        "    l_im_23 = raw_23 * rcp_noise;\n"
        "  }\n"
        "  out_llrs[base] = quantize_llr_device(l_re_01, range_limit, llr_max_f);\n"
        "  out_llrs[base + 1] = quantize_llr_device(l_im_01, range_limit, llr_max_f);\n"
        "  out_llrs[base + 2] = quantize_llr_device(l_re_23, range_limit, llr_max_f);\n"
        "  out_llrs[base + 3] = quantize_llr_device(l_im_23, range_limit, llr_max_f);\n"
        "}\n"
        "\n"
        "__global__ void demod_qam64_kernel(\n"
        "    const float* symbols_ri,\n"
        "    const float* noise_vars,\n"
        "    signed char* out_llrs,\n"
        "    int nof_symbols,\n"
        "    float range_limit,\n"
        "    float llr_max_f,\n"
        "    float near_zero_thr,\n"
        "    const float* slope_01,\n"
        "    const float* intercept_01,\n"
        "    const float* slope_23,\n"
        "    const float* intercept_23,\n"
        "    const float* slope_45,\n"
        "    const float* intercept_45) {\n"
        "  int idx = blockDim.x * blockIdx.x + threadIdx.x;\n"
        "  if (idx >= nof_symbols) {\n"
        "    return;\n"
        "  }\n"
        "  int base = 6 * idx;\n"
        "  float noise_var = noise_vars[idx];\n"
        "  if (!(noise_var > 0.0f) || !isfinite(noise_var)) {\n"
        "    for (int k = 0; k < 6; ++k) {\n"
        "      out_llrs[base + k] = (signed char)0;\n"
        "    }\n"
        "    return;\n"
        "  }\n"
        "  float rcp_noise = 1.0f / noise_var;\n"
        "  float c64 = 1.0f / sqrtf(42.0f);\n"
        "  float w2 = 2.0f * c64;\n"
        "  float w4 = 4.0f * c64;\n"
        "  float re = symbols_ri[2 * idx];\n"
        "  float im = symbols_ri[2 * idx + 1];\n"
        "  out_llrs[base + 0] = quantize_llr_device(\n"
        "      interval_llr_device(re, rcp_noise, w2, 8, slope_01, intercept_01, near_zero_thr), range_limit, llr_max_f);\n"
        "  out_llrs[base + 1] = quantize_llr_device(\n"
        "      interval_llr_device(im, rcp_noise, w2, 8, slope_01, intercept_01, near_zero_thr), range_limit, llr_max_f);\n"
        "  out_llrs[base + 2] = quantize_llr_device(\n"
        "      interval_llr_device(re, rcp_noise, w2, 8, slope_23, intercept_23, near_zero_thr), range_limit, llr_max_f);\n"
        "  out_llrs[base + 3] = quantize_llr_device(\n"
        "      interval_llr_device(im, rcp_noise, w2, 8, slope_23, intercept_23, near_zero_thr), range_limit, llr_max_f);\n"
        "  out_llrs[base + 4] = quantize_llr_device(\n"
        "      interval_llr_device(re, rcp_noise, w4, 4, slope_45, intercept_45, near_zero_thr), range_limit, llr_max_f);\n"
        "  out_llrs[base + 5] = quantize_llr_device(\n"
        "      interval_llr_device(im, rcp_noise, w4, 4, slope_45, intercept_45, near_zero_thr), range_limit, llr_max_f);\n"
        "}\n"
        "\n"
        "__global__ void demod_qam256_kernel(\n"
        "    const float* symbols_ri,\n"
        "    const float* noise_vars,\n"
        "    signed char* out_llrs,\n"
        "    int nof_symbols,\n"
        "    float range_limit,\n"
        "    float llr_max_f,\n"
        "    float near_zero_thr,\n"
        "    const float* slope_01,\n"
        "    const float* intercept_01,\n"
        "    const float* slope_23,\n"
        "    const float* intercept_23,\n"
        "    const float* slope_45,\n"
        "    const float* intercept_45,\n"
        "    const float* slope_67,\n"
        "    const float* intercept_67) {\n"
        "  int idx = blockDim.x * blockIdx.x + threadIdx.x;\n"
        "  if (idx >= nof_symbols) {\n"
        "    return;\n"
        "  }\n"
        "  int base = 8 * idx;\n"
        "  float noise_var = noise_vars[idx];\n"
        "  if (!(noise_var > 0.0f) || !isfinite(noise_var)) {\n"
        "    for (int k = 0; k < 8; ++k) {\n"
        "      out_llrs[base + k] = (signed char)0;\n"
        "    }\n"
        "    return;\n"
        "  }\n"
        "  float rcp_noise = 1.0f / noise_var;\n"
        "  float c256 = 1.0f / sqrtf(170.0f);\n"
        "  float w2 = 2.0f * c256;\n"
        "  float w4 = 4.0f * c256;\n"
        "  float re = symbols_ri[2 * idx];\n"
        "  float im = symbols_ri[2 * idx + 1];\n"
        "  out_llrs[base + 0] = quantize_llr_device(\n"
        "      interval_llr_device(re, rcp_noise, w2, 16, slope_01, intercept_01, near_zero_thr), range_limit, llr_max_f);\n"
        "  out_llrs[base + 1] = quantize_llr_device(\n"
        "      interval_llr_device(im, rcp_noise, w2, 16, slope_01, intercept_01, near_zero_thr), range_limit, llr_max_f);\n"
        "  out_llrs[base + 2] = quantize_llr_device(\n"
        "      interval_llr_device(re, rcp_noise, w2, 16, slope_23, intercept_23, near_zero_thr), range_limit, llr_max_f);\n"
        "  out_llrs[base + 3] = quantize_llr_device(\n"
        "      interval_llr_device(im, rcp_noise, w2, 16, slope_23, intercept_23, near_zero_thr), range_limit, llr_max_f);\n"
        "  out_llrs[base + 4] = quantize_llr_device(\n"
        "      interval_llr_device(re, rcp_noise, w2, 16, slope_45, intercept_45, near_zero_thr), range_limit, llr_max_f);\n"
        "  out_llrs[base + 5] = quantize_llr_device(\n"
        "      interval_llr_device(im, rcp_noise, w2, 16, slope_45, intercept_45, near_zero_thr), range_limit, llr_max_f);\n"
        "  out_llrs[base + 6] = quantize_llr_device(\n"
        "      interval_llr_device(re, rcp_noise, w4, 8, slope_67, intercept_67, near_zero_thr), range_limit, llr_max_f);\n"
        "  out_llrs[base + 7] = quantize_llr_device(\n"
        "      interval_llr_device(im, rcp_noise, w4, 8, slope_67, intercept_67, near_zero_thr), range_limit, llr_max_f);\n"
        "}\n"
        "}\n"
    )


def _param_tuple(params) -> tuple:
    return tuple(getattr(params, f.name) for f in fields(params))


def _quantize_host(values: np.ndarray, range_limit: np.float32, llr_max_f: np.float32) -> np.ndarray:
    max_i = int(llr_max_f)
    with np.errstate(invalid="ignore", over="ignore"):
        clipped = np.minimum(np.maximum(values, -range_limit), range_limit).astype(np.float32)
        scaled = ((clipped / range_limit).astype(np.float32) * llr_max_f).astype(np.float32)
        abs_scaled = np.abs(scaled)
        floor_abs = np.floor(abs_scaled)
        rounded_abs = floor_abs + ((abs_scaled - floor_abs) >= np.float32(0.5)).astype(np.float32)
        rounded = np.where(scaled < np.float32(0.0), -rounded_abs, rounded_abs)
        rounded = np.where(np.isnan(values) | np.isnan(rounded), np.float32(0.0), rounded)
        bounded = np.clip(rounded, np.float32(-max_i), np.float32(max_i))
    return bounded.astype(np.int8)


def _interval_llr_host(
    value: np.ndarray,
    rcp_noise: np.ndarray,
    interval_width: np.float32,
    nof_intervals: int,
    slopes: np.ndarray,
    intercepts: np.ndarray,
    near_zero_thr: np.float32,
) -> np.ndarray:
    half = nof_intervals >> 1
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        floored = np.floor((value / interval_width).astype(np.float32))
        floored = np.where(np.isnan(floored), np.float32(0.0), floored)
        idx = (np.clip(floored, -half, nof_intervals - 1 - half) + half).astype(np.int64)
        linear = (
            slopes[idx].astype(np.float64) * value.astype(np.float64) + intercepts[idx].astype(np.float64)
        ).astype(np.float32)
        out = (linear * rcp_noise).astype(np.float32)
        skip = np.isnan(value) | (np.abs(value) <= near_zero_thr)
    return np.where(skip, np.float32(0.0), out)


def _build_qam64_host_params() -> Qam64DemodParams:
    c64 = np.float32(1.0 / math.sqrt(42.0))
    inv21 = np.float32(1.0 / 21.0)
    return Qam64DemodParams(
        slope_01=np.array([16, 12, 8, 4, 4, 8, 12, 16], dtype=np.float32) * c64,
        intercept_01=np.array([24, 12, 4, 0, 0, -4, -12, -24], dtype=np.float32) * inv21,
        slope_23=np.array([8, 4, 4, 8, -8, -4, -4, -8], dtype=np.float32) * c64,
        intercept_23=np.array([20, 8, 8, 12, 12, 8, 8, 20], dtype=np.float32) * inv21,
        slope_45=np.array([4, -4, 4, -4], dtype=np.float32) * c64,
        intercept_45=np.array([12, -4, -4, 12], dtype=np.float32) * inv21,
    )


def _build_qam256_host_params() -> Qam256DemodParams:
    c256 = np.float32(1.0 / math.sqrt(170.0))
    inv85 = np.float32(1.0 / 85.0)
    return Qam256DemodParams(
        slope_01=np.array([32, 28, 24, 20, 16, 12, 8, 4, 4, 8, 12, 16, 20, 24, 28, 32], dtype=np.float32) * c256,
        intercept_01=np.array(
            [112, 84, 60, 40, 24, 12, 4, 0, 0, -4, -12, -24, -40, -60, -84, -112], dtype=np.float32
        )
        * inv85,
        slope_23=np.array([16, 12, 8, 4, 4, 8, 12, 16, -16, -12, -8, -4, -4, -8, -12, -16], dtype=np.float32)
        * c256,
        intercept_23=np.array([88, 60, 36, 16, 16, 28, 36, 40, 40, 36, 28, 16, 16, 36, 60, 88], dtype=np.float32)
        * inv85,
        slope_45=np.array([8, 4, 4, 8, -8, -4, -4, -8, 8, 4, 4, 8, -8, -4, -4, -8], dtype=np.float32) * c256,
        intercept_45=np.array(
            [52, 24, 24, 44, -20, -8, -8, -12, -12, -8, -8, -20, 44, 24, 24, 52], dtype=np.float32
        )
        * inv85,
        slope_67=np.array([4, -4, 4, -4, 4, -4, 4, -4], dtype=np.float32) * c256,
        intercept_67=np.array([28, -20, 12, -4, -4, 12, -20, 28], dtype=np.float32) * inv85,
    )


def _get_host_demod_params() -> tuple[Qam64DemodParams, Qam256DemodParams]:
    return cache_registry.host_tables.get_or_create(
        ("demod_host_params",),
        lambda: (_build_qam64_host_params(), _build_qam256_host_params()),
    )


def _get_device_demod_params(
    qam64_host: Qam64DemodParams,
    qam256_host: Qam256DemodParams,
) -> tuple[Qam64DemodParams, Qam256DemodParams]:
    ctx_key = execution_context_key()
    return cache_registry.device_tables.get_or_create(
        (ctx_key, "demod_device_params"),
        lambda: (
            Qam64DemodParams(*[xp.ascontiguousarray(xp.asarray(a)) for a in _param_tuple(qam64_host)]),
            Qam256DemodParams(*[xp.ascontiguousarray(xp.asarray(a)) for a in _param_tuple(qam256_host)]),
        ),
    )


def _get_demod_gpu_kernels(spec: DemodulationKernelSpec) -> dict:
    dev_key = device_key()

    def _compile() -> dict:
        import cupy

        module = cupy.RawModule(code=spec.source)
        return {
            name: module.get_function(f"demod_{name}_kernel")
            for name in ("bpsk", "pi_2_bpsk", "qpsk", "qam16", "qam64", "qam256")
        }

    return cache_registry.kernels.get_or_create((dev_key, "demod_kernels"), _compile)


def _as_contiguous_1d(arr, dtype):
    if isinstance(arr, xp.ndarray) and arr.dtype == dtype and arr.ndim == 1 and arr.flags.c_contiguous:
        return arr
    return xp.ascontiguousarray(xp.asarray(arr, dtype=dtype).ravel(), dtype=dtype)


class DemodulationMapper:
    def __init__(self, config: ChannelModulationConfig | None = None) -> None:
        self._config = config if config is not None else ChannelModulationConfig()
        self._llr_spec = self._config.llr
        self._kernel_spec = DemodulationKernelSpec()
        self._qam64_host, self._qam256_host = _get_host_demod_params()
        self._valid_schemes = frozenset(ModulationScheme)
        self._kernels = None
        if backend.GPU:
            self._qam64_params, self._qam256_params = _get_device_demod_params(
                self._qam64_host,
                self._qam256_host,
            )

    def _gpu_kernels(self) -> dict:
        if self._kernels is None:
            self._kernels = _get_demod_gpu_kernels(self._kernel_spec)
        return self._kernels

    def _build_qam64_params(self) -> Qam64DemodParams:
        return _build_qam64_host_params()

    def _build_qam256_params(self) -> Qam256DemodParams:
        return _build_qam256_host_params()

    def demodulate_soft(self, symbols, noise_vars, scheme: ModulationScheme):
        sym = _as_contiguous_1d(symbols, xp.complex64)
        nvar = _as_contiguous_1d(noise_vars, xp.float32)
        if int(sym.size) != int(nvar.size):
            raise ValueError(
                f"Input lengths mismatch: symbols has {int(sym.size)} elements, noise_vars has {int(nvar.size)}."
            )
        if scheme not in self._valid_schemes:
            raise ValueError(f"Unsupported modulation scheme: {scheme}.")
        nof_symbols = int(sym.size)
        if nof_symbols == 0:
            return xp.empty(0, dtype=xp.int8)
        if backend.GPU:
            return self._demodulate_soft_gpu(sym, nvar, scheme)
        return self._demodulate_soft_host(sym, nvar, scheme)

    def _demodulate_soft_host(self, sym: np.ndarray, nvar: np.ndarray, scheme: ModulationScheme) -> np.ndarray:
        range_limit = np.float32(self._llr_spec.range_limit_for(scheme))
        llr_max_f = np.float32(self._llr_spec.max_finite)
        near_zero_thr = np.float32(self._llr_spec.near_zero_threshold)
        re = np.ascontiguousarray(sym.real, dtype=np.float32)
        im = np.ascontiguousarray(sym.imag, dtype=np.float32)
        valid = (nvar > np.float32(0.0)) & np.isfinite(nvar)
        safe_nvar = np.where(valid, nvar, np.float32(1.0)).astype(np.float32)
        rcp_noise = (np.float32(1.0) / safe_nvar).astype(np.float32)
        gain = np.float32(np.float32(2.0) * np.float32(1.4142135623730950488))

        with np.errstate(invalid="ignore", over="ignore"):
            if scheme in (ModulationScheme.BPSK, ModulationScheme.PI_2_BPSK):
                if scheme == ModulationScheme.BPSK:
                    sum_ri = (re + im).astype(np.float32)
                else:
                    even = (np.arange(re.size) & 1) == 0
                    sum_ri = np.where(even, re + im, im - re).astype(np.float32)
                columns = [((gain * sum_ri).astype(np.float32) / safe_nvar).astype(np.float32)]
            elif scheme == ModulationScheme.QPSK:
                columns = [
                    ((gain * re).astype(np.float32) * rcp_noise).astype(np.float32),
                    ((gain * im).astype(np.float32) * rcp_noise).astype(np.float32),
                ]
            elif scheme == ModulationScheme.QAM16:
                c16 = np.float32(np.float32(1.0) / np.sqrt(np.float32(10.0)))
                gain_first = np.float32(np.float32(4.0) * c16)
                threshold = np.float32(np.float32(2.0) * c16)
                pairs = []
                for comp in (re, im):
                    first = (gain_first * comp).astype(np.float32)
                    raw_01 = np.where(
                        np.abs(comp) > threshold,
                        (np.float32(2.0) * first - np.copysign(np.float32(0.8), comp)).astype(np.float32),
                        first,
                    )
                    raw_23 = (np.float32(0.8) - np.abs(first)).astype(np.float32)
                    skip = np.isnan(comp) | (np.abs(comp) <= near_zero_thr)
                    pairs.append(
                        (
                            np.where(skip, np.float32(0.0), (raw_01 * rcp_noise).astype(np.float32)),
                            np.where(skip, np.float32(0.0), (raw_23 * rcp_noise).astype(np.float32)),
                        )
                    )
                columns = [pairs[0][0], pairs[1][0], pairs[0][1], pairs[1][1]]
            elif scheme == ModulationScheme.QAM64:
                p = self._qam64_host
                c64 = np.float32(np.float32(1.0) / np.sqrt(np.float32(42.0)))
                w2 = np.float32(np.float32(2.0) * c64)
                w4 = np.float32(np.float32(4.0) * c64)
                columns = []
                for width, count, slopes, intercepts in (
                    (w2, 8, p.slope_01, p.intercept_01),
                    (w2, 8, p.slope_23, p.intercept_23),
                    (w4, 4, p.slope_45, p.intercept_45),
                ):
                    for comp in (re, im):
                        columns.append(
                            _interval_llr_host(comp, rcp_noise, width, count, slopes, intercepts, near_zero_thr)
                        )
            else:
                p = self._qam256_host
                c256 = np.float32(np.float32(1.0) / np.sqrt(np.float32(170.0)))
                w2 = np.float32(np.float32(2.0) * c256)
                w4 = np.float32(np.float32(4.0) * c256)
                columns = []
                for width, count, slopes, intercepts in (
                    (w2, 16, p.slope_01, p.intercept_01),
                    (w2, 16, p.slope_23, p.intercept_23),
                    (w2, 16, p.slope_45, p.intercept_45),
                    (w4, 8, p.slope_67, p.intercept_67),
                ):
                    for comp in (re, im):
                        columns.append(
                            _interval_llr_host(comp, rcp_noise, width, count, slopes, intercepts, near_zero_thr)
                        )

        llrs = _quantize_host(np.stack(columns, axis=1), range_limit, llr_max_f)
        llrs[~valid] = 0
        return np.ascontiguousarray(llrs.ravel())

    def _demodulate_soft_gpu(self, sym, nvar, scheme: ModulationScheme):
        kernels = self._gpu_kernels()
        nof_symbols = int(sym.size)
        out_llrs = xp.empty(nof_symbols * scheme.bits_per_symbol, dtype=xp.int8)
        symbols_ri = sym.view(xp.float32)
        block_size = self._kernel_spec.block_size
        grid = ((nof_symbols + block_size - 1) // block_size,)
        block = (block_size,)
        range_limit = np.float32(self._llr_spec.range_limit_for(scheme))
        llr_max_f = np.float32(self._llr_spec.max_finite)
        near_zero_thr = np.float32(self._llr_spec.near_zero_threshold)
        head = (symbols_ri, nvar, out_llrs, np.int32(nof_symbols), range_limit, llr_max_f)
        if scheme == ModulationScheme.BPSK:
            kernels["bpsk"](grid, block, head)
        elif scheme == ModulationScheme.PI_2_BPSK:
            kernels["pi_2_bpsk"](grid, block, head)
        elif scheme == ModulationScheme.QPSK:
            kernels["qpsk"](grid, block, head)
        elif scheme == ModulationScheme.QAM16:
            kernels["qam16"](grid, block, head + (near_zero_thr,))
        elif scheme == ModulationScheme.QAM64:
            kernels["qam64"](grid, block, head + (near_zero_thr,) + _param_tuple(self._qam64_params))
        else:
            kernels["qam256"](grid, block, head + (near_zero_thr,) + _param_tuple(self._qam256_params))
        return out_llrs

    def demodulate_hard(self, symbols, noise_vars, scheme: ModulationScheme, packed: bool = False) -> HardDecisionResult:
        soft_bits = self.demodulate_soft(symbols, noise_vars, scheme)
        return hard_decision(soft_bits, packed=packed)


def _default_demodulation_mapper(config: ChannelModulationConfig | None = None) -> DemodulationMapper:
    resolved = config if config is not None else ChannelModulationConfig()
    ctx_key = execution_context_key()
    return cache_registry.instances.get_or_create(
        (ctx_key, "demodulation_mapper", resolved),
        lambda: DemodulationMapper(config=resolved),
    )


def demodulate_soft(
    symbols,
    noise_vars,
    scheme: ModulationScheme,
    config: ChannelModulationConfig | None = None,
):
    return _default_demodulation_mapper(config).demodulate_soft(symbols, noise_vars, scheme)


def demodulate_hard(
    symbols,
    noise_vars,
    scheme: ModulationScheme,
    packed: bool = False,
    config: ChannelModulationConfig | None = None,
) -> HardDecisionResult:
    return _default_demodulation_mapper(config).demodulate_hard(symbols, noise_vars, scheme, packed=packed)
