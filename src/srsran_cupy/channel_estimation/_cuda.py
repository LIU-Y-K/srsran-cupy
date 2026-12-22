"""GPU-only fused CUDA kernels for channel estimation and equalization."""
import math
from ..common.backend import xp

_SRC = r'''
#define CUDART_INF_F __int_as_float(0x7f800000)
#define CUDART_PI_F 3.14159265358979323846f

__device__ inline float to_bf16(float v) {
    if (!isfinite(v)) return v;
    unsigned int bits = __float_as_uint(v);
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    bits &= 0xFFFF0000u;
    return __uint_as_float(bits);
}

__device__ inline float2 to_cbf16(float2 v) {
    return make_float2(to_bf16(v.x), to_bf16(v.y));
}

__device__ inline float2 cmul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ inline float2 cmul_conj(float2 a, float2 b) {
    // a * conj(b)
    return make_float2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
}

extern "C" __global__ void eq_1xn_kernel(
    const float2* __restrict__ rx,
    const float2* __restrict__ ch,
    const float* __restrict__ nvar,
    float2* __restrict__ out_sym,
    float* __restrict__ out_nv,
    int nof_ports,
    int nof_re,
    double tx_scaling
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nof_re) return;

    bool ok = true;
    double ch_mod_sq = 0.0;
    double nvar_acc = 0.0;
    double re_x = 0.0;
    double re_y = 0.0;

    for (int p = 0; p < nof_ports; ++p) {
        double nv_p = (double)nvar[p];
        float2 h_raw = ch[p * nof_re + idx];
        float2 y_raw = rx[p * nof_re + idx];
        if (!(isfinite(nv_p) && nv_p > 0.0 && isfinite(h_raw.x) && isfinite(h_raw.y))) {
            ok = false;
            break;
        }
        float2 h_f = to_cbf16(h_raw);
        float2 y_f = to_cbf16(y_raw);
        double hx = (double)h_f.x, hy = (double)h_f.y;
        double yx = (double)y_f.x, yy = (double)y_f.y;
        double h_norm = hx * hx + hy * hy;
        ch_mod_sq += h_norm;
        nvar_acc += h_norm * nv_p;
        re_x += yx * hx + yy * hy;
        re_y += yy * hx - yx * hy;
    }

    double d_pinv = tx_scaling * ch_mod_sq;
    if (ok && isfinite(d_pinv) && d_pinv > 0.0) {
        double d_rcp = 1.0 / d_pinv;
        out_sym[idx] = make_float2((float)(re_x * d_rcp), (float)(re_y * d_rcp));
        float nv_out = (float)(nvar_acc * d_rcp * d_rcp);
        out_nv[idx] = isfinite(nv_out) ? nv_out : CUDART_INF_F;
    } else {
        out_sym[idx] = make_float2(0.0f, 0.0f);
        out_nv[idx] = CUDART_INF_F;
    }
}

extern "C" __global__ void eq_2xn_kernel(
    const float2* __restrict__ rx,
    const float2* __restrict__ ch,
    const float* __restrict__ nvar,
    float2* __restrict__ out_sym,
    float* __restrict__ out_nv,
    int nof_ports,
    int nof_re,
    double tx_scaling
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nof_re) return;

    bool ok = true;
    double2 h0_arr[4];
    double2 h1_arr[4];
    double nv_arr[4];

    double h0_norm_sq = 0.0;
    double h1_norm_sq = 0.0;
    double xi_x = 0.0, xi_y = 0.0;
    double m0_x = 0.0, m0_y = 0.0;
    double m1_x = 0.0, m1_y = 0.0;

    for (int p = 0; p < nof_ports; ++p) {
        double nv_p = (double)nvar[p];
        float2 h0_raw = ch[(p * 2 + 0) * nof_re + idx];
        float2 h1_raw = ch[(p * 2 + 1) * nof_re + idx];
        float2 y_raw = rx[p * nof_re + idx];
        if (!(isfinite(nv_p) && nv_p > 0.0 &&
              isfinite(h0_raw.x) && isfinite(h0_raw.y) &&
              isfinite(h1_raw.x) && isfinite(h1_raw.y))) {
            ok = false;
            break;
        }
        float2 h0_f = to_cbf16(h0_raw);
        float2 h1_f = to_cbf16(h1_raw);
        float2 y_f = to_cbf16(y_raw);

        double h0x = (double)h0_f.x, h0y = (double)h0_f.y;
        double h1x = (double)h1_f.x, h1y = (double)h1_f.y;
        double yx = (double)y_f.x, yy = (double)y_f.y;

        h0_arr[p] = make_double2(h0x, h0y);
        h1_arr[p] = make_double2(h1x, h1y);
        nv_arr[p] = nv_p;

        h0_norm_sq += h0x * h0x + h0y * h0y;
        h1_norm_sq += h1x * h1x + h1y * h1y;

        // xi += conj(h0) * h1
        xi_x += h0x * h1x + h0y * h1y;
        xi_y += h0x * h1y - h0y * h1x;

        // m0 += conj(h0) * y
        m0_x += h0x * yx + h0y * yy;
        m0_y += h0x * yy - h0y * yx;

        // m1 += conj(h1) * y
        m1_x += h1x * yx + h1y * yy;
        m1_y += h1x * yy - h1y * yx;
    }

    double xi_mod_sq = xi_x * xi_x + xi_y * xi_y;
    double d_pinv = tx_scaling * (h0_norm_sq * h1_norm_sq - xi_mod_sq);

    if (ok && isfinite(d_pinv) && d_pinv > 0.0) {
        double d_rcp = 1.0 / d_pinv;

        // xi * m1
        double xm1_x = xi_x * m1_x - xi_y * m1_y;
        double xm1_y = xi_x * m1_y + xi_y * m1_x;
        double s0_x = (h1_norm_sq * m0_x - xm1_x) * d_rcp;
        double s0_y = (h1_norm_sq * m0_y - xm1_y) * d_rcp;

        // conj(xi) * m0
        double xic_x = xi_x, xic_y = -xi_y;
        double xcm0_x = xic_x * m0_x - xic_y * m0_y;
        double xcm0_y = xic_x * m0_y + xic_y * m0_x;
        double s1_x = (h0_norm_sq * m1_x - xcm0_x) * d_rcp;
        double s1_y = (h0_norm_sq * m1_y - xcm0_y) * d_rcp;

        double nv0 = 0.0;
        double nv1 = 0.0;
        for (int p = 0; p < nof_ports; ++p) {
            double ch0x = h0_arr[p].x, ch0y = -h0_arr[p].y;
            double ch1x = h1_arr[p].x, ch1y = -h1_arr[p].y;

            double xch1_x = xi_x * ch1x - xi_y * ch1y;
            double xch1_y = xi_x * ch1y + xi_y * ch1x;
            double w0x = (h1_norm_sq * ch0x - xch1_x) * d_rcp;
            double w0y = (h1_norm_sq * ch0y - xch1_y) * d_rcp;

            double xch0_x = xic_x * ch0x - xic_y * ch0y;
            double xch0_y = xic_x * ch0y + xic_y * ch0x;
            double w1x = (h0_norm_sq * ch1x - xch0_x) * d_rcp;
            double w1y = (h0_norm_sq * ch1y - xch0_y) * d_rcp;

            nv0 += (w0x * w0x + w0y * w0y) * nv_arr[p];
            nv1 += (w1x * w1x + w1y * w1y) * nv_arr[p];
        }

        out_sym[idx] = make_float2((float)s0_x, (float)s0_y);
        out_sym[nof_re + idx] = make_float2((float)s1_x, (float)s1_y);
        float nv0_f = (float)nv0;
        float nv1_f = (float)nv1;
        out_nv[idx] = isfinite(nv0_f) ? nv0_f : CUDART_INF_F;
        out_nv[nof_re + idx] = isfinite(nv1_f) ? nv1_f : CUDART_INF_F;
    } else {
        out_sym[idx] = make_float2(0.0f, 0.0f);
        out_sym[nof_re + idx] = make_float2(0.0f, 0.0f);
        out_nv[idx] = CUDART_INF_F;
        out_nv[nof_re + idx] = CUDART_INF_F;
    }
}

extern "C" __global__ void edge_fit_kernel(
    const float2* __restrict__ ls,
    float4* __restrict__ left_fit,
    float4* __restrict__ right_fit,
    int rows,
    int width,
    int nvirtual
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    const float2* r_ls = ls + row * width;
    float center = 0.5f * (float)(nvirtual - 1);
    float denom = 0.0f;
    for (int i = 0; i < nvirtual; ++i) {
        float c = (float)i - center;
        denom += c * c;
    }

    // Left edge: [0 .. nvirtual-1], Right edge: [width-nvirtual .. width-1]
    for (int side = 0; side < 2; ++side) {
        int base_idx = (side == 0) ? 0 : (width - nvirtual);
        float amp_sum = 0.0f, amp_c = 0.0f;
        float ph_sum = 0.0f, ph_c = 0.0f;
        float prev_raw = 0.0f;
        float cur_ph = 0.0f;

        for (int i = 0; i < nvirtual; ++i) {
            float2 v = r_ls[base_idx + i];
            float amp = hypotf(v.x, v.y);
            float raw = atan2f(v.y, v.x);
            if (i == 0) {
                cur_ph = raw;
            } else {
                float diff = raw - prev_raw;
                diff = fmodf(diff + CUDART_PI_F, 2.0f * CUDART_PI_F);
                if (diff < 0.0f) diff += 2.0f * CUDART_PI_F;
                diff -= CUDART_PI_F;
                cur_ph += diff;
            }
            prev_raw = raw;
            float c = (float)i - center;
            amp_sum += amp;
            amp_c += amp * c;
            ph_sum += cur_ph;
            ph_c += cur_ph * c;
        }
        float4 fit = make_float4(amp_sum / (float)nvirtual, amp_c / denom,
                                 ph_sum / (float)nvirtual, ph_c / denom);
        if (side == 0) left_fit[row] = fit;
        else right_fit[row] = fit;
    }
}

extern "C" __global__ void smooth_freq_kernel(
    const float2* __restrict__ ls,
    const float4* __restrict__ left_fit,
    const float4* __restrict__ right_fit,
    const float* __restrict__ coefs,
    float2* __restrict__ filtered,
    int rows,
    int width,
    int nvirtual,
    int ncoefs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (i >= width || row >= rows) return;

    const float2* r_ls = ls + row * width;
    int half_c = ncoefs / 2;
    float center = 0.5f * (float)(nvirtual - 1);
    float4 lf = left_fit[row];
    float4 rf = right_fit[row];

    float2 acc = make_float2(0.0f, 0.0f);
    for (int t = 0; t < ncoefs; ++t) {
        // numpy.convolve(enlarged, coefs, 'same') at index (nvirtual + i)
        int src = i + half_c - t;
        float2 sample;
        if (src >= 0 && src < width) {
            sample = r_ls[src];
        } else if (src < 0) {
            // Virtual left: src in [-nvirtual, -1]
            if (src >= -nvirtual) {
                float off = (float)src - center;
                float amp = lf.x + lf.y * off;
                float ph = lf.z + lf.w * off;
                sample = make_float2(amp * cosf(ph), amp * sinf(ph));
            } else {
                sample = make_float2(0.0f, 0.0f);
            }
        } else {
            // Virtual right: src in [width, width + nvirtual - 1]
            int r_idx = src - width;
            if (r_idx < nvirtual) {
                float off = (float)(nvirtual + r_idx) - center;
                float amp = rf.x + rf.y * off;
                float ph = rf.z + rf.w * off;
                sample = make_float2(amp * cosf(ph), amp * sinf(ph));
            } else {
                sample = make_float2(0.0f, 0.0f);
            }
        }
        float c = coefs[t];
        acc.x += sample.x * c;
        acc.y += sample.y * c;
    }
    filtered[row * width + i] = acc;
}

extern "C" __global__ void interp_expand_kernel(
    const float2* __restrict__ filtered,
    const float* __restrict__ epochs,
    const float* __restrict__ cfo,
    float2* __restrict__ h_full,
    int rows,
    int width,
    int n_sym,
    int n_sc,
    int l0,
    int s_alloc,
    int k0,
    int enable_cbf16
) {
    int k_rel = blockIdx.x * blockDim.x + threadIdx.x;
    int s_rel = blockIdx.y;
    int row = blockIdx.z;
    int k_alloc = width * 2;
    if (k_rel >= k_alloc || s_rel >= s_alloc || row >= rows) return;

    const float2* r_filt = filtered + row * width;
    float2 val;
    if ((k_rel & 1) == 0) {
        val = r_filt[k_rel >> 1];
    } else {
        int idx = k_rel >> 1;
        if (idx + 1 < width) {
            float2 a = r_filt[idx];
            float2 b = r_filt[idx + 1];
            val = make_float2(a.x + (b.x - a.x) * 0.5f, a.y + (b.y - a.y) * 0.5f);
        } else {
            val = r_filt[width - 1];
        }
    }
    if (enable_cbf16) {
        val = to_cbf16(val);
    }

    int l_abs = l0 + s_rel;
    float angle = 2.0f * CUDART_PI_F * epochs[l_abs] * cfo[row];
    float2 rot = make_float2(cosf(angle), sinf(angle));
    float2 out_val = cmul(rot, val);
    if (enable_cbf16) {
        out_val = to_cbf16(out_val);
    }

    h_full[((row * n_sym + l_abs) * n_sc) + (k0 + k_rel)] = out_val;
}
'''

_KERNELS = {}


def _get_kernel(name: str):
    dev_id = xp.cuda.runtime.getDevice()
    key = (dev_id, name)
    k = _KERNELS.get(key)
    if k is None:
        k = xp.RawKernel(_SRC, name)
        _KERNELS[key] = k
    return k


def equalize_1xn_gpu(rx_2d, ch_3d, nvar_arr, tx_scaling: float):
    """单次 GPU kernel 完成 1xN 均衡。"""
    nof_ports, nof_re = rx_2d.shape
    rx_c = xp.ascontiguousarray(rx_2d, dtype=xp.complex64)
    ch_c = xp.ascontiguousarray(ch_3d[:, 0, :], dtype=xp.complex64)
    nv_c = xp.ascontiguousarray(nvar_arr, dtype=xp.float32)

    out_sym = xp.empty((1, nof_re), dtype=xp.complex64)
    out_nv = xp.empty((1, nof_re), dtype=xp.float32)

    threads = 256
    blocks = (nof_re + threads - 1) // threads
    _get_kernel("eq_1xn_kernel")(
        (blocks,), (threads,),
        (rx_c, ch_c, nv_c, out_sym, out_nv, nof_ports, nof_re, xp.float64(tx_scaling)),
    )
    return out_sym, out_nv


def equalize_2xn_gpu(rx_2d, ch_3d, nvar_arr, tx_scaling: float):
    """单次 GPU kernel 完成 2xN ZF 均衡。"""
    nof_ports, nof_re = rx_2d.shape
    rx_c = xp.ascontiguousarray(rx_2d, dtype=xp.complex64)
    ch_c = xp.ascontiguousarray(ch_3d, dtype=xp.complex64)
    nv_c = xp.ascontiguousarray(nvar_arr, dtype=xp.float32)

    out_sym = xp.empty((2, nof_re), dtype=xp.complex64)
    out_nv = xp.empty((2, nof_re), dtype=xp.float32)

    threads = 256
    blocks = (nof_re + threads - 1) // threads
    _get_kernel("eq_2xn_kernel")(
        (blocks,), (threads,),
        (rx_c, ch_c, nv_c, out_sym, out_nv, nof_ports, nof_re, xp.float64(tx_scaling)),
    )
    return out_sym, out_nv


def smooth_frequency_gpu(ls, coefs, nvirtual: int):
    """在 GPU 上融合带边线性外推与升余弦频域卷积（无 Python 循环）。"""
    orig_shape = ls.shape
    width = orig_shape[-1]
    ls_2d = xp.ascontiguousarray(ls.reshape(-1, width), dtype=xp.complex64)
    rows = ls_2d.shape[0]
    coefs_c = xp.ascontiguousarray(coefs, dtype=xp.float32)

    left_fit = xp.empty((rows, 4), dtype=xp.float32)
    right_fit = xp.empty((rows, 4), dtype=xp.float32)
    filtered = xp.empty((rows, width), dtype=xp.complex64)

    t_rows = 64
    b_rows = (rows + t_rows - 1) // t_rows
    _get_kernel("edge_fit_kernel")(
        (b_rows,), (t_rows,),
        (ls_2d, left_fit, right_fit, rows, width, nvirtual),
    )

    t_w = 128
    b_w = (width + t_w - 1) // t_w
    _get_kernel("smooth_freq_kernel")(
        (b_w, rows), (t_w, 1),
        (ls_2d, left_fit, right_fit, coefs_c, filtered, rows, width, nvirtual, coefs_c.size),
    )
    return filtered.reshape(orig_shape)


def interp_and_expand_gpu(filtered, epochs, cfo, n_sym: int, n_sc: int, l0: int, s_alloc: int, k0: int, enable_cbf16: bool):
    """融合频域线性插值、两次 cbf16 舍入与时域 CFO 旋转写入 [Rx, L, S, K]。"""
    nof_rx, nof_layers, width = filtered.shape
    rows = nof_rx * nof_layers
    filt_2d = xp.ascontiguousarray(filtered.reshape(rows, width), dtype=xp.complex64)
    cfo_1d = xp.ascontiguousarray(cfo.reshape(rows), dtype=xp.float32)
    h_full = xp.zeros((nof_rx, nof_layers, n_sym, n_sc), dtype=xp.complex64)

    k_alloc = width * 2
    t_k = 128
    b_k = (k_alloc + t_k - 1) // t_k
    _get_kernel("interp_expand_kernel")(
        (b_k, s_alloc, rows), (t_k, 1, 1),
        (filt_2d, epochs, cfo_1d, h_full, rows, width, n_sym, n_sc, l0, s_alloc, k0, 1 if enable_cbf16 else 0),
    )
    return h_full
