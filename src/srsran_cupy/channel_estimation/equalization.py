"""NR MIMO 频域信道均衡模块（NumPy / CuPy 双后端统一实现）.

基于 srsRAN Project (lib/phy/upper/equalization/) 算法实现，通过
`srsran_cupy.common.backend.xp` 自动切换 NumPy 与 CuPy 后端：
1. 向量化 cbf16_t (bfloat16 复数) 精度对齐（7 位尾数，round-to-nearest-even）；
2. 1xN 单层 ZF / MMSE 匹配滤波均衡（SISO 与 SIMO）；
3. 2xN 双层 ZF 解析伪逆均衡（含 2x2 与 2x4 MIMO 配置）；
4. 均衡后等效噪声方差计算与 srsRAN 边界条件（0/负/Inf/NaN 噪声方差与非有限信道）处理；
5. 同时兼容 2D/3D 逐 RE 接口与 RFC 0001 公共接口（网格 [P,S,K]、信道 [Rx,L,S,K]）。
"""

from dataclasses import dataclass, field
from enum import Enum
import math
import time
from typing import Any, Dict, Optional, Tuple, Union

from ..common.backend import GPU, xp


class DetectionAlgorithm(Enum):
    """MIMO 均衡算法枚举。"""

    ZF = "ZF"
    MMSE = "MMSE"


@dataclass
class DetectionConfig:
    """MIMO 均衡器配置参数。"""

    primary_algorithm: DetectionAlgorithm = DetectionAlgorithm.ZF
    tx_scaling: float = 1.0
    mmse_regularization: float = 1e-6

    def validate(self) -> None:
        """校验配置参数合法性。"""
        if not math.isfinite(float(self.tx_scaling)) or float(self.tx_scaling) <= 0.0:
            raise ValueError(f"tx_scaling 必须为有限正数，当前为: {self.tx_scaling}")


@dataclass
class EqualizationResult:
    """信道均衡输出容器。

    Attributes:
        symbols: 均衡后符号（xp.ndarray），形状 [L, RE] 或 [L, S, K]，complex64。
        noise_variances: 均衡后等效噪声方差（xp.ndarray），形状同 symbols，float32。
        is_success: 均衡是否成功完成。
        processing_time_us: 单次调用耗时（微秒）。
        error_message: 失败时的错误信息。
        metadata: 附加元数据。
    """

    symbols: Optional[Any] = None
    noise_variances: Optional[Any] = None
    is_success: bool = True
    processing_time_us: float = 0.0
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def output(self) -> Optional[Any]:
        """兼容早期 `result.output` 属性访问方式。"""
        return self.symbols


def float32_to_bf16(arr: Any) -> Any:
    """按 round-to-nearest-even 规则将 float32 数组量化为 bfloat16 后转回 float32。"""
    f32 = xp.asarray(arr, dtype=xp.float32)
    bits = f32.view(xp.uint32).copy()

    finite_mask = xp.isfinite(f32)
    finite_bits = bits[finite_mask]

    lsb = (finite_bits >> 16) & xp.uint32(1)
    rounded = finite_bits + xp.uint32(0x7FFF) + lsb
    bits[finite_mask] = rounded & xp.uint32(0xFFFF0000)

    return bits.view(xp.float32)


def apply_cbf16(arr: Any) -> Any:
    """对复数数组实部与虚部分别应用 bfloat16 精度截断，返回 complex64。"""
    c64 = xp.asarray(arr, dtype=xp.complex64)
    real_bf16 = float32_to_bf16(c64.real)
    imag_bf16 = float32_to_bf16(c64.imag)
    return (real_bf16 + 1j * imag_bf16).astype(xp.complex64)


def is_supported(equalizer_type: str, nof_rx_ports: int, nof_layers: int) -> bool:
    """检查拓扑与算法是否受 srsRAN equalization 规范支持。"""
    if nof_rx_ports not in (1, 2, 4):
        return False
    if nof_rx_ports < nof_layers or nof_layers <= 0:
        return False
    if equalizer_type == "ZF" and nof_layers not in (1, 2):
        return False
    if equalizer_type == "MMSE" and nof_layers != 1:
        return False
    return True


def _normalize_inputs(
    received_signal: Any,
    channel_matrix: Any,
) -> Tuple[Any, Any, Optional[Tuple[int, int]]]:
    """校验并统一输入维度，返回 (rx_2d [Rx, RE], ch_3d [Rx, L, RE], grid_shape)。

    支持：
    - 2D rx [Rx, RE] + 2D ch [Rx, L] / 3D ch [Rx, L, RE]
    - 3D rx [Rx, S, K] + 4D ch [Rx, L, S, K] / 2D ch [Rx, L]（RFC 0001 网格约定）
    """
    rx = xp.asarray(received_signal)
    ch = xp.asarray(channel_matrix)

    grid_shape: Optional[Tuple[int, int]] = None
    if rx.ndim == 2:
        nof_rx_ports, nof_re = rx.shape
        rx_2d = rx
    elif rx.ndim == 3:
        nof_rx_ports, n_sym, n_sc = rx.shape
        grid_shape = (n_sym, n_sc)
        nof_re = n_sym * n_sc
        rx_2d = rx.reshape(nof_rx_ports, nof_re)
    else:
        raise ValueError(f"received_signal 必须为 2D [Rx,RE] 或 3D [Rx,S,K]，当前为 {rx.ndim}D")

    if ch.ndim == 2:
        if ch.shape[0] != nof_rx_ports:
            raise ValueError(f"端口数不匹配: rx={nof_rx_ports}, ch={ch.shape[0]}")
        ch_3d = xp.broadcast_to(ch[:, :, xp.newaxis], (ch.shape[0], ch.shape[1], nof_re)).copy()
    elif ch.ndim == 3:
        if ch.shape[0] != nof_rx_ports or ch.shape[2] != nof_re:
            raise ValueError(
                f"3D 信道维度不匹配: rx=({nof_rx_ports}, {nof_re}), ch={ch.shape}"
            )
        ch_3d = ch
    elif ch.ndim == 4:
        if grid_shape is None or ch.shape[0] != nof_rx_ports or ch.shape[2:] != grid_shape:
            raise ValueError(
                f"4D 信道维度不匹配: rx={rx.shape}, ch={ch.shape}"
            )
        ch_3d = ch.reshape(nof_rx_ports, ch.shape[1], nof_re)
    else:
        raise ValueError(f"channel_matrix 必须为 2D/3D/4D，当前为 {ch.ndim}D")

    return rx_2d, ch_3d, grid_shape


class _BaseEqualizer:
    """双后端信道均衡器基类。"""

    def __init__(self, config: Optional[DetectionConfig] = None, enable_logging: bool = False):
        self.config = config or DetectionConfig()
        self.config.validate()
        self.enable_logging = enable_logging

    @staticmethod
    def is_supported(equalizer_type: str, nof_rx_ports: int, nof_layers: int) -> bool:
        return is_supported(equalizer_type, nof_rx_ports, nof_layers)

    def _equalize_1xn(
        self,
        rx_2d: Any,
        ch_3d: Any,
        nvar_arr: Any,
        algorithm_name: str,
    ) -> Tuple[Any, Any]:
        """全向量化单层 1xN (SISO / SIMO) 匹配滤波均衡。"""
        if GPU:
            from . import _cuda
            return _cuda.equalize_1xn_gpu(rx_2d, ch_3d, nvar_arr, float(self.config.tx_scaling))

        _, nof_re = rx_2d.shape
        tx_scaling = float(self.config.tx_scaling)

        if not bool(xp.all(xp.isfinite(nvar_arr) & (nvar_arr > 0.0))):
            return (
                xp.zeros((1, nof_re), dtype=xp.complex64),
                xp.full((1, nof_re), xp.inf, dtype=xp.float32),
            )

        rx_128 = apply_cbf16(rx_2d).astype(xp.complex128)
        ch_128 = apply_cbf16(ch_3d[:, 0, :]).astype(xp.complex128)
        nvar_col = nvar_arr.astype(xp.float64)[:, xp.newaxis]

        h_finite = xp.all(xp.isfinite(ch_128), axis=0)
        h_norm_sq = xp.real(ch_128 * xp.conj(ch_128))
        ch_mod_sq = xp.sum(h_norm_sq, axis=0)
        d_pinv = tx_scaling * ch_mod_sq

        valid_re = h_finite & xp.isfinite(d_pinv) & (d_pinv > 0.0)
        safe_d_pinv = xp.where(valid_re, d_pinv, 1.0)
        d_pinv_rcp = 1.0 / safe_d_pinv

        re_out = xp.sum(rx_128 * xp.conj(ch_128), axis=0)
        nvar_acc = xp.sum(h_norm_sq * nvar_col, axis=0)

        sym_1d = xp.where(valid_re, re_out * d_pinv_rcp, 0.0 + 0.0j).astype(xp.complex64)
        nv_raw = (nvar_acc * d_pinv_rcp * d_pinv_rcp).astype(xp.float32)
        nv_1d = xp.where(valid_re & xp.isfinite(nv_raw), nv_raw, xp.float32(xp.inf)).astype(xp.float32)

        return sym_1d[xp.newaxis, :], nv_1d[xp.newaxis, :]


class ZFDetector(_BaseEqualizer):
    """Zero-Forcing (ZF) MIMO 信道均衡器，支持 1xN 与 2xN。"""

    def detect(
        self,
        received_signal: Any,
        channel_matrix: Any,
        noise_variance: float,
        noise_var_est: Optional[Any] = None,
    ) -> EqualizationResult:
        """执行 ZF 信道均衡。"""
        start = time.perf_counter()
        try:
            self.config.validate()
            rx_2d, ch_3d, grid_shape = _normalize_inputs(received_signal, channel_matrix)
            nof_rx_ports, nof_layers, _ = ch_3d.shape

            if not is_supported("ZF", nof_rx_ports, nof_layers):
                raise ValueError(f"ZF 不支持 {nof_layers} 层 x {nof_rx_ports} 端口配置")

            if noise_var_est is None:
                nvar_arr = xp.full(nof_rx_ports, float(noise_variance), dtype=xp.float64)
            else:
                nvar_arr = xp.asarray(noise_var_est, dtype=xp.float64)
                if nvar_arr.shape != (nof_rx_ports,):
                    raise ValueError("noise_var_est 长度必须与接收端口数一致")

            if nof_layers == 1:
                eq_sym, eq_nv = self._equalize_1xn(rx_2d, ch_3d, nvar_arr, "ZF")
                method = "ZF_1xN"
            else:
                eq_sym, eq_nv = self._equalize_zf_2xn(rx_2d, ch_3d, nvar_arr)
                method = "ZF_2xN"

            if grid_shape is not None:
                eq_sym = eq_sym.reshape(nof_layers, grid_shape[0], grid_shape[1])
                eq_nv = eq_nv.reshape(nof_layers, grid_shape[0], grid_shape[1])

            return EqualizationResult(
                symbols=eq_sym,
                noise_variances=eq_nv,
                is_success=True,
                processing_time_us=(time.perf_counter() - start) * 1e6,
                metadata={"method": method, "eq_noise_vars": eq_nv},
            )
        except Exception as exc:
            return EqualizationResult(
                is_success=False,
                processing_time_us=(time.perf_counter() - start) * 1e6,
                error_message=str(exc),
            )

    def _equalize_zf_2xn(
        self,
        rx_2d: Any,
        ch_3d: Any,
        nvar_arr: Any,
    ) -> Tuple[Any, Any]:
        """全向量化双层 2xN (2x2 / 2x4) ZF 解析伪逆均衡（支持逐端口不等噪声方差）。"""
        if GPU:
            from . import _cuda
            return _cuda.equalize_2xn_gpu(rx_2d, ch_3d, nvar_arr, float(self.config.tx_scaling))

        _, nof_re = rx_2d.shape
        tx_scaling = float(self.config.tx_scaling)

        if not bool(xp.all(xp.isfinite(nvar_arr) & (nvar_arr > 0.0))):
            return (
                xp.zeros((2, nof_re), dtype=xp.complex64),
                xp.full((2, nof_re), xp.inf, dtype=xp.float32),
            )

        rx_128 = apply_cbf16(rx_2d).astype(xp.complex128)
        ch_128 = apply_cbf16(ch_3d).astype(xp.complex128)
        nvar_col = nvar_arr.astype(xp.float64)[:, xp.newaxis]

        h0 = ch_128[:, 0, :]
        h1 = ch_128[:, 1, :]

        h_finite = xp.all(xp.isfinite(h0), axis=0) & xp.all(xp.isfinite(h1), axis=0)
        h0_norm_sq = xp.sum(xp.real(h0 * xp.conj(h0)), axis=0)
        h1_norm_sq = xp.sum(xp.real(h1 * xp.conj(h1)), axis=0)

        xi = xp.sum(xp.conj(h0) * h1, axis=0)
        xi_conj = xp.conj(xi)
        xi_mod_sq = xp.real(xi * xi_conj)

        d_pinv = tx_scaling * (h0_norm_sq * h1_norm_sq - xi_mod_sq)

        valid_re = (
            h_finite
            & xp.isfinite(d_pinv)
            & (d_pinv > 0.0)
        )

        safe_d_pinv = xp.where(valid_re, d_pinv, 1.0)
        d_pinv_rcp = 1.0 / safe_d_pinv

        # 均衡器权矩阵行向量（已含 1/d_pinv，满足 eq_symbols = W @ rx）
        w0 = (h1_norm_sq[xp.newaxis, :] * xp.conj(h0) - xi[xp.newaxis, :] * xp.conj(h1)) * d_pinv_rcp[xp.newaxis, :]
        w1 = (h0_norm_sq[xp.newaxis, :] * xp.conj(h1) - xi_conj[xp.newaxis, :] * xp.conj(h0)) * d_pinv_rcp[xp.newaxis, :]

        s0 = xp.where(valid_re, xp.sum(w0 * rx_128, axis=0), 0.0 + 0.0j).astype(xp.complex64)
        s1 = xp.where(valid_re, xp.sum(w1 * rx_128, axis=0), 0.0 + 0.0j).astype(xp.complex64)

        # 逐端口加权等效噪声方差 sum_p |W[l, p]|^2 * sigma_p^2（各端口等方差时严格退化为 srsRAN 标量公式）
        nv0_raw = xp.sum(xp.real(w0 * xp.conj(w0)) * nvar_col, axis=0).astype(xp.float32)
        nv1_raw = xp.sum(xp.real(w1 * xp.conj(w1)) * nvar_col, axis=0).astype(xp.float32)

        nv0 = xp.where(valid_re & xp.isfinite(nv0_raw), nv0_raw, xp.float32(xp.inf)).astype(xp.float32)
        nv1 = xp.where(valid_re & xp.isfinite(nv1_raw), nv1_raw, xp.float32(xp.inf)).astype(xp.float32)

        return xp.stack([s0, s1], axis=0), xp.stack([nv0, nv1], axis=0)


class MMSEDetector(_BaseEqualizer):
    """MMSE 信道均衡器（依据 srsRAN 规范仅支持 1 层）。"""

    def detect(
        self,
        received_signal: Any,
        channel_matrix: Any,
        noise_variance: float,
        noise_var_est: Optional[Any] = None,
    ) -> EqualizationResult:
        """执行单层 MMSE 信道均衡。"""
        start = time.perf_counter()
        try:
            self.config.validate()
            rx_2d, ch_3d, grid_shape = _normalize_inputs(received_signal, channel_matrix)
            nof_rx_ports, nof_layers, _ = ch_3d.shape

            if not is_supported("MMSE", nof_rx_ports, nof_layers):
                raise ValueError(
                    f"srsRAN MMSE 仅支持 1 层，当前收到 {nof_layers} 层 x {nof_rx_ports} 端口"
                )

            if noise_var_est is None:
                nvar_arr = xp.full(nof_rx_ports, float(noise_variance), dtype=xp.float64)
            else:
                nvar_arr = xp.asarray(noise_var_est, dtype=xp.float64)
                if nvar_arr.shape != (nof_rx_ports,):
                    raise ValueError("noise_var_est 长度必须与接收端口数一致")

            eq_sym, eq_nv = self._equalize_1xn(rx_2d, ch_3d, nvar_arr, "MMSE")
            if grid_shape is not None:
                eq_sym = eq_sym.reshape(nof_layers, grid_shape[0], grid_shape[1])
                eq_nv = eq_nv.reshape(nof_layers, grid_shape[0], grid_shape[1])

            return EqualizationResult(
                symbols=eq_sym,
                noise_variances=eq_nv,
                is_success=True,
                processing_time_us=(time.perf_counter() - start) * 1e6,
                metadata={"method": "MMSE_1xN", "eq_noise_vars": eq_nv},
            )
        except Exception as exc:
            return EqualizationResult(
                is_success=False,
                processing_time_us=(time.perf_counter() - start) * 1e6,
                error_message=str(exc),
            )


def equalize(
    rx_symbols: Any,
    ch_estimates: Any,
    noise_var: Union[float, Any],
    algorithm: str = "ZF",
    tx_scaling: float = 1.0,
) -> Tuple[Any, Any]:
    """统一函数式均衡入口（RFC 0001）。

    Args:
        rx_symbols: 接收信号，[Rx, RE] 或 [Rx, S, K]。
        ch_estimates: 信道矩阵，[Rx, L]、[Rx, L, RE] 或 [Rx, L, S, K]。
        noise_var: 标量噪声方差或长度为 Rx 的每端口噪声方差数组。
        algorithm: "ZF" 或 "MMSE"。
        tx_scaling: 发射端功率缩放因子。

    Returns:
        (eq_symbols, eq_noise_vars)，保留在当前后端设备上。
    """
    algo_upper = algorithm.upper()
    if algo_upper == "ZF":
        det: _BaseEqualizer = ZFDetector(DetectionConfig(DetectionAlgorithm.ZF, tx_scaling=tx_scaling))
    elif algo_upper == "MMSE":
        det = MMSEDetector(DetectionConfig(DetectionAlgorithm.MMSE, tx_scaling=tx_scaling))
    else:
        raise ValueError(f"不支持的均衡算法: {algorithm}")

    if xp.ndim(xp.asarray(noise_var)) == 0:
        res = det.detect(rx_symbols, ch_estimates, float(noise_var))
    else:
        res = det.detect(rx_symbols, ch_estimates, 0.0, noise_var_est=noise_var)

    if not res.is_success:
        raise RuntimeError(res.error_message or "Equalization failed")
    return res.symbols, res.noise_variances
