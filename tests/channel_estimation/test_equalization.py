"""Channel equalization independent reference, RFC 0001 shape, and boundary tests."""

import numpy as np
import pytest

from srsran_cupy import channel_estimation as ce
from srsran_cupy.common import backend


def test_siso_zf_and_mmse_closed_form():
    """SISO 1x1 独立数学参考闭环验证（含符号与输出等效噪声方差）。"""
    xp = backend.xp
    rng = np.random.default_rng(2026)
    nof_re = 64
    h_np = (rng.standard_normal((1, 1, nof_re)) + 1j * rng.standard_normal((1, 1, nof_re))).astype(np.complex64)
    # 避免极小信道导致信噪比奇异
    h_np = np.where(np.abs(h_np) < 0.2, 0.5 + 0.5j, h_np).astype(np.complex64)
    x_np = ((rng.integers(0, 2, (1, nof_re)) * 2 - 1) + 1j * (rng.integers(0, 2, (1, nof_re)) * 2 - 1)).astype(np.complex64) / np.sqrt(2.0)

    # 先按 cbf16 量化构造无噪声接收信号，验证纯信道逆精度
    h_q = backend.to_host(ce.apply_cbf16(h_np))
    y_np = (h_q[:, 0, :] * x_np).astype(np.complex64)
    y_q = backend.to_host(ce.apply_cbf16(y_np))

    noise_var = 0.25
    tx_scaling = 1.4142

    for algo in ("ZF", "MMSE"):
        eq_sym, eq_nv = ce.equalize(xp.asarray(y_np), xp.asarray(h_np), noise_var, algorithm=algo, tx_scaling=tx_scaling)
        assert isinstance(eq_sym, xp.ndarray) and eq_sym.dtype == xp.complex64 and eq_sym.shape == (1, nof_re)
        assert isinstance(eq_nv, xp.ndarray) and eq_nv.dtype == xp.float32 and eq_nv.shape == (1, nof_re)

        expected_sym = y_q / (tx_scaling * h_q[:, 0, :])
        expected_nv = noise_var / ((tx_scaling ** 2) * (np.abs(h_q[:, 0, :]) ** 2))
        np.testing.assert_allclose(backend.to_host(eq_sym), expected_sym, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(backend.to_host(eq_nv), expected_nv, rtol=1e-5, atol=1e-5)


def test_mimo_2x2_zf_analytical_closed_loop():
    """选定 2x2 MIMO ZF 独立线性代数闭环验证（含符号与输出噪声方差）。"""
    xp = backend.xp
    rng = np.random.default_rng(7)
    nof_re = 32
    H_np = (rng.standard_normal((2, 2, nof_re)) + 1j * rng.standard_normal((2, 2, nof_re))).astype(np.complex64)
    # 保证矩阵条件数良好
    for k in range(nof_re):
        H_np[:, :, k] += np.eye(2, dtype=np.complex64) * 2.0

    x_np = ((rng.integers(0, 2, (2, nof_re)) * 2 - 1) + 1j * (rng.integers(0, 2, (2, nof_re)) * 2 - 1)).astype(np.complex64) / np.sqrt(2.0)
    H_q = backend.to_host(ce.apply_cbf16(H_np))
    y_np = np.einsum("ijr,jr->ir", H_q, x_np).astype(np.complex64)

    noise_var = 0.5
    eq_sym, eq_nv = ce.equalize(xp.asarray(y_np), xp.asarray(H_np), noise_var, algorithm="ZF", tx_scaling=1.0)
    assert eq_sym.shape == (2, nof_re) and eq_nv.shape == (2, nof_re)

    y_q = backend.to_host(ce.apply_cbf16(y_np))
    eq_sym_h = backend.to_host(eq_sym)
    eq_nv_h = backend.to_host(eq_nv)

    for k in range(nof_re):
        Hk = H_q[:, :, k].astype(np.complex128)
        W = np.linalg.pinv(Hk)
        ref_x = W @ y_q[:, k].astype(np.complex128)
        ref_nv = noise_var * np.real(np.diag(np.linalg.inv(Hk.conj().T @ Hk)))
        np.testing.assert_allclose(eq_sym_h[:, k], ref_x, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(eq_nv_h[:, k], ref_nv, rtol=1e-4, atol=1e-4)


def test_rfc0001_4d_grid_and_2d_channel():
    """验证 RFC 0001 公共接口：[Rx,S,K] 网格与 [Rx,L,S,K] 信道及 2D 固定信道。"""
    xp = backend.xp
    rng = np.random.default_rng(123)
    rx_grid = (rng.standard_normal((2, 14, 12)) + 1j * rng.standard_normal((2, 14, 12))).astype(np.complex64)
    ch_4d = (rng.standard_normal((2, 2, 14, 12)) + 1j * rng.standard_normal((2, 2, 14, 12))).astype(np.complex64)
    ch_4d += np.eye(2, dtype=np.complex64)[:, :, None, None] * 2.0

    eq_4d, nv_4d = ce.equalize(xp.asarray(rx_grid), xp.asarray(ch_4d), 0.1, algorithm="ZF")
    assert eq_4d.shape == (2, 14, 12) and eq_4d.dtype == xp.complex64
    assert nv_4d.shape == (2, 14, 12) and nv_4d.dtype == xp.float32

    eq_3d, nv_3d = ce.equalize(
        xp.asarray(rx_grid.reshape(2, -1)),
        xp.asarray(ch_4d.reshape(2, 2, -1)),
        0.1,
        algorithm="ZF",
    )
    np.testing.assert_allclose(backend.to_host(eq_4d).reshape(2, -1), backend.to_host(eq_3d))
    np.testing.assert_allclose(backend.to_host(nv_4d).reshape(2, -1), backend.to_host(nv_3d))

    # 2D 固定信道
    ch_2d = np.array([[1.0 + 0.5j], [0.5 - 0.5j]], dtype=np.complex64)
    eq_2d, nv_2d = ce.equalize(xp.asarray(rx_grid), xp.asarray(ch_2d), 0.2, algorithm="MMSE")
    assert eq_2d.shape == (1, 14, 12) and nv_2d.shape == (1, 14, 12)


@pytest.mark.parametrize("bad_nvar", [0.0, -1.0, np.inf, np.nan])
def test_boundary_invalid_noise_variance(bad_nvar):
    """边界条件：0/负/Inf/NaN 噪声方差应输出零符号与 +inf 等效噪声方差。"""
    xp = backend.xp
    rng = np.random.default_rng(9)
    rx = (rng.standard_normal((2, 12)) + 1j * rng.standard_normal((2, 12))).astype(np.complex64)
    ch_2x2 = (rng.standard_normal((2, 2, 12)) + 1j * rng.standard_normal((2, 2, 12))).astype(np.complex64)

    eq_sym, eq_nv = ce.equalize(xp.asarray(rx), xp.asarray(ch_2x2), bad_nvar, algorithm="ZF")
    np.testing.assert_array_equal(backend.to_host(eq_sym), np.zeros((2, 12), dtype=np.complex64))
    assert np.all(np.isinf(backend.to_host(eq_nv)))


def test_mmse_multilayer_rejected():
    """srsRAN MMSE 仅支持单层，多层配置应明确报错。"""
    xp = backend.xp
    rx = xp.ones((2, 4), dtype=xp.complex64)
    ch = xp.ones((2, 2, 4), dtype=xp.complex64)
    with pytest.raises(RuntimeError, match="MMSE"):
        ce.equalize(rx, ch, 0.1, algorithm="MMSE")


def test_mimo_2x2_unequal_port_noise_variances():
    """多端口不等功率/不等噪声方差下，2x2 ZF 应按 sum_p |W_{l,p}|^2 * sigma_p^2 输出方差。"""
    xp = backend.xp
    rng = np.random.default_rng(35)
    nof_re = 16
    H_np = (rng.standard_normal((2, 2, nof_re)) + 1j * rng.standard_normal((2, 2, nof_re))).astype(np.complex64)
    H_np[0] *= 2.0  # 端口 0 功率高于端口 1
    for k in range(nof_re):
        H_np[:, :, k] += np.eye(2, dtype=np.complex64) * 2.5

    rx_np = (rng.standard_normal((2, nof_re)) + 1j * rng.standard_normal((2, nof_re))).astype(np.complex64)
    nvar_ports = np.array([0.8, 0.05], dtype=np.float32)

    eq_sym, eq_nv = ce.equalize(
        xp.asarray(rx_np),
        xp.asarray(H_np),
        xp.asarray(nvar_ports),
        algorithm="ZF",
        tx_scaling=1.5,
    )
    eq_nv_h = backend.to_host(eq_nv)
    H_q = backend.to_host(ce.apply_cbf16(H_np)).astype(np.complex128)

    for k in range(nof_re):
        W_k = np.linalg.pinv(1.5 * H_q[:, :, k])  # [2, 2]
        expected_nv = (np.abs(W_k) ** 2) @ nvar_ports.astype(np.float64)
        np.testing.assert_allclose(eq_nv_h[:, k], expected_nv, rtol=1e-4, atol=1e-5)

    # 任意端口噪声方差无效时应拒绝并输出 inf 方差
    eq_bad, nv_bad = ce.equalize(
        xp.asarray(rx_np),
        xp.asarray(H_np),
        xp.asarray([0.5, 0.0], dtype=np.float32),
        algorithm="ZF",
    )
    np.testing.assert_array_equal(backend.to_host(eq_bad), np.zeros((2, nof_re), dtype=np.complex64))
    assert np.all(np.isinf(backend.to_host(nv_bad)))
