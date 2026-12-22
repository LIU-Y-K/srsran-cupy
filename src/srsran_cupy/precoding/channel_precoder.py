# -*- coding: utf-8 -*-
"""
Channel Precoder (NumPy / CuPy, cuBLAS-free elementwise reduction).

Reference C++ sources (srsRAN_Project release_25_10, AGPL-3.0-or-later):
- include/srsran/phy/generic_functions/precoding/channel_precoder.h
- lib/phy/generic_functions/precoding/channel_precoder_impl.cpp
- lib/phy/generic_functions/precoding/channel_precoder_generic.cpp
- lib/phy/generic_functions/precoding/channel_precoder_avx2.cpp
- lib/phy/support/resource_grid_mapper_impl.cpp

Core formula (verified against channel_precoder_generic.cpp & channel_precoder_test.cpp):
    y[p, i] = sum_{l=0}^{L-1} W[l, p] * x[l, i]
where:
    - X has shape (nof_layers, nof_re), dtype complex64
    - W_lp has shape (nof_layers, nof_ports), W_pl = W_lp.T (no conjugate)
    - Y has shape (nof_ports, nof_re), quantized to cbf16 if `quantize_cbf16=True`.

Note on Orin NX compatibility:
    Small matrix products (L <= 4, P <= 4) use elementwise broadcast multiplication
    followed by sum reduction along the layer axis instead of cuBLAS GEMM (`matmul`),
    avoiding `CUBLAS_STATUS_ALLOC_FAILED` on Jetson Orin NX while keeping identical
    complex64 arithmetic across NumPy and CuPy.
"""

from typing import Any, Optional

from srsran_cupy.common.backend import GPU, xp

from .precoding_constants import NRE, ci8_to_complex64, complex64_to_cbf16
from .precoding_weight_matrix import PrecodingConfiguration, PrecodingWeightMatrix


class ChannelPrecoder:
    """Backend-agnostic (NumPy / CuPy) channel precoder matching srsran::channel_precoder."""

    def __init__(self, default_quantize_cbf16: bool = True) -> None:
        self.default_quantize_cbf16 = bool(default_quantize_cbf16)

    def apply_precoding(
        self,
        input_layers: Any,
        precoding: PrecodingWeightMatrix,
        output: Optional[Any] = None,
        quantize_cbf16: Optional[bool] = None,
    ) -> Any:
        """Apply precoding weights to layer-mapped symbols `(nof_layers, nof_re)`.

        Returns:
            Precoded symbols on active backend, shape `(nof_ports, nof_re)`, dtype `complex64`.
        """
        x = xp.asarray(input_layers, dtype=xp.complex64)
        if x.ndim != 2:
            raise ValueError("input_layers must be 2D (nof_layers, nof_re), got {}".format(x.shape))

        nof_layers, nof_re = int(x.shape[0]), int(x.shape[1])
        nof_tx_ports = precoding.get_nof_ports()

        if nof_tx_ports < nof_layers:
            raise ValueError(
                "Number of TX ports ({}) must be >= number of layers ({})".format(nof_tx_ports, nof_layers)
            )
        if nof_layers != precoding.get_nof_layers():
            raise ValueError(
                "Input layers ({}) does not match precoding matrix layers ({})".format(
                    nof_layers, precoding.get_nof_layers()
                )
            )

        do_q = self.default_quantize_cbf16 if quantize_cbf16 is None else bool(quantize_cbf16)

        if output is not None and output.shape != (nof_tx_ports, nof_re):
            raise ValueError(
                "Output buffer shape {} does not match expected ({}, {})".format(
                    output.shape, nof_tx_ports, nof_re
                )
            )

        if GPU:
            from ._gpu_kernels import apply_precoding_fused_gpu

            return apply_precoding_fused_gpu(
                x,
                precoding.to_layer_by_port(),
                nof_layers,
                nof_tx_ports,
                nof_re,
                do_q,
                output=output,
            )

        # NumPy path: elementwise broadcast + reduction (L <= 4, P <= 4)
        w_pl = precoding.to_port_by_layer()  # (nof_ports, nof_layers), plain transpose
        y = xp.sum(w_pl[:, :, None] * x[None, :, :], axis=1).astype(xp.complex64, copy=False)

        if do_q:
            y = complex64_to_cbf16(y)

        if output is not None:
            output[...] = y
            return output
        return y

    def apply_layer_map_and_precoding(
        self,
        input_symbols: Any,
        precoding: PrecodingWeightMatrix,
        output: Optional[Any] = None,
        quantize_cbf16: Optional[bool] = None,
    ) -> Any:
        """Fuse interleaved layer mapping and precoding.

        Matches `channel_precoder_generic::apply_layer_map_and_precoding`:
        `input_symbols` has interleaved layout `[L0_RE0, L1_RE0, ..., L0_RE1, ...]`
        with length `nof_layers * nof_re` (supports `ci8_t` int8 `(N, 2)` or `complex64`).
        """
        nof_layers = precoding.get_nof_layers()
        nof_tx_ports = precoding.get_nof_ports()
        if nof_tx_ports < nof_layers:
            raise ValueError(
                "Number of TX ports ({}) must be >= number of layers ({})".format(nof_tx_ports, nof_layers)
            )

        do_q = self.default_quantize_cbf16 if quantize_cbf16 is None else bool(quantize_cbf16)

        if GPU:
            raw = xp.asarray(input_symbols)
            if raw.dtype == xp.int8:
                if raw.ndim != 2 or raw.shape[-1] != 2:
                    raise ValueError("int8 ci8 array must have shape (N, 2), got {}".format(raw.shape))
                total_syms = int(raw.shape[0])
                is_ci8 = True
            else:
                raw = raw.astype(xp.complex64, copy=False)
                if raw.ndim != 1:
                    raise ValueError("input_symbols must be 1D (or int8 (N, 2)), got shape {}".format(raw.shape))
                total_syms = int(raw.size)
                is_ci8 = False

            if total_syms % nof_layers != 0:
                raise ValueError(
                    "Input size ({}) must be a multiple of precoding layers ({})".format(total_syms, nof_layers)
                )
            nof_re = total_syms // nof_layers
            if output is not None and output.shape != (nof_tx_ports, nof_re):
                raise ValueError(
                    "Output buffer shape {} does not match expected ({}, {})".format(
                        output.shape, nof_tx_ports, nof_re
                    )
                )

            from ._gpu_kernels import apply_interleaved_precoding_fused_gpu

            return apply_interleaved_precoding_fused_gpu(
                raw,
                precoding.to_layer_by_port(),
                nof_layers,
                nof_tx_ports,
                nof_re,
                do_q,
                is_ci8=is_ci8,
                output=output,
            )

        x_1d = ci8_to_complex64(input_symbols)
        if x_1d.ndim != 1:
            raise ValueError("input_symbols must be 1D (or int8 (N, 2)), got shape {}".format(x_1d.shape))

        if x_1d.size % nof_layers != 0:
            raise ValueError(
                "Input size ({}) must be a multiple of precoding layers ({})".format(x_1d.size, nof_layers)
            )

        nof_re = x_1d.size // nof_layers
        x_layers = xp.ascontiguousarray(x_1d.reshape(nof_re, nof_layers).T)
        return self.apply_precoding(x_layers, precoding, output=output, quantize_cbf16=quantize_cbf16)

    def apply_precoding_multi_prg(
        self,
        input_layers: Any,
        precoding_config: PrecodingConfiguration,
        nof_rbs: Optional[int] = None,
        quantize_cbf16: Optional[bool] = None,
    ) -> Any:
        """Apply per-PRG precoding across contiguous RBs in a single vectorized call."""
        x = xp.asarray(input_layers, dtype=xp.complex64)
        if x.ndim != 2:
            raise ValueError("input_layers must be 2D (nof_layers, nof_re), got {}".format(x.shape))

        nof_layers, nof_re = int(x.shape[0]), int(x.shape[1])
        if nof_layers != precoding_config.get_nof_layers():
            raise ValueError(
                "Input layers {} != config layers {}".format(nof_layers, precoding_config.get_nof_layers())
            )
        if nof_rbs is None:
            if nof_re % NRE != 0:
                raise ValueError("nof_re ({}) must be divisible by NRE (12) when nof_rbs is omitted".format(nof_re))
            nof_rbs = nof_re // NRE
        elif nof_rbs * NRE != nof_re:
            raise ValueError("nof_rbs * 12 ({}) != nof_re ({})".format(nof_rbs * NRE, nof_re))

        nof_prg = precoding_config.get_nof_prg()
        prg_size = precoding_config.get_prg_size()
        nof_ports = precoding_config.get_nof_ports()

        if nof_prg == 1:
            return self.apply_precoding(
                x, precoding_config.get_prg_coefficients(0), quantize_cbf16=quantize_cbf16
            )

        re_per_prg = prg_size * NRE
        max_supported_re = nof_prg * re_per_prg
        if nof_re > max_supported_re:
            raise ValueError(
                "nof_re ({}) exceeds precoding_config coverage ({} PRGs * {} RE = {})".format(
                    nof_re, nof_prg, re_per_prg, max_supported_re
                )
            )

        w_tensor = precoding_config.as_tensor()  # (nof_prg, nof_layers, nof_ports)
        do_q = self.default_quantize_cbf16 if quantize_cbf16 is None else bool(quantize_cbf16)

        if GPU:
            from ._gpu_kernels import apply_multi_prg_precoding_fused_gpu

            return apply_multi_prg_precoding_fused_gpu(
                x, w_tensor, nof_layers, nof_ports, nof_re, re_per_prg, do_q
            )

        if nof_re % re_per_prg == 0:
            used_prg = nof_re // re_per_prg
            x_blk = x.reshape(nof_layers, used_prg, re_per_prg)  # (L, G, R)
            # w_plg: (P, L, G) * x_blk: (1, L, G, R) -> sum over L -> (P, G, R)
            w_plg = xp.transpose(w_tensor[:used_prg], (2, 1, 0))
            y_blk = xp.sum(w_plg[:, :, :, None] * x_blk[None, :, :, :], axis=1).astype(xp.complex64, copy=False)
            y = y_blk.reshape(nof_ports, nof_re)
        else:
            prg_idx = xp.arange(nof_re, dtype=xp.int32) // xp.int32(re_per_prg)
            w_per_re = w_tensor[prg_idx]  # (nof_re, nof_layers, nof_ports)
            w_plr = xp.transpose(w_per_re, (2, 1, 0))  # (P, L, R)
            y = xp.sum(w_plr * x[None, :, :], axis=1).astype(xp.complex64, copy=False)

        if do_q:
            y = complex64_to_cbf16(y)
        return xp.ascontiguousarray(y)


_DEFAULT_PRECODER_Q = ChannelPrecoder(default_quantize_cbf16=True)
_DEFAULT_PRECODER_RAW = ChannelPrecoder(default_quantize_cbf16=False)


def create_channel_precoder(quantize_cbf16: bool = True) -> ChannelPrecoder:
    """Factory matching srsran::create_channel_precoder_factory."""
    return ChannelPrecoder(default_quantize_cbf16=quantize_cbf16)


def apply_precoding(
    input_layers: Any,
    precoding: PrecodingWeightMatrix,
    output: Optional[Any] = None,
    quantize_cbf16: bool = True,
) -> Any:
    """Functional public entry point for channel precoding."""
    precoder = _DEFAULT_PRECODER_Q if quantize_cbf16 else _DEFAULT_PRECODER_RAW
    return precoder.apply_precoding(
        input_layers, precoding, output=output, quantize_cbf16=quantize_cbf16
    )


# Backward-compatible aliases
ChannelPrecoderGPU = ChannelPrecoder
create_channel_precoder_gpu = create_channel_precoder

__all__ = [
    "ChannelPrecoder",
    "ChannelPrecoderGPU",
    "create_channel_precoder",
    "create_channel_precoder_gpu",
    "apply_precoding",
]
