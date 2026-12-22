# -*- coding: utf-8 -*-
"""
3GPP TS 38.211 MIMO Layer Mapper & Demapper (NumPy / CuPy).

Reference C++ & Standard sources (AGPL-3.0-or-later):
- 3GPP TS 38.211 Section 6.3.1.3 (Uplink) & Section 7.3.1.3 (Downlink)
  Table 7.3.1.3-1: Codeword-to-layer mapping for spatial multiplexing
  (For 3 layers & 2 codewords: CW0 -> layer 0, CW1 -> layers 1, 2)
- srsRAN_Project release_25_10:
  - lib/phy/generic_functions/precoding/channel_precoder_generic.cpp
  - lib/phy/upper/equalization/equalize_zf_2xn.h (interleaved `[L0_RE0, L1_RE0, ...]`)
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

from srsran_cupy.common.backend import xp

from .precoding_constants import MAX_NOF_LAYERS


# 3GPP TS 38.211 Table 7.3.1.3-1: (num_layers, num_codewords) -> tuple of (cw_idx, layer_idx)
LAYER_MAPPING_TABLE = {
    (1, 1): ((0, 0),),
    (2, 1): ((0, 0), (0, 1)),
    (2, 2): ((0, 0), (1, 1)),
    (3, 1): ((0, 0), (0, 1), (0, 2)),
    (3, 2): ((0, 0), (1, 1), (1, 2)),
    (4, 1): ((0, 0), (0, 1), (0, 2), (0, 3)),
    (4, 2): ((0, 0), (0, 1), (1, 2), (1, 3)),
}


def _group_layers_by_codeword(num_layers: int, num_codewords: int) -> Dict[int, List[int]]:
    key = (int(num_layers), int(num_codewords))
    if key not in LAYER_MAPPING_TABLE:
        raise ValueError(
            "Unsupported layer mapping: num_layers={}, num_codewords={}".format(num_layers, num_codewords)
        )
    cw_to_layers = {}  # type: Dict[int, List[int]]
    for cw_idx, layer_idx in LAYER_MAPPING_TABLE[key]:
        cw_to_layers.setdefault(cw_idx, []).append(layer_idx)
    return cw_to_layers


class LayerMapper:
    """Backend-agnostic (NumPy / CuPy) 3GPP TS 38.211 layer mapper and demapper."""

    def __init__(self, max_layers: int = MAX_NOF_LAYERS) -> None:
        if not (1 <= max_layers <= 8):
            raise ValueError("max_layers must be in [1, 8], got {}".format(max_layers))
        self.max_layers = int(max_layers)

    def map_layers(
        self,
        codewords: Sequence[Any],
        num_layers: int,
        output_layout: str = "layer_first",
    ) -> Any:
        """Map 1 or 2 codewords onto `num_layers` spatial layers on the active backend.

        Args:
            codewords: Sequence of 1 or 2 1D arrays.
            num_layers: Target number of spatial layers (1..4).
            output_layout:
                - "layer_first" (default): shape `(num_layers, nof_re)` matching RFC 0001.
                - "interleaved": 1D `[L0_RE0, L1_RE0, ..., L0_RE1, ...]`.
        """
        num_codewords = len(codewords)
        if num_layers < 1 or num_layers > self.max_layers:
            raise ValueError("num_layers {} out of range [1, {}]".format(num_layers, self.max_layers))

        cw_to_layers = _group_layers_by_codeword(num_layers, num_codewords)
        dev_cws = [xp.asarray(cw) for cw in codewords]
        for idx, cw in enumerate(dev_cws):
            if cw.ndim != 1:
                raise ValueError("Codeword {} must be 1D, got shape {}".format(idx, cw.shape))

        layer_len = None  # type: Optional[int]
        for cw_idx, target_layers in cw_to_layers.items():
            n_cw_layers = len(target_layers)
            cw_size = int(dev_cws[cw_idx].shape[0])
            if cw_size % n_cw_layers != 0:
                raise ValueError(
                    "Codeword {} length {} not divisible by assigned layer count {}".format(
                        cw_idx, cw_size, n_cw_layers
                    )
                )
            this_len = cw_size // n_cw_layers
            if layer_len is None:
                layer_len = this_len
            elif layer_len != this_len:
                raise ValueError(
                    "Mismatched symbols per layer across codewords: expected {}, got {} for CW {}".format(
                        layer_len, this_len, cw_idx
                    )
                )

        assert layer_len is not None
        if output_layout not in ("layer_first", "interleaved"):
            raise ValueError("Unsupported output_layout: {}".format(output_layout))

        if num_codewords == 1:
            cw_arr = dev_cws[0]
            if output_layout == "interleaved":
                return cw_arr.copy()
            if num_layers == 1:
                return cw_arr.reshape(1, layer_len).copy()
            return xp.ascontiguousarray(cw_arr.reshape(layer_len, num_layers).T)

        out_dtype = dev_cws[0].dtype
        if dev_cws[1].dtype != out_dtype:
            out_dtype = xp.result_type(dev_cws[0].dtype, dev_cws[1].dtype)

        layers_out = xp.empty((num_layers, layer_len), dtype=out_dtype)

        for cw_idx, target_layers in cw_to_layers.items():
            n_cw_layers = len(target_layers)
            cw_arr = dev_cws[cw_idx].astype(out_dtype, copy=False)
            if n_cw_layers == 1:
                layers_out[target_layers[0], :] = cw_arr
            else:
                layers_out[target_layers[0] : target_layers[-1] + 1, :] = cw_arr.reshape(layer_len, n_cw_layers).T

        if output_layout == "layer_first":
            return layers_out
        return xp.ascontiguousarray(layers_out.T).reshape(-1)

    def demap_layers(
        self,
        layers: Any,
        num_codewords: int,
        num_layers: Optional[int] = None,
        input_layout: str = "auto",
    ) -> List[Any]:
        """Demap equalized symbols or LLRs from spatial layers back to 1 or 2 codewords.

        Supports both `layer_first` 2D `(num_layers, nof_re)` and `interleaved` 1D
        `[L0_RE0, L1_RE0, ...]` equalizer streams (Group 5 interface).
        """
        if isinstance(layers, (list, tuple)):
            stacked = xp.stack([xp.asarray(x) for x in layers], axis=0)
            in_layers = len(layers)
        else:
            arr = xp.asarray(layers)
            if arr.ndim == 2:
                stacked = arr
                in_layers = int(arr.shape[0])
            elif arr.ndim == 1:
                if input_layout == "layer_first":
                    if num_layers is None:
                        num_layers = 1
                    if arr.size % num_layers != 0:
                        raise ValueError(
                            "1D input length {} not divisible by num_layers {}".format(arr.size, num_layers)
                        )
                    stacked = arr.reshape(num_layers, arr.size // num_layers)
                    in_layers = num_layers
                else:
                    if num_layers is None:
                        raise ValueError("num_layers must be specified when demapping a 1D interleaved equalizer stream")
                    if arr.size % num_layers != 0:
                        raise ValueError(
                            "Interleaved length {} not divisible by num_layers {}".format(arr.size, num_layers)
                        )
                    nof_re = arr.size // num_layers
                    stacked = xp.ascontiguousarray(arr.reshape(nof_re, num_layers).T)
                    in_layers = num_layers
            else:
                raise ValueError("Unsupported layers ndim={}, shape={}".format(arr.ndim, arr.shape))

        if num_layers is not None and int(num_layers) != in_layers:
            raise ValueError("Provided num_layers {} != inferred layers {}".format(num_layers, in_layers))

        cw_to_layers = _group_layers_by_codeword(in_layers, num_codewords)
        codewords = []  # type: List[Any]
        for cw_idx in range(num_codewords):
            target_layers = cw_to_layers[cw_idx]
            if len(target_layers) == 1:
                codewords.append(xp.ascontiguousarray(stacked[target_layers[0], :]))
            else:
                sub = stacked[target_layers[0] : target_layers[-1] + 1, :]
                codewords.append(xp.ascontiguousarray(sub.T).reshape(-1))
        return codewords

    @staticmethod
    def to_interleaved(layers: Any) -> Any:
        """Convert `(num_layers, nof_re)` to `[L0_RE0, L1_RE0, ...]`."""
        arr = xp.asarray(layers)
        if arr.ndim != 2:
            raise ValueError("Expected 2D (num_layers, nof_re), got {}".format(arr.shape))
        return xp.ascontiguousarray(arr.T).reshape(-1)

    @staticmethod
    def from_interleaved(interleaved: Any, num_layers: int) -> Any:
        """Convert 1D `[L0_RE0, L1_RE0, ...]` into `(num_layers, nof_re)`."""
        arr = xp.asarray(interleaved)
        if arr.ndim != 1:
            raise ValueError("Expected 1D interleaved array, got {}".format(arr.shape))
        if arr.size % num_layers != 0:
            raise ValueError("Length {} not divisible by num_layers {}".format(arr.size, num_layers))
        nof_re = arr.size // num_layers
        return xp.ascontiguousarray(arr.reshape(nof_re, num_layers).T)

    @staticmethod
    def get_mapping_table(num_layers: int, num_codewords: int) -> Tuple[Tuple[int, int], ...]:
        key = (int(num_layers), int(num_codewords))
        if key not in LAYER_MAPPING_TABLE:
            raise ValueError("Unsupported mapping: layers={}, codewords={}".format(num_layers, num_codewords))
        return LAYER_MAPPING_TABLE[key]


_DEFAULT_MAPPER = LayerMapper()


def map_layers(
    codewords: Sequence[Any],
    num_layers: int,
    output_layout: str = "layer_first",
) -> Any:
    """Functional public entry point for 3GPP layer mapping."""
    return _DEFAULT_MAPPER.map_layers(codewords, num_layers=num_layers, output_layout=output_layout)


def demap_layers(
    layers: Any,
    num_codewords: int,
    num_layers: Optional[int] = None,
    input_layout: str = "auto",
) -> List[Any]:
    """Functional public entry point for 3GPP layer demapping."""
    return _DEFAULT_MAPPER.demap_layers(
        layers,
        num_codewords=num_codewords,
        num_layers=num_layers,
        input_layout=input_layout,
    )


# Backward-compatible alias
LayerMapperGPU = LayerMapper

__all__ = [
    "LAYER_MAPPING_TABLE",
    "LayerMapper",
    "LayerMapperGPU",
    "map_layers",
    "demap_layers",
]
