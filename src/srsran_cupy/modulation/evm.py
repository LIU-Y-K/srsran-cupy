from __future__ import annotations

from srsran_cupy.common.backend import xp

from ._cache import cache_registry, execution_context_key
from .modulation import ModulationMapper, _default_modulation_mapper
from .types import ChannelModulationConfig, ModulationScheme


class EvmCalculator:
    def __init__(
        self,
        modulator: ModulationMapper | None = None,
        config: ChannelModulationConfig | None = None,
    ) -> None:
        self._modulator = modulator if modulator is not None else ModulationMapper(config=config)

    def calculate(
        self,
        soft_bits: xp.ndarray,
        symbols: xp.ndarray,
        scheme: ModulationScheme,
    ) -> float:
        soft_arr = xp.asarray(soft_bits, dtype=xp.int8).ravel()
        sym_arr = xp.asarray(symbols, dtype=xp.complex64).ravel()
        nof_symbols = int(sym_arr.size)
        expected_bits = nof_symbols * scheme.bits_per_symbol

        if int(soft_arr.size) != expected_bits:
            raise ValueError(
                f"Soft bit length {int(soft_arr.size)} does not match {nof_symbols} symbols * {scheme.bits_per_symbol}."
            )

        if nof_symbols == 0:
            return 0.0

        hard_bits = (soft_arr <= 0).astype(xp.uint8)
        remodulated = self._modulator.modulate(hard_bits, scheme)
        return self.calculate_against_reference(sym_arr, remodulated)

    def calculate_against_reference(
        self,
        rx_symbols: xp.ndarray,
        ref_symbols: xp.ndarray,
    ) -> float:
        rx = xp.asarray(rx_symbols, dtype=xp.complex64).ravel()
        ref = xp.asarray(ref_symbols, dtype=xp.complex64).ravel()

        if int(rx.size) != int(ref.size):
            raise ValueError(
                f"Symbol length mismatch: rx_symbols has {int(rx.size)}, ref_symbols has {int(ref.size)}."
            )

        if int(rx.size) == 0:
            return 0.0

        diff = rx - ref
        err_power = diff.real * diff.real + diff.imag * diff.imag
        mean_power = xp.mean(err_power, dtype=xp.float64)
        return float(xp.sqrt(mean_power).item())


def _default_evm_calculator(config: ChannelModulationConfig | None = None) -> EvmCalculator:
    resolved = config if config is not None else ChannelModulationConfig()
    ctx_key = execution_context_key()
    return cache_registry.instances.get_or_create(
        (ctx_key, "evm_calculator", resolved),
        lambda: EvmCalculator(modulator=_default_modulation_mapper(resolved), config=resolved),
    )


def calculate_evm(
    soft_bits: xp.ndarray,
    symbols: xp.ndarray,
    scheme: ModulationScheme,
    config: ChannelModulationConfig | None = None,
) -> float:
    return _default_evm_calculator(config).calculate(soft_bits, symbols, scheme)
