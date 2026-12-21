from __future__ import annotations

from dataclasses import dataclass
from functools import partial


@dataclass(frozen=True)
class ModulationBenchConfig:
    seed: int = 202604
    symbol_counts: tuple[int, ...] = (2880, 27648)
    scramble_lengths: tuple[int, ...] = (2880, 16384)
    bit_tool_lengths: tuple[int, ...] = (11520, 165888)
    evm_cases: tuple[tuple[str, int], ...] = (("QAM64", 2880), ("QAM256", 27648))
    rnti: int = 4660
    n_id: int = 42
    scramble_offset: int = 0
    noise_std: float = 0.01


def _verify_array(array, xp, expected_shape, expected_dtype, label):
    if not isinstance(array, xp.ndarray):
        raise RuntimeError(f"Unexpected backend array for {label}")
    if tuple(array.shape) != tuple(expected_shape) or array.dtype != expected_dtype:
        raise ValueError(f"Unexpected shape or dtype for {label}: {array.shape} {array.dtype}")


def _measure_evm(xp, calculator, soft_bits, rx_symbols, scheme):
    value = calculator.calculate(soft_bits, rx_symbols, scheme)
    return xp.asarray([value], dtype=xp.float32)


def workloads(xp):
    import numpy as np
    from srsran_cupy.modulation import (
        DemodulationMapper,
        Descrambler,
        EvmCalculator,
        ModulationMapper,
        ModulationScheme,
        Scrambler,
        bit_pack,
        bit_unpack,
        compute_pdsch_c_init,
        hard_decision,
    )

    config = ModulationBenchConfig()
    rng = np.random.default_rng(config.seed)
    mapper = ModulationMapper()
    demodulator = DemodulationMapper()
    scrambler = Scrambler()
    descrambler = Descrambler(scrambler.generator)
    evm_calculator = EvmCalculator(modulator=mapper)
    noise_var_scalar = np.float32(2.0 * config.noise_std * config.noise_std)

    schemes = (
        ModulationScheme.PI_2_BPSK,
        ModulationScheme.QPSK,
        ModulationScheme.QAM16,
        ModulationScheme.QAM64,
        ModulationScheme.QAM256,
    )
    evm_inputs = {}

    for nof_symbols in config.symbol_counts:
        noise_vars = xp.full(nof_symbols, noise_var_scalar, dtype=xp.float32)
        for scheme in schemes:
            qm = scheme.bits_per_symbol
            nof_bits = nof_symbols * qm
            bits_host = rng.integers(0, 2, size=nof_bits, dtype=np.uint8)
            bits = xp.asarray(bits_host)
            tx_symbols = mapper.modulate(bits, scheme)
            _verify_array(tx_symbols, xp, (nof_symbols,), xp.complex64, f"modulate:{scheme.name}:{nof_symbols}")

            noise_re = rng.normal(0.0, config.noise_std, size=nof_symbols).astype(np.float32)
            noise_im = rng.normal(0.0, config.noise_std, size=nof_symbols).astype(np.float32)
            noise = xp.asarray((noise_re + 1j * noise_im).astype(np.complex64))
            rx_symbols = tx_symbols + noise

            soft_bits = demodulator.demodulate_soft(rx_symbols, noise_vars, scheme)
            _verify_array(soft_bits, xp, (nof_bits,), xp.int8, f"demodulate_soft:{scheme.name}:{nof_symbols}")
            recovered = hard_decision(soft_bits, packed=False).bits
            if not bool(xp.array_equal(recovered, bits)):
                raise RuntimeError(f"Modulation roundtrip failed for {scheme.name}, N={nof_symbols}")

            evm_inputs[(scheme.name, nof_symbols)] = (soft_bits, rx_symbols, scheme)
            yield f"{scheme.label}, N={nof_symbols}", [qm, nof_symbols], {
                "modulate": (bits, partial(mapper.modulate, bits, scheme)),
                "demodulate_soft": (rx_symbols, partial(demodulator.demodulate_soft, rx_symbols, noise_vars, scheme)),
            }

    c_init = compute_pdsch_c_init(config.rnti, config.n_id, q=0)
    for length in config.scramble_lengths:
        bits_host = rng.integers(0, 2, size=length, dtype=np.uint8)
        bits = xp.asarray(bits_host)
        scrambled = scrambler.scramble_bits(bits, c_init=c_init, offset=config.scramble_offset)
        _verify_array(scrambled, xp, (length,), xp.uint8, f"scramble_bits:{length}")
        unscrambled = scrambler.scramble_bits(scrambled, c_init=c_init, offset=config.scramble_offset)
        if not bool(xp.array_equal(unscrambled, bits)):
            raise RuntimeError(f"Scrambler roundtrip failed for L={length}")

        llrs_host = rng.integers(-120, 121, size=length, dtype=np.int8)
        llrs = xp.asarray(llrs_host)
        descrambled = descrambler.descramble_soft(llrs, c_init=c_init, offset=config.scramble_offset)
        _verify_array(descrambled, xp, (length,), xp.int8, f"descramble_soft:{length}")
        restored = descrambler.descramble_soft(descrambled, c_init=c_init, offset=config.scramble_offset)
        if not bool(xp.array_equal(restored, llrs)):
            raise RuntimeError(f"Descrambler roundtrip failed for L={length}")

        yield f"Gold L={length}, offset={config.scramble_offset}", [length, c_init, config.scramble_offset], {
            "scramble_bits": (bits, partial(scrambler.scramble_bits, bits, c_init=c_init, offset=config.scramble_offset)),
            "descramble_soft": (
                llrs,
                partial(descrambler.descramble_soft, llrs, c_init=c_init, offset=config.scramble_offset),
            ),
        }

    for length in config.bit_tool_lengths:
        bits_host = rng.integers(0, 2, size=length, dtype=np.uint8)
        bits = xp.asarray(bits_host)
        packed = bit_pack(bits, offset=0)
        _verify_array(packed, xp, ((length + 7) // 8,), xp.uint8, f"bit_pack:{length}")
        unpacked = bit_unpack(packed, length, offset=0)
        _verify_array(unpacked, xp, (length,), xp.uint8, f"bit_unpack:{length}")
        if not bool(xp.array_equal(unpacked, bits)):
            raise RuntimeError(f"Bit pack/unpack roundtrip failed for L={length}")

        yield f"Bits L={length}", [length], {
            "bit_pack": (bits, partial(bit_pack, bits, offset=0)),
            "bit_unpack": (packed, partial(bit_unpack, packed, length, offset=0)),
        }

    for scheme_name, nof_symbols in config.evm_cases:
        soft_bits, rx_symbols, scheme = evm_inputs[(scheme_name, nof_symbols)]
        evm_call = partial(_measure_evm, xp, evm_calculator, soft_bits, rx_symbols, scheme)
        evm_out = evm_call()
        _verify_array(evm_out, xp, (1,), xp.float32, f"evm:{scheme_name}:{nof_symbols}")
        evm_value = float(evm_out[0].item())
        if not 0.0 <= evm_value < 0.1:
            raise RuntimeError(f"Unexpected EVM value {evm_value} for {scheme_name}, N={nof_symbols}")

        yield f"EVM {scheme.label}, N={nof_symbols}", [scheme.bits_per_symbol, nof_symbols], {
            "evm": (rx_symbols, evm_call),
        }
