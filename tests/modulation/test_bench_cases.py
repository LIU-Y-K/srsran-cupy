from __future__ import annotations

import hashlib
from pathlib import Path
import sys

from srsran_cupy.common.backend import to_host, xp


def _load_bench_cases():
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from bench.modulation.cases import ModulationBenchConfig, workloads

    return ModulationBenchConfig, workloads


def test_modulation_bench_workloads_count_and_uniqueness():
    _, workloads = _load_bench_cases()
    entries = list(workloads(xp))
    keys = []
    operations = set()
    case_labels = []
    for case, parameters, ops in entries:
        assert isinstance(case, str) and case
        assert isinstance(parameters, list) and all(isinstance(v, int) for v in parameters)
        case_labels.append(case)
        for op_name in ops:
            keys.append((case, op_name))
            operations.add(op_name)

    assert len(keys) == 30
    assert len(set(keys)) == len(keys)
    assert operations == {
        "modulate",
        "demodulate_soft",
        "scramble_bits",
        "descramble_soft",
        "bit_pack",
        "bit_unpack",
        "evm",
    }
    for scheme_label in ("pi/2-BPSK", "QPSK", "16QAM", "64QAM", "256QAM"):
        assert any(label.startswith(f"{scheme_label}, N=") for label in case_labels)


def test_modulation_bench_workloads_execute_and_validate_outputs():
    _, workloads = _load_bench_cases()
    expected_dtypes = {
        "modulate": xp.complex64,
        "demodulate_soft": xp.int8,
        "scramble_bits": xp.uint8,
        "descramble_soft": xp.int8,
        "bit_pack": xp.uint8,
        "bit_unpack": xp.uint8,
        "evm": xp.float32,
    }
    for case, parameters, ops in workloads(xp):
        for op_name, (data, call) in ops.items():
            assert isinstance(data, xp.ndarray), f"Input not on active backend for {case} {op_name}"
            output = call()
            assert isinstance(output, xp.ndarray), f"Output not on active backend for {case} {op_name}"
            assert output.dtype == expected_dtypes[op_name]

            if op_name == "modulate":
                qm, nof_symbols = parameters
                assert output.shape == (nof_symbols,)
                assert data.shape == (nof_symbols * qm,)
            elif op_name == "demodulate_soft":
                qm, nof_symbols = parameters
                assert output.shape == (nof_symbols * qm,)
                host_llrs = to_host(output)
                assert int(host_llrs.min()) >= -120 and int(host_llrs.max()) <= 120
            elif op_name == "scramble_bits":
                length = parameters[0]
                assert output.shape == (length,)
                host_bits = to_host(output)
                assert set(host_bits.tolist()).issubset({0, 1})
            elif op_name == "descramble_soft":
                length = parameters[0]
                assert output.shape == (length,)
                host_llrs = to_host(output)
                assert int(host_llrs.min()) >= -120 and int(host_llrs.max()) <= 120
            elif op_name == "bit_pack":
                length = parameters[0]
                assert output.shape == ((length + 7) // 8,)
            elif op_name == "bit_unpack":
                length = parameters[0]
                assert output.shape == (length,)
                host_bits = to_host(output)
                assert set(host_bits.tolist()).issubset({0, 1})
            elif op_name == "evm":
                assert output.shape == (1,)
                evm_val = float(to_host(output)[0])
                assert 0.0 <= evm_val < 0.1


def test_modulation_bench_workloads_deterministic_inputs():
    config_cls, workloads = _load_bench_cases()
    config = config_cls()
    assert config.noise_std > 0.0
    first = {
        (case, op_name): hashlib.sha256(to_host(data).tobytes()).hexdigest()
        for case, _, ops in workloads(xp)
        for op_name, (data, _) in ops.items()
    }
    second = {
        (case, op_name): hashlib.sha256(to_host(data).tobytes()).hexdigest()
        for case, _, ops in workloads(xp)
        for op_name, (data, _) in ops.items()
    }
    assert first == second
