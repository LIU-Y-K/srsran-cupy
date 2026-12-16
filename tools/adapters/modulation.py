"""Bind the original pytest cases to the release_25_10 mapper definitions."""
from pathlib import Path
import tarfile


PARAMETER = "case"
VECTORS = Path("tests/vectors/modulation")
BITS = {"BPSK": 1, "PI_2_BPSK": 1, "QPSK": 2, "QAM16": 4, "QAM64": 6, "QAM256": 8}


def definitions(kind):
    # Order and lengths from the two *_mapper_test_data.h headers.
    schemes = [s for s in BITS if kind == "demodulation" or s != "PI_2_BPSK"]
    for index, scheme in enumerate(schemes * 2):
        yield index, (257 if index < len(schemes) else 997), scheme, BITS[scheme]


def expected_parameters():
    expected = {}
    for kind in ("modulation", "demodulation"):
        prefix = f"tests/modulation/test_{kind}_official.py::test_"
        for case in definitions(kind):
            index, size, scheme, _ = case
            node = f"{kind}_official_vectors_exact_match[vec{index}_{scheme}_{size}]"
            expected[prefix + node] = case
            if kind == "modulation":
                expected[prefix + f"modulate_ci8_official_vectors[ci8_vec{index}_{scheme}]"] = case
            elif size == 257:
                for edge in ("symbol_infinity", "symbol_zero", "symbol_nan", "infinity_over_infinity"):
                    expected[prefix + f"demodulation_{edge}[{scheme}]"] = case
                for noise in ("Zero", "Infinity", "Negative", "NaN"):
                    expected[prefix + f"demodulation_invalid_noise_variance_edge_cases[{scheme}-Noise{noise}]"] = case
    return expected


def check_archive(kind):
    expected = {}
    for index, size, _, qm in definitions(kind):
        if kind == "modulation":
            sizes = dict(input=size * qm, output=8 * size)
        else:
            sizes = dict(input=8 * size, noisevar=4 * size, soft_bits=size * qm, hard_bits=size * qm)
        for field, length in sizes.items():
            expected[f"{kind}_mapper_test_{field}{index}.dat"] = length
    with tarfile.open(VECTORS / f"{kind}_mapper_test_data.tar.gz", "r:gz") as archive:
        entries = archive.getmembers()
    if (len(entries) != len(expected) or any(not m.isfile() for m in entries)
            or {m.name.removeprefix("./"): m.size for m in entries} != expected):
        raise ValueError(f"Unexpected {kind} archive contents")
    return len(entries)


def check(audit, result):
    actual = {node: (c.index, c.nsymbols, c.scheme.name, c.scheme.bits_per_symbol)
              for node, c in audit.parameters.items()}
    expected = expected_parameters()
    if actual != expected:
        changed = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
        raise ValueError(f"Mapper parameters differ from release_25_10: {changed[:3]}")
    members = check_archive("modulation") + check_archive("demodulation")
    result["tests"]["coverage"] = dict(modulation=10, ci8=10, demodulation=12, edge_cases=48,
                                       parameters=len(actual), members=members)
