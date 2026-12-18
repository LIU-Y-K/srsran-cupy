"""Audit the original equalizer definitions, including explicit rejection cases."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile


PARAMETER = "case_def"
# release_25_10 channel_equalizer_test_data.h, sorted tuples in member test order
# (RE, layers, Rx, noise variance, scaling, algorithm, original file ID).
DEFINITIONS_SHA256 = "12f3b5b2fe0aeb6c3af4868740293fa138b73a0c230ce0e02eff7b60b9f3c0e2"
ARCHIVE = Path("tests/vectors/channel_estimation/channel_equalizer_test_data.tar.gz")


def check(audit, result):
    cases = audit.parameters
    digest = hashlib.sha256(json.dumps(sorted(cases.values()), separators=(",", ":")).encode()).hexdigest()
    if digest != DEFINITIONS_SHA256:
        raise ValueError("Equalizer parameters differ from release_25_10")

    members = {}
    counts = Counter()
    for node, (n_re, layers, rx, _, _, algorithm, number) in cases.items():
        supported = layers == 1 or (algorithm == "ZF" and layers == 2)
        test = "official_equalizer_vectors" if supported else "unsupported_equalizer_configs"
        if not node.startswith(f"tests/channel_estimation/test_equalization_vectors.py::test_{test}["):
            raise ValueError(f"Incorrect equalizer case classification: {number}")
        counts["numeric" if supported else "rejected"] += 1
        sizes = dict(input_rx_symbols=8 * rx * n_re, input_ch_estimates=8 * rx * layers * n_re,
                     output_eq_symbols=8 * layers * n_re, output_eq_noise_vars=4 * layers * n_re)
        for kind, size in sizes.items():
            members[f"channel_equalizer_test_{kind}{number}.dat"] = size

    # Verify all entries, including files not opened by the negative tests. Never extract.
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        entries = archive.getmembers()
    if (len(entries) != len(members) or any(not m.isfile() for m in entries)
            or {m.name: m.size for m in entries} != members):
        raise ValueError("Unexpected equalizer archive contents")
    other = Counter(node.split("::")[0] for node in audit.selected if node not in cases)
    if other != {"tests/channel_estimation/test_equalization.py": 9,
                 "tests/channel_estimation/test_estimator.py": 2}:
        raise ValueError("Incomplete equalizer or estimator coverage")
    result["tests"]["coverage"] = dict(definitions=len(cases), **counts, members=len(members),
                                       equalizer=9, estimator=2, definitions_sha256=digest)
