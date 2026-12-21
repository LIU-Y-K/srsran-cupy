"""Stage diagnostics contracts. Use ordinary functions, no radio or CUDA required."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage_timing import Trace, boundaries, distributions, paths, validate


def inner():
    return 3


def outer():
    first = inner()
    last = first + 1
    return last


def test_nested_intervals_and_return_value():
    lines = boundaries(outer, [("first", "inline"), ("last", None)])
    syncs = []
    trace = Trace({outer.__code__: "parent", inner.__code__: "child"},
                  {outer.__code__: lines}, lambda: syncs.append(True))
    with trace.capture():
        result = outer()
    assert result == 4 and len(syncs) == 6
    assert paths(trace.events) == ["parent", "parent/inline", "parent/inline/child"]
    assert sum(e["self_ns"] for e in trace.events) == trace.events[0]["ns"]
    assert sys.gettrace() is None


def test_missing_boundary():
    with pytest.raises(ValueError, match="boundary"):
        boundaries(outer, [("absent", "inline")])
    with pytest.raises(ValueError, match="order"):
        boundaries(outer, [("last", "inline"), ("first", None)])


def test_missing_call_and_trace_cleanup():
    with pytest.raises(ValueError, match="Incomplete"):
        with Trace({inner.__code__: "missing"}, {}, lambda: None).capture():
            pass
    with pytest.raises(RuntimeError, match="failure"):
        with Trace({}, {}, lambda: None).capture():
            raise RuntimeError("failure")
    assert sys.gettrace() is None


def test_repeated_calls_and_warmup():
    event = dict(stage="op", ns=500000, self_ns=500000, parent=None)
    row = dict(ok=True, direction="pdsch", index=0, events=[event, event],
               resident_ns=1000000, traced_ns=2000000)
    stats = list(distributions([dict(row, index=-1), row]))
    assert len(stats) == 3
    assert stats[-1] == dict(stage="op", direction="pdsch", calls=2, slots=1,
                             median_ms=1, p95_ms=1, p99_ms=1, max_ms=1, self_median_ms=1)
    with pytest.raises(ValueError, match="Failed"):
        list(distributions([dict(row, ok=False)]))


def _minimal_events(direction="pdsch", include_init=True, include_demap=True):
    events = [dict(stage=stage, parent=None) for stage in (
        "tx", "OfdmModulator.modulate_batch", "apply_channel", "OfdmDemodulator.demodulate_batch", "rx")]

    def add(parent, *names):
        for name in names:
            events.append(dict(stage=name, parent=parent))
            parent = len(events) - 1
        return parent

    for parent in (0, 4):
        add(parent, "plan_resources")
        add(parent, "generate_dmrs")
        add(parent, "gold_bits")
    dmrs_audit = add(0, "dmrs_gold_audit")
    add(dmrs_audit, "gold_bits")
    add(0, "bf16_compatible")
    tx_scram = add(0, "scramble_bits")
    add(tx_scram, "Scrambler.scramble_bits")
    if include_init:
        add(tx_scram, "Scrambler.__init__", "GoldSequenceGenerator.__init__")
    tx_mod = add(0, "modulate")
    add(tx_mod, "ModulationMapper.modulate")
    rx_demod = add(4, "public_soft_demodulate")
    add(rx_demod, "DemodulationMapper.demodulate_soft")
    if include_demap:
        add(rx_demod, "demap")
    rx_descram = add(4, "descramble_llr")
    add(rx_descram, "Descrambler.descramble_soft")
    if include_init:
        add(rx_descram, "Descrambler.__init__", "GoldSequenceGenerator.__init__")
    if direction == "pusch":
        add(4, "bf16_compatible")
        est = add(4, "estimate_ports")
        add(est, "estimate")
        add(est, "dc_mask")
        audit = add(est, "port_audit")
        add(audit, "_audit_arrays")
        add(4, "demux_decode")
    return events


def test_optional_calls_record_when_hit_and_reject_unknown():
    trace = Trace({outer.__code__: "parent", inner.__code__: "child"}, {}, lambda: None,
                  optional={inner.__code__})
    with trace.capture():
        assert outer() == 4
    assert paths(trace.events) == ["parent", "parent/child"]

    # Missing required outer must still fail even when inner is optional.
    with pytest.raises(ValueError, match="parent"):
        with Trace({outer.__code__: "parent", inner.__code__: "child"}, {}, lambda: None,
                   optional={inner.__code__}).capture():
            assert inner() == 3

    def wrapper():
        return 1

    ok = Trace({wrapper.__code__: "w", inner.__code__: "child"}, {}, lambda: None,
               optional={inner.__code__})
    with ok.capture():
        assert wrapper() == 1
    assert paths(ok.events) == ["w"]

    with pytest.raises(ValueError, match="Optional"):
        Trace({outer.__code__: "parent"}, {}, lambda: None, optional={inner.__code__})


def test_validate_respects_gpu_caching_and_audit_layout():
    assert validate(_minimal_events("pdsch", True, True), "pdsch", gpu=False)
    with pytest.raises(ValueError, match="Scrambler.__init__"):
        validate(_minimal_events("pdsch", False, True), "pdsch", gpu=False)
    with pytest.raises(ValueError, match="demap"):
        validate(_minimal_events("pdsch", True, False), "pdsch", gpu=False)

    assert validate(_minimal_events("pdsch", False, False), "pdsch", gpu=True)
    pusch_gpu = _minimal_events("pusch", False, False)
    assert validate(pusch_gpu, "pusch", gpu=True)
    missing_audit = [e for e in pusch_gpu if e["stage"] != "_audit_arrays"]
    with pytest.raises(ValueError, match="port_audit/_audit_arrays"):
        validate(missing_audit, "pusch", gpu=True)


def test_missing_rx_gold():
    events = [dict(stage=stage, parent=None) for stage in (
        "tx", "OfdmModulator.modulate_batch", "apply_channel", "OfdmDemodulator.demodulate_batch", "rx")]
    for parent in (0, 4):
        events.extend(dict(stage=stage, parent=parent) for stage in ("plan_resources", "generate_dmrs"))
    events.append(dict(stage="gold_bits", parent=0))
    with pytest.raises(ValueError, match="rx/gold_bits"):
        validate(events, "pdsch")
