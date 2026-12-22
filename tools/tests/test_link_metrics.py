"""Deterministic RFC 0007 counterexamples; no radio or timing hardware required."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from link_metrics import delivery, main, quality


def complete(i, errors=0, crc=True):
    return dict(id=i, state='complete', error_bits=errors, crc_ok=crc)


def test_missing_and_undetected():
    plan = dict(count=10, tb_bits=336)
    rows = [complete(i) for i in range(8)] + [complete(8, 3), dict(id=9, state='missing')]
    result = quality(plan, reversed(rows))
    assert result['bler'] == 0.2 and result['undetected'] == 1
    assert result['missing_bits'] == 336 and result['compared_bits'] == 9 * 336
    assert result['ber'] == 3 / (9 * 336)


def test_bad_crc_counts_once_even_with_bit_errors():
    result = quality(dict(count=2, tb_bits=10), [complete(0, 2, False), complete(1, 0, False)])
    assert result['failed'] == result['crc_failed'] == 2
    assert result['undetected'] == 0 and result['ber'] == 0.1


def test_zero_errors_interval_and_missing_denominator():
    result = quality(dict(count=1000, tb_bits=1032), map(complete, range(1000)))
    assert result['bler'] == 0
    assert result['bler_wilson95'] == pytest.approx([0, 0.0038267585])
    result = quality(dict(count=1, tb_bits=1032), [dict(id=0, state='missing')])
    assert result['bler'] == 1 and result['ber'] is None


@pytest.mark.parametrize('rows', [[], [complete(0), complete(0)], [complete(1)],
                                  [complete(False)], [complete(0, -1)], [complete(0, 9)],
                                  [complete(0, 0, 'false')], [dict(id=0, state='exception')],
                                  [dict(id=0, state='missing', error_bits=0)]])
def test_invalid_or_incomplete_trials(rows):
    with pytest.raises(ValueError):
        quality(dict(count=1, tb_bits=8), rows)


def test_tail_drops_extend_window():
    s = 10**9
    plan = dict(count=3, tb_bits=1000, period_ns=s, deadline_ns=s)
    rows = [dict(id=i, state='dropped', end_ns=i*s) for i in range(3)]
    assert delivery(plan, rows)['goodput_bps'] == 0
    rows[0] = dict(complete(0), end_ns=s // 10)
    result = delivery(plan, reversed(rows))
    assert result['goodput_bps'] == 500 and result['miss_rate'] == 2/3
    rows[1]['end_ns'] = 4*s
    assert delivery(plan, rows)['goodput_bps'] == 250


def test_zero_duration_and_empty():
    plan = dict(count=1, tb_bits=1000, period_ns=1, deadline_ns=1)
    result = delivery(plan, [dict(id=0, state='dropped', end_ns=0)])
    assert result['goodput_bps'] is None and result['completed_latency_ns'] is None
    result = delivery(dict(plan, count=0), [])
    assert result['goodput_bps'] is None and result['miss_rate'] is None


def test_deadline_inclusive_correctness_independent_of_lateness():
    plan = dict(count=5, tb_bits=64, period_ns=10, deadline_ns=8)
    rows = [dict(complete(0), end_ns=8), dict(complete(1, 1), end_ns=11),
            dict(complete(2, 0, False), end_ns=22), dict(complete(3), end_ns=39),
            dict(id=4, state='timeout', end_ns=60)]
    result = delivery(plan, rows)
    assert result['on_time_correct_rate'] == 1/5 and result['miss_rate'] == 2/5
    assert result['late'] == result['timeout'] == result['crc_failed'] == 1
    assert result['completed_latency_ns'] == dict(median=5, p95=9, p99=9, maximum=9)
    rows[-1]['end_ns'] = 39
    with pytest.raises(ValueError):
        delivery(plan, rows)


def test_delivery_distinct_percentiles_and_max():
    # N=171 gives 0.95*N=162.45 (ceil=163) and 0.99*N=169.29 (ceil=170),
    # separating nearest-rank ceiling from rounding/floor and from maximum=171.
    completed = 171
    period = 1000
    plan = dict(count=completed + 2, tb_bits=64, period_ns=period, deadline_ns=150)
    rows = [dict(complete(i), end_ns=i * period + (i + 1)) for i in range(completed)]
    rows.append(dict(id=completed, state='dropped', end_ns=completed * period))
    rows.append(dict(id=completed + 1, state='timeout', end_ns=(completed + 1) * period + 500))
    result = delivery(plan, reversed(rows))
    assert result['completed'] == completed
    assert result['dropped'] == 1 and result['timeout'] == 1 and result['late'] == 21
    assert result['on_time_correct'] == 150
    assert result['completed_latency_ns'] == dict(median=86, p95=163, p99=170, maximum=171)


def test_cli(tmp_path, monkeypatch, capsys):
    plan, rows = tmp_path / 'plan.json', tmp_path / 'samples.jsonl'
    plan.write_text(json.dumps(dict(count=2, tb_bits=8)), encoding='utf-8')
    rows.write_text('\n'.join(json.dumps(complete(i, i)) for i in range(2)), encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', ['link_metrics', 'quality', str(plan), str(rows)])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result['bler'] == 0.5 and result['ber'] == 1/16
