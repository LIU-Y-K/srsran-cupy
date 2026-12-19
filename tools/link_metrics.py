"""Recompute RFC 0007 counters for one fixed, independently planned trial set."""
import argparse
import json
import math
import statistics
from pathlib import Path


def _integer(name, value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def _ratio(count, total):
    return count / total if total else None


def _wilson95(failures, total):
    if not total:
        return None
    z = 1.959963984540054
    p = failures / total
    center = failures + z*z / 2
    radius = z * math.sqrt(failures * (1-p) + z*z / 4)
    return [max(0.0, (center-radius) / (total+z*z)), min(1.0, (center+radius) / (total+z*z))]


def _checked(plan, rows, *, load):
    """Match each result to a planned ID. Missing output must be explicit."""
    count = _integer('count', plan['count'])
    bits = _integer('tb_bits', plan['tb_bits'], 1)
    seen = set()
    for row in rows:
        trial = _integer('id', row['id'])
        if trial >= count or trial in seen:
            raise ValueError(f'unplanned or duplicate trial {trial}')
        seen.add(trial)
        state = row['state']
        if state == 'complete':
            if type(row['crc_ok']) is not bool or _integer('error_bits', row['error_bits']) > bits:
                raise ValueError(f'invalid TB outcome for trial {trial}')
        else:
            allowed = ('dropped', 'timeout') if load else ('missing',)
            if state not in allowed or row.get('crc_ok') is not None or row.get('error_bits') is not None:
                raise ValueError(f'invalid {state!r} outcome for trial {trial}')
        yield row
    if len(seen) != count:
        raise ValueError(f'expected {count} trials, got {len(seen)}')


def quality(plan, rows):
    """Independent TBs at a single SNR; exclude missing bits from BER only."""
    missing = failures = crc_failed = undetected = errors = 0
    for row in _checked(plan, rows, load=False):
        if row['state'] == 'missing':
            missing += 1
            failures += 1
            continue
        wrong = row['error_bits'] != 0
        errors += row['error_bits']
        crc_failed += not row['crc_ok']
        undetected += wrong and row['crc_ok']
        failures += wrong or not row['crc_ok']
    total, bits = plan['count'], plan['tb_bits']
    compared = (total - missing) * bits
    return dict(sent=total, failed=failures, crc_failed=crc_failed, undetected=undetected,
                missing=missing, missing_bits=missing * bits, error_bits=errors,
                compared_bits=compared, ber=_ratio(errors, compared), bler=_ratio(failures, total),
                bler_wilson95=_wilson95(failures, total))


def delivery(plan, rows):
    """One slot per task. Times in ns relative to the first planned arrival."""
    period = _integer('period_ns', plan['period_ns'], 1)
    deadline = _integer('deadline_ns', plan['deadline_ns'], 1)
    dropped = timeout = late = good = window = crc_failed = 0
    response = []
    for row in _checked(plan, rows, load=True):
        arrival = row['id'] * period
        end = _integer('end_ns', row['end_ns'], arrival)
        window = max(window, end)
        if row['state'] == 'dropped':
            dropped += 1
        elif row['state'] == 'timeout':
            timeout += 1
        else:
            elapsed = end - arrival
            response.append(elapsed)
            late += elapsed > deadline
            crc_failed += not row['crc_ok']
            good += elapsed <= deadline and row['crc_ok'] and row['error_bits'] == 0
    response.sort()
    total = plan['count']
    missed = late + dropped + timeout
    latency = None
    if response:
        latency = dict(median=statistics.median(response), maximum=response[-1],
                       p95=response[math.ceil(0.95 * len(response))-1],
                       p99=response[math.ceil(0.99 * len(response))-1])
    return dict(arrivals=total, completed=len(response), dropped=dropped, timeout=timeout,
                late=late, missed=missed, miss_rate=_ratio(missed, total), crc_failed=crc_failed,
                on_time_correct=good, on_time_correct_rate=_ratio(good, total),
                window_ns=window, completed_latency_ns=latency,
                goodput_bps=_ratio(good * plan['tb_bits'] * 10**9, window))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('quality', 'delivery'))
    parser.add_argument('plan', type=Path, help='fixed JSON plan')
    parser.add_argument('samples', type=Path, help='one JSON result per line')
    args = parser.parse_args()
    summarize = quality if args.mode == 'quality' else delivery
    try:
        plan = json.loads(args.plan.read_text(encoding='utf-8'))
        with args.samples.open(encoding='utf-8') as source:
            result = summarize(plan, (json.loads(line) for line in source))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == '__main__':
    main()
