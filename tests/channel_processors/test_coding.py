"""编码适配的定向回归；也可直接以 python -I -B 运行，不依赖 pytest。"""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from srsran_cupy.common.backend import GPU, xp, to_host
from srsran_cupy.channel_processors import _coding as coding


def cfg(a=336, bg=2, rv=0, modulation='QPSK', layers=1, lbrm=0):
    return SimpleNamespace(tbs_bits=a, base_graph=bg, rv=rv, modulation=modulation,
                           nof_layers=layers, tbs_lbrm_bytes=lbrm, new_data=True)


def equal(actual, expected):
    actual = to_host(actual)
    expected = to_host(expected) if isinstance(expected, xp.ndarray) else expected
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    np.testing.assert_array_equal(actual, expected)


def rejects(error, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except error:
        return
    raise AssertionError('expected ' + error.__name__)


def test_crc_and_pack_order():
    bits = xp.unpackbits(xp.asarray(np.frombuffer(b'123456789', np.uint8)), bitorder='big')
    equal(xp.packbits(coding.crc_bits(bits, '16')), np.array([0x31, 0xC3], np.uint8))
    for kind in ('16', '24A', '24B'):
        data = coding.append_crc(bits, kind)
        assert coding.check_crc(data, kind)
        data[2] ^= 1
        assert not coding.check_crc(data, kind)


def test_public_crc_mapping_and_errors():
    original = coding._public_crc_bits
    calls = []
    def public(bits, kind, *, xp):
        calls.append((kind, xp))
        return xp.zeros(16 if kind == 'CRC16' else 24, dtype=xp.uint8)
    try:
        coding._public_crc_bits = public
        for kind in ('16', '24A', '24B'):
            coding.crc_bits(xp.zeros(8, xp.uint8), kind)
        assert calls == [('CRC16', xp), ('CRC24A', xp), ('CRC24B', xp)]
        def broken(*args, **kwargs):
            raise RuntimeError('公共 CRC 执行失败')
        coding._public_crc_bits = broken
        rejects(RuntimeError, coding.crc_bits, xp.zeros(8, xp.uint8))
    finally:
        coding._public_crc_bits = original


def test_boundaries_rv_modulations_and_multicb():
    cases = [(8, 2), (176, 2), (184, 2), (552, 2), (560, 2), (624, 2),
             (632, 2), (3824, 2), (3832, 2), (8008, 2), (8424, 1), (8432, 1),
             (17000, 1)]
    for i, (a, bg) in enumerate(cases):
        c = cfg(a, bg, i % 4, ('QPSK', '16QAM', '64QAM', '256QAM')[i % 4])
        group = coding._qm(c.modulation)
        m = coding.transport_metadata(c, group*100)
        g = ((m['N']*m['C']+group-1)//group)*group
        payload = xp.asarray((np.arange(a//8)*37+19).astype(np.uint8))
        encoded, stages, d = coding.encode_transport_block(payload, c, g)
        assert encoded.dtype == xp.uint8 and encoded.size == g
        equal(stages['tb_bits'], xp.unpackbits(payload, bitorder='big'))
        decoded, ok, st, diag = coding.decode_transport_block(
            xp.where(encoded, xp.int8(-90), xp.int8(90)), c, g)
        assert ok, (a, bg, diag)
        equal(decoded, payload)
        assert diag['codeblocks'][0]['parity_ok']
        assert st['cb_0_recovered_llr'].dtype == xp.float32
    c = cfg(40000, 2, modulation='64QAM', layers=3)
    m = coding.transport_metadata(c, 18000)
    es = [b['E'] for b in m['codeblocks']]
    assert es == sorted(es) and sum(es) == 18000 and max(es)-min(es) == 18


def test_ordered_saturation_fixed_cancellation_and_batch():
    c = cfg()
    meta = coding.transport_metadata(c, 510)
    cb = meta['codeblocks'][0]
    cycle = coding._selection_cycle(cb)
    n = cycle.size
    x = xp.concatenate((xp.full(n, 100, xp.int8), xp.full(n, 100, xp.int8),
                        xp.full(n, -100, xp.int8)))
    x[0], x[n], x[2*n] = 127, -127, 100
    x[1], x[n+1], x[2*n+1] = -127, 80, 100
    llr = x.reshape(2, -1).T.ravel()
    g = int(llr.size)
    meta = coding.transport_metadata(c, g)
    recovered = coding.rate_recover(llr, meta['codeblocks'][0], 2)
    equal(coding._recover_batch(llr, meta)[0], recovered)
    assert float(recovered[int(cycle[0])+2*cb['Zc']]) == 100
    assert float(recovered[int(cycle[1])+2*cb['Zc']]) == -127
    assert bool(xp.all(recovered[cycle[2:]+2*cb['Zc']] == 20))
    assert bool(xp.all(recovered[:2*cb['Zc']] == 0))
    assert bool(xp.all(recovered[cb['Kprime']:cb['K']] == 127))
    # 多 CB 的 E 不等长时，批量恢复仍必须与单 CB 完全一致。
    m = coding.transport_metadata(cfg(8008, 2, rv=3, modulation='64QAM', layers=3, lbrm=800), 18018)
    data = xp.asarray(np.random.default_rng(9).choice(
        np.array([-127, -120, -73, 0, 42, 120, 127], np.int8), m['G']))
    batch = coding._recover_batch(data, m)
    for cb in m['codeblocks']:
        off = cb['cw_offset']
        equal(batch[cb['index']], coding.rate_recover(data[off:off+cb['E']], cb, m['Qm']))


def test_zero_llr_and_options():
    c = cfg(1032)
    _, ok, _, d = coding.decode_transport_block(xp.zeros(3744, xp.int8), c, 3744)
    assert not ok and not d['llr_has_information']
    data = xp.zeros(129, xp.uint8)
    b, _, _ = coding.encode_transport_block(data, c, 3744)
    out, ok, _, d = coding.decode_transport_block(xp.where(b, xp.int8(-80), xp.int8(80)),
        c, 3744, options=SimpleNamespace(max_iterations=3, early_stop=False))
    assert ok and d['codeblocks'][0]['iterations'] == 3
    equal(out, data)


def test_fixed_observations_rechecked_before_success():
    c = cfg()
    m = coding.transport_metadata(c, 510)
    n = int(coding._selection_cycle(m['codeblocks'][0]).size)
    g = n*4
    payload = xp.asarray(np.arange(42, dtype=np.uint8))
    b, _, _ = coding.encode_transport_block(payload, c, g)
    llr = xp.where(b, xp.int8(-127), xp.int8(127))
    out, ok, _, d = coding.decode_transport_block(llr, c, g)
    assert ok and d['fixed_constraint_violations'] == 0
    equal(out, payload)
    # 相反的重复固定约束会在恢复阶段抵消，但原始观测的矛盾必须使结果失败。
    llr[0] *= -1
    _, ok, _, d = coding.decode_transport_block(llr, c, g)
    assert not ok and d['fixed_constraint_violations'] > 0


def test_recovered_int8_goes_directly_to_decoder():
    from unittest.mock import patch

    ldpc = coding._public_ldpc.ldpc
    recover, decode = ldpc.rate_dematch, ldpc.decode
    inputs = []

    def record(*args, **kwargs):
        result = recover(*args, **kwargs)
        inputs.append(result.llrs)
        return result

    def check_input(row, *args, **kwargs):
        assert row is inputs[-1] and row.dtype == xp.int8
        return decode(row, *args, **kwargs)

    with patch.object(ldpc, 'rate_dematch', record), patch.object(ldpc, 'decode', check_input):
        _, _, stages, diag = coding.decode_transport_block(xp.full(510, 90, xp.int8), cfg(), 510)
    assert len(inputs) == 1
    trace = stages['cb_0_recovered_llr']
    assert trace.dtype == xp.float32
    pad = 2 * diag['Zc']
    equal(trace[:pad], xp.zeros(pad, xp.float32))
    equal(trace[pad:], inputs[0].astype(xp.float32))


def test_input_validation():
    c = cfg()
    for bad in (-128, -126, -121, 121, 126):
        rejects(ValueError, coding.decode_transport_block, xp.full(510, bad, xp.int8), c, 510)
    rejects(ValueError, coding.encode_transport_block, xp.zeros(42, xp.int8), c, 510)
    rejects(ValueError, coding.encode_transport_block, xp.zeros(84, xp.uint8)[::2], c, 510)
    rejects(TypeError, coding.encode_transport_block, [0]*42, c, 510)
    rejects(ValueError, coding.encode_transport_block, xp.zeros(41, xp.uint8), c, 510)
    rejects(ValueError, coding.encode_transport_block, xp.zeros(42, xp.uint8), c, 511)
    for key, value in (('rv', 4), ('base_graph', 3), ('tbs_bits', 9), ('nof_layers', 0)):
        bad = cfg()
        setattr(bad, key, value)
        rejects(ValueError, coding.transport_metadata, bad, 510)
    c.new_data = False
    rejects(NotImplementedError, coding.transport_metadata, c, 510)
    for options in (SimpleNamespace(max_iterations=0, early_stop=True),
                    SimpleNamespace(max_iterations=1, early_stop=1)):
        rejects(ValueError, coding.decode_transport_block, xp.zeros(510, xp.int8), cfg(), 510,
                options=options)


if __name__ == '__main__':
    import time
    tests = [value for name, value in list(globals().items()) if name.startswith('test_')]
    started = time.perf_counter()
    for test in tests:
        test()
        print(test.__name__ + ' OK', flush=True)
    if not GPU:
        assert 'cupy' not in sys.modules, '强制 NumPy 不应导入 CuPy'
    print(json.dumps(dict(backend='cupy' if GPU else 'numpy', tests=len(tests),
                          seconds=time.perf_counter()-started, passed=True)), flush=True)
