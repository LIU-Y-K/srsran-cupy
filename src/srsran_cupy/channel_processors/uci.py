"""PUSCH UCI 资源分配与双后端解复用，沿用 srsRAN release_24_10 的流程。

信号数组使用 common.backend 选定的后端；Python 列表只记录资源分配。
迁移自 channel_processors_交付/full51/rf51/uci.py，AGPL-3.0-or-later。
"""

from __future__ import annotations

import math
from array import array
from functools import lru_cache
from threading import local
from ..common.backend import xp as cp, GPU, to_host
from ._ul_uci_short import decode_blocks

_Q = {'QPSK': 2, '16QAM': 4, '64QAM': 6, '256QAM': 8}
_Z = sorted(z for g in ((2,4,8,16,32,64,128,256), (3,6,12,24,48,96,192,384),
                       (5,10,20,40,80,160,320), (7,14,28,56,112,224),
                       (9,18,36,72,144,288), (11,22,44,88,176,352),
                       (13,26,52,104,208), (15,30,60,120,240)) for z in g)


def allocation(cfg):
    """在主机端计算调度元数据和 RE 索引，不读写信号数组。"""
    q = _Q[cfg['modulation']]
    layers = int(cfg['nof_layers'])
    group = q * layers
    a, c1, c2 = (int(cfg[k]) for k in ('uci_harq_bits','uci_csi1_bits','uci_csi2_bits'))
    if any(x < 0 or x > 11 for x in (a,c1,c2)):
        raise NotImplementedError('this UCI implementation supports short blocks of 0..11 bits')
    rb, start, ns = (int(cfg[k]) for k in ('rb_count','start_symbol','nof_symbols'))
    dmrs = set(cfg['dmrs_symbols'])
    first_dmrs = min(dmrs)
    l1 = next(s for s in range(first_dmrs,start+ns) if s not in dmrs)
    eligible = (ns-len(dmrs))*rb*12
    eligible_l0 = sum(rb*12 for s in range(first_dmrs,start+ns) if s not in dmrs)
    total = rb*(ns*12-len(dmrs)*int(cfg['cdm_groups_without_data'])*(6 if cfg['dmrs_type']==1 else 4))
    alpha = float(cfg['alpha'])
    tbs = int(cfg['tbs_bits'])
    rate = float(cfg['target_code_rate']) / 1024
    sum_k = 0
    if tbs:
        # 与 get_sch_segmentation_info 一致，用 TBS 和归一化后的码率 R 选择基图。
        bg = 2 if tbs <= 292 or (tbs <= 3824 and rate <= .67) or rate <= .25 else 1
        b = tbs + (16 if tbs <= 3824 else 24)
        kcb = 8448 if bg == 1 else 3840
        ncb = 1 if b <= kcb else math.ceil(b/(kcb-24))
        bp = b+(24*ncb if ncb>1 else 0)
        kb = 22 if bg==1 else (10 if b>640 else 9 if b>560 else 8 if b>192 else 6)
        z = next(z for z in _Z if ncb*kb*z >= bp)
        sum_k = ncb*(22 if bg==1 else 10)*z
    def required(n,beta):
        crc = 0 if n<=11 else 6 if n<=19 else 11
        return math.ceil((n+crc)*float(beta)*eligible/sum_k) if tbs else math.ceil((n+crc)*float(beta)/(rate*q))
    def ack(n):
        return min(required(n,cfg['beta_harq']),math.ceil(alpha*eligible_l0)) if n else 0
    na = ack(a)
    nr = ack(2) if a<=2 else 0
    ack_c1 = nr if a<=2 else na
    if c1:
        n1 = min(required(c1,cfg['beta_csi1']),math.ceil(alpha*eligible)-ack_c1) if tbs else (eligible-ack_c1 if not c2 else min(required(c1,cfg['beta_csi1']),eligible-ack_c1))
    else:
        n1 = 0
    ack_c2 = 0 if a<=2 else na
    n2 = (min(required(c2,cfg['beta_csi2']), math.ceil(alpha*eligible)-ack_c2-n1) if tbs else eligible-ack_c2-n1) if c2 else 0
    targets = [nr,na,n1,n2]
    counts = [0,0,0,0]
    indices = {'harq': [], 'csi1': [], 'csi2': [], 'ulsch': [], 'puncture': [], 'reserved': []}
    symbol_counts = []
    offset = 0
    csi2_start = None
    def select(pool, remaining):
        n = min(len(pool), remaining)
        if not n:
            return []
        d = max(1,len(pool)//n)
        return pool[::d][:n]
    for s in range(start,start+ns):
        m = rb*(12-int(cfg['cdm_groups_without_data'])*(6 if cfg['dmrs_type']==1 else 4)) if s in dmrs else rb*12
        data = list(range(m))
        uci = data.copy() if s not in dmrs else []
        reserved = select(uci,targets[0]-counts[0]) if s>=l1 else []
        counts[0] += len(reserved)
        ha = select(uci,targets[1]-counts[1]) if s>=l1 and a>2 else []
        if ha:
            hs = set(ha)
            data = [i for i in data if i not in hs]
            uci = [i for i in uci if i not in hs]
            counts[1] += len(ha)
        rs = set(reserved)
        cs1 = select([i for i in uci if i not in rs], targets[2]-counts[2])
        if cs1:
            cs = set(cs1)
            data = [i for i in data if i not in cs]
            uci = [i for i in uci if i not in cs]
            counts[2] += len(cs1)
        # 上游在 CSI1 完成回调所在的同一 OFDM 符号中启用 CSI2；
        # 更早的符号已经送入 SCH 译码器，不再重新分配。
        cs2 = []
        if c2 and c1 and counts[2] == targets[2]:
            cs2 = select(uci,targets[3]-counts[3])
            if cs2:
                if csi2_start is None: csi2_start = s
                cs = set(cs2)
                data = [i for i in data if i not in cs]
                counts[3] += len(cs2)
        if a<=2:
            ha = select(reserved,targets[1]-counts[1])
            counts[1] += len(ha)
            indices['puncture'].extend(offset+i for i in ha)
        for name, values in (('reserved',reserved),('harq',ha),('csi1',cs1),('csi2',cs2),('ulsch',data)):
            indices[name].extend(offset+i for i in values)
        symbol_counts.append({'symbol':s,'input_re':m,'harq_re':len(ha),'csi1_re':len(cs1),'csi2_re':len(cs2),'ulsch_re':len(data)})
        offset += m
    if counts != targets:
        raise ValueError(f'UCI allocation incomplete: allocated={counts}, required={targets}')
    sch_re = total-(na if a>2 else 0)-n1-n2 if tbs else 0
    if tbs and len(indices['ulsch']) != sch_re:
        raise ValueError('UL-SCH allocation length mismatch')
    meta = {'Qm':q,'nof_layers':layers,'bits_per_re':group,'input_bits':offset*group,
            'ulsch_bits':sch_re*group,'harq_encoded_bits':na*group,
            'harq_reserved_bits':nr*group,'csi1_encoded_bits':n1*group,
            'csi2_encoded_bits':n2*group,'payload_bits':{'harq':a,'csi1':c1,'csi2':c2},
            'sum_cb_bits':sum_k,'csi2_start_symbol':csi2_start,'symbols':symbol_counts}
    return indices,meta


_FIELDS = ('modulation','nof_layers','uci_harq_bits','uci_csi1_bits','uci_csi2_bits',
           'rb_count','start_symbol','nof_symbols','cdm_groups_without_data','dmrs_type',
           'alpha','tbs_bits','target_code_rate','beta_harq','beta_csi1','beta_csi2')


@lru_cache(maxsize=32, typed=True)
def _schedule(symbols, *values):
    """只缓存主机端资源调度，不缓存 GPU 对象、载荷或接收状态。"""
    cfg = dict(zip(_FIELDS, values))
    cfg['dmrs_symbols'] = symbols
    indices, meta = allocation(cfg)
    packed = array('i')
    offsets = {}
    for name, positions in indices.items():
        start = len(packed)
        packed.extend(positions)
        offsets[name] = slice(start, len(packed))
    if packed.itemsize != 4:
        raise RuntimeError("Expected 32-bit resource indices")
    # 保留完整审计坐标。只有覆盖全部输入且顺序不变时才可省去 gather。
    sch = indices['ulsch']
    identity = (not indices['puncture'] and len(sch) * meta['bits_per_re'] == meta['input_bits']
                and all(pos == i for i, pos in enumerate(sch)))
    return packed.tobytes(), offsets, meta, identity


_last_indices = local()


def _index_copy(buf):
    """只保留本线程最近一组固定索引。阶段数组可写，不能暴露模板。"""
    if not GPU:
        return cp.frombuffer(buf, dtype=cp.int32)
    stream = cp.cuda.get_current_stream()
    entry = getattr(_last_indices, 'entry', None)
    # _schedule 返回不可变 bytes。命中同一对象便无需再比较整段坐标。
    if (entry is None or entry[0] is not stream or entry[1] is not buf
            or entry[2].device.id != cp.cuda.Device().id):
        entry = (stream, buf, cp.frombuffer(buf, dtype=cp.int32))
        _last_indices.entry = entry
    return entry[2].copy()


if GPU:
    # 索引按 RE 排列，特殊位置按每个 Qm 比特组重新计数。直接取原码字的 Gold，
    # 不需要先复制两份紧凑的 LLR 和 Gold 再逐列改符号。
    _gather_short = cp.ElementwiseKernel(
        'raw int8 llr, raw uint8 gold, raw int32 re, int32 width, int32 q, int32 bits',
        'int8 out', '''
        const int col = i % q;
        const int pos = re[i / width] * width + i % width;
        int flip = 0;
        if (col == 1 && bits == 1) flip = gold[pos-1] ^ gold[pos];
        if (col >= 2) flip = gold[pos];
        out = llr[pos] * (1 - 2 * flip);
        ''', 'group9_gather_short_uci')


def _placeholder(x, gold, bits, q):
    """按 1/2 bit UCI 的重复位和占位位规则，修正已解扰的 LLR。"""
    if bits not in (1,2) or x.size==0: return x
    out = x.copy().reshape(-1,q)
    g = gold.reshape(-1,q)
    if bits==1:
        out[:,1] *= (1-2*(g[:,0]^g[:,1]).astype(cp.int8))
    if q>2:
        out[:,2:] *= (1-2*g[:,2:].astype(cp.int8))
    return out.ravel()


def demux_decode(llr, gold, cfg):
    """返回 (ULSCH LLR, HARQ, CSI1, CSI2, 后端阶段数组, JSON 诊断信息)。"""
    for name,x,dtype in (('llr',llr,cp.int8),('gold',gold,cp.uint8)):
        if not isinstance(x,cp.ndarray) or x.dtype!=dtype or x.ndim!=1 or not x.flags.c_contiguous:
            raise TypeError(f'{name} must be a one-dimensional contiguous {dtype} on the selected backend array')
    if gold.size != llr.size: raise ValueError('gold and llr lengths differ')
    buf, offsets, template, identity = _schedule(tuple(cfg['dmrs_symbols']), *(cfg.get(k) for k in _FIELDS))
    # 复制可变诊断字段，避免并发调用共享同一调度缓存时相互覆盖。
    meta = {**template, 'payload_bits': template['payload_bits'].copy(),
            'symbols': [s.copy() for s in template['symbols']]}
    if llr.size != meta['input_bits']:
        raise ValueError(f"LLR length {llr.size} != allocation {meta['input_bits']}")
    group,q = meta['bits_per_re'],meta['Qm']
    packed = _index_copy(buf)
    gpu_idx = {k:packed[sl] for k,sl in offsets.items()}
    rows,gr = llr.reshape(-1,group),gold.reshape(-1,group)
    stages = {k+'_re':v for k,v in gpu_idx.items()}
    punctured = rows
    if gpu_idx['puncture'].size:
        punctured = rows.copy()
        punctured[gpu_idx['puncture']] = 0
    statuses = {}
    outputs = []
    names = ('harq', 'csi1', 'csi2')
    blocks = []
    for name in names:
        n = meta['payload_bits'][name]
        # HARQ-ACK 从打孔前的数据提取，后续 UCI 使用已擦除这些位置的数据。
        source = rows if name=='harq' else punctured
        idx = gpu_idx[name]
        if GPU and n in (1, 2):
            data = _gather_short(source, gold, idx, group, q, n, size=idx.size * group)
        else:
            data = source[idx].ravel() if n else cp.empty(0, dtype=cp.int8)
            if n in (1, 2):
                data = _placeholder(data,gr[idx].ravel(),n,q)
        stages[name+'_llr'] = cp.ascontiguousarray(data)
        if n:
            blocks.append((data, n))

    # 只对有载荷的字段译码，按原顺序取回结果。多块共用一次主机同步。
    decoded = iter(decode_blocks(blocks, q))
    for name in names:
        if meta['payload_bits'][name]:
            bits, valid, metric = next(decoded)
            statuses[name] = 'valid' if valid else 'invalid'
            meta[name+'_metric'] = metric
        else:
            bits = cp.empty(0,dtype=cp.uint8)
            statuses[name] = 'unknown'
        outputs.append(cp.ascontiguousarray(bits))
    if not cfg['tbs_bits']:
        ulsch = cp.empty(0, dtype=cp.int8)
    elif identity:
        ulsch = llr.copy()
    else:
        ulsch = cp.ascontiguousarray(punctured[gpu_idx['ulsch']].ravel())
    stages['ulsch_llr'] = ulsch
    meta['status'] = statuses
    meta['device'] = int(llr.device.id) if GPU else None
    meta['backend'] = 'cupy-cuda' if GPU else 'numpy-cpu'
    return ulsch,*outputs,stages,meta
