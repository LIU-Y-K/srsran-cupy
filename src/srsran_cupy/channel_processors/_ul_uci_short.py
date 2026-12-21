"""双后端 NR 短块 ML 译码器，基于 srsRAN release_24_10（AGPL-3.0+）。

静态基序列来自 TS 38.212 table 5.3.3.3-1，取自随附的
short_block_encoder_impl.cpp。运行时不读取上游源码或参考数据。
GPU 以一个线程束处理一个短块，CPU 按相同顺序逐周期累加。
"""

from functools import lru_cache
from ..common.backend import xp as cp, GPU, to_host

_BASIS = [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0], [0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0], [0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0], [0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0], [0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0], [0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0], [0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0]]

if GPU:
    # 每列对应一个编码位。候选消息与列掩码按位与，再取奇偶即为该位。
    _MASKS = [sum(row[j] << k for k, row in enumerate(_BASIS)) for j in range(32)]
    _SHORT = cp.RawKernel(r'''
    __constant__ unsigned masks[32] = {MASKS};
    extern "C" __global__ void short_uci(const signed char* llr, int size,
            int n, int q, unsigned char* bits, float* metric) {
        const int lane = threadIdx.x;
        const int period = n == 1 ? q : n == 2 ? 3*q : 32;
        __shared__ int value[32];
        int v = 0, seen = 0;
        if (lane < period) {
            // 同一位置按接收顺序逐次饱和，不能先求和再裁剪。
            for (int i = lane; i < size; i += period) {
                seen |= llr[i] != 0;
                v = max(-120, min(120, v + llr[i]));
            }
        }
        value[lane] = v;
        const unsigned all = 0xffffffffu;
        const int active = __any_sync(all, seen);
        if (!active || n == 1) {
            if (lane < n) bits[lane] = !active || v <= 0;
            if (!lane) *metric = active ? 1.f : -1.f;
            return;
        }
        __syncwarp();
        const int width = n == 2 ? 3 : 32;
        if (n == 2) {
            // 先在寄存器中完成三组配对，再覆盖共享数组。
            int pair = lane == 0 ? value[0] + value[q+1] :
                       lane == 1 ? value[1] + value[2*q] : value[q] + value[2*q+1];
            __syncwarp();
            if (lane < 3) value[lane] = pair;
            __syncwarp();
        }
        // 11 比特至多 2048 个候选。低 11 位反序存编号，同分取最小编号。
        int best = -2147483647;
        for (int word = lane; word < (1 << n); word += 32) {
            int score = 0;
            for (int j = 0; j < width; ++j) {
                unsigned mask = n == 2 ? j+1 : masks[j];
                score += (__popc(mask & word) & 1) ? -value[j] : value[j];
            }
            best = max(best, score * 2048 + 2047 - word);
        }
        for (int step = 16; step; step >>= 1)
            best = max(best, __shfl_xor_sync(all, best, step));
        if (lane < n) bits[lane] = ((2047 - (best & 2047)) >> lane) & 1;
        if (!lane) {
            int energy = 0;
            for (int j = 0; j < width; ++j) energy += value[j] * value[j];
            const int peak = (best >> 11) * (best >> 11);
            const int den = width * energy - peak;
            *metric = den ? __fdiv_rn(float((width-1)*peak), float(den)) : __int_as_float(0x7f800000);
        }
    }
    '''.replace('MASKS', ','.join(map(str, _MASKS))), 'short_uci')


def decode_blocks(blocks, q):
    """同一时隙的短块共用一次度量回读，输出比特仍各自独立。"""
    if not GPU or len(blocks) < 2:
        return [decode_short(x, n, q) for x, n in blocks]
    metrics = cp.empty(len(blocks), cp.float32)
    outputs = []
    for i, (x, n) in enumerate(blocks):
        _validate(x, n, q)
        outputs.append(_launch(x, int(n), int(q), metrics[i:i+1]))
    values = to_host(metrics).tolist()
    return [_finish(bits, bits.size, value) for bits, value in zip(outputs, values)]


def _launch(llr, n, q, metric):
    bits = cp.empty(n, cp.uint8)
    _SHORT((1,), (32,), (cp.ascontiguousarray(llr), int(llr.size), n, q, bits, metric))
    return bits


def _finish(bits, n, value):
    # -1 只标识原始 LLR 全零，非零输入相互抵消仍按原判据处理。
    if value < 0:
        return bits, False, 0.0
    return _decision(bits, n, value)


@lru_cache(maxsize=9)
def _table(n):
    # 沿用上游的 bit reverse 顺序，消息第 0 位对应最低有效位。
    bits=((cp.arange(1<<n,dtype=cp.int32)[:,None] >> cp.arange(n,dtype=cp.int32))&1).astype(cp.float32)
    basis=cp.asarray(_BASIS[:n],dtype=cp.float32)
    # 只有 NumPy 参考路径展开完整码表。
    products = bits @ basis
    return bits.astype(cp.uint8), (1-2*(products.astype(cp.int32)&1)).astype(cp.float32)


def _scores(table, values):
    # 至多 32 项，码字为 ±1，饱和后的整数 LLR 可用 float32 精确求和。
    return table @ values


def _validate(llr, n, q):
    if not 1<=n<=11: raise ValueError('short-block length must be 1..11')
    if llr.size < q or (n>2 and llr.size<=n):
        raise ValueError('insufficient encoded short-block bits')
    if llr.dtype != cp.int8 or llr.ndim != 1 or q not in (2, 4, 6, 8):
        raise ValueError('expected int8 vector and Qm in 2, 4, 6, 8')


def decode_short(llr,n,q):
    """对 1..11 bit UCI 撤销速率匹配并译码，返回后端比特数组、有效标志和检测度量。"""
    _validate(llr, n, q)
    if GPU:
        metric = cp.empty((), cp.float32)
        bits = _launch(llr, int(n), int(q), metric)
        return _finish(bits, int(n), float(metric.item()))
    period=q if n==1 else 3*q if n==2 else 32
    acc = cp.zeros(period, dtype=cp.int32)
    for offset in range(0, int(llr.size), period):
        part = llr[offset:offset + period]
        acc[:part.size] = cp.clip(acc[:part.size] + part.astype(cp.int32), -120, 120)
    tmp = acc.astype(cp.float32)
    nonzero=bool(cp.any(llr).item())
    if not nonzero:
        return cp.ones(n,dtype=cp.uint8),False,0.0
    if n==1:
        # 解复用器已修正 y 占位位；沿用上游检测方式，
        # 只用每个 Qm 宽速率匹配周期的首位作单比特判决。
        return (tmp[:1]<=0).astype(cp.uint8),True,1.0
    if n==2:
        sums=cp.stack((tmp[0]+tmp[q+1],tmp[1]+tmp[2*q],tmp[q]+tmp[2*q+1]))
        table=cp.asarray([[1,1,1],[-1,1,-1],[1,-1,-1],[-1,-1,1]],dtype=cp.float32)
        scores=_scores(table, sums)
        best=cp.argmax(scores)
        bits=((best>>cp.arange(2,dtype=cp.int32))&1).astype(cp.uint8)
        peak=cp.max(scores)**2
        den=3*cp.sum(sums*sums)-peak
        metric=float(cp.where(den==0,cp.inf,2*peak/cp.where(den==0,1,den)).item())
    else:
        bits_table,table=_table(n)
        scores=_scores(table, tmp)
        best=cp.argmax(scores)
        bits=bits_table[best].copy()
        peak=cp.max(scores)**2
        den=32*cp.sum(tmp*tmp)-peak
        metric=float(cp.where(den==0,cp.inf,31*peak/cp.where(den==0,1,den)).item())
    return _decision(bits, n, metric)


def _decision(bits, n, metric):
    threshold=(0,0,12,14,16,18,20,22,24,26,29)[n-1]
    # 完全匹配时度量可能为无穷；导出为有限值，以便写入合法 JSON。
    finite_metric=metric if metric!=float('inf') else 1.0e30
    return cp.ascontiguousarray(bits),bool(metric>threshold),finite_metric
