"""普通 CP、连续 PRB、type 1 DMRS 的单时隙资源规划。"""

from dataclasses import dataclass
from threading import local

from ..common.backend import GPU, xp


if GPU:
    # 一个时隙最多 14 个符号，每个编号占 4 位，两个列表都能分别放进 uint64。
    # 直接传标量参数，不为短符号列表分配和上传临时设备数组。
    _coordinates = xp.RawKernel(r'''
    extern "C" __global__ void coordinates(
        unsigned long long rows, unsigned long long pilots, int k0, int width,
        int data_size, int pilot_size, int layers, int* dl, int* dk, int* pl, int* pk)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < data_size) {
            dl[i] = (rows >> (4 * (i / width))) & 15;
            dk[i] = k0 + i % width;
        }
        if (i < pilot_size) {
            int per_symbol = width / 2;
            pl[i] = (pilots >> (4 * (i / per_symbol))) & 15;
            int k = k0 + 2 * (i % per_symbol);
            for (int p = 0; p < layers; ++p)
                pk[p * pilot_size + i] = k + p / 2;
        }
    }
    ''', 'coordinates')


def _contiguous_plan(rows, symbols, k0, width, layers, qm):
    def pack(indices):
        return xp.uint64(sum(s << (4 * i) for i, s in enumerate(indices)))

    n, m = len(rows) * width, len(symbols) * (width // 2)
    dl = xp.empty(n, xp.int32)
    dk = xp.empty(n, xp.int32)
    pl = xp.empty(m, xp.int32)
    pk = xp.empty((layers, m), xp.int32)
    _coordinates(((max(n, m) + 127) // 128,), (128,),
                 (pack(rows), pack(symbols), xp.int32(k0), xp.int32(width),
                  xp.int32(n), xp.int32(m), xp.int32(layers), dl, dk, pl, pk))
    return ResourcePlan(dl, dk, pl, pk, n * layers * qm)


@dataclass(frozen=True)
class ResourcePlan:
    data_l: xp.ndarray
    data_k: xp.ndarray
    dmrs_l: xp.ndarray
    dmrs_k: xp.ndarray
    total_bits: int


_irregular = local()


def _copy_plan(plan):
    # 返回值可写，内部模板不能随调用方对阶段数组的修改而变化。
    return ResourcePlan(plan.data_l.copy(), plan.data_k.copy(), plan.dmrs_l.copy(),
                        plan.dmrs_k.copy(), plan.total_bits)


def _integer(value, lo, hi, field):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError("invalid " + field)
    return value


def plan_resources(cfg):
    """按符号、子载波顺序返回数据坐标，导频坐标按端口分行。

    上行支持单层或双层 QPSK，导频坐标按发送端口计。单层 total_bits 包含 UCI。
    """
    dl = cfg["direction"] == "pdsch"
    if not dl and cfg["direction"] != "pusch":
        raise ValueError("expected pdsch or pusch")
    if cfg["cp"] != "normal" or cfg["dmrs_type"] != 1:
        raise NotImplementedError("normal CP and type 1 DMRS required")
    qm = {"QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8}.get(cfg["modulation"])
    if qm is None:
        raise ValueError("invalid modulation")
    layers = _integer(cfg["nof_layers"], 1, 4 if dl else 2, "nof_layers")
    if not dl and layers == 2 and (qm != 2 or cfg.get("rx_ports") not in ([0, 1], (0, 1))
                                    or cfg["cdm_groups_without_data"] != 2):
        raise ValueError("two-layer PUSCH requires QPSK, CDM2 and receive ports 0/1")
    cdm = _integer(cfg["cdm_groups_without_data"], (layers + 1) // 2, 2, "CDM groups")
    width = _integer(cfg["grid_n_rb"], 1, 275, "grid_n_rb")
    bwp = _integer(cfg["bwp_start_rb"], 0, width - 1, "bwp_start_rb")
    size = _integer(cfg["bwp_size_rb"], 1, width - bwp, "bwp_size_rb")
    rb = _integer(cfg["rb_start"], 0, size - 1, "rb_start")
    count = _integer(cfg["rb_count"], 1, size - rb, "rb_count")
    start = _integer(cfg["start_symbol"], 0, 13, "start_symbol")
    end = start + _integer(cfg["nof_symbols"], 1, 14 - start, "nof_symbols")
    symbols = [_integer(s, start, end - 1, "DMRS symbol") for s in cfg["dmrs_symbols"]]
    if not symbols or symbols != sorted(set(symbols)):
        raise ValueError("expected distinct DMRS symbols in increasing order")

    # rb_start 相对 BWP，预留 RE 的 RB 编号和输出的子载波坐标都从 Point A 算起。
    k0 = 12 * (bwp + rb)
    k1 = k0 + 12 * count
    reserved = cfg.get("reserved", ())
    # DC 对应的软信息由接收前端擦除，规划时始终保留其位置。
    if cdm == 2 and type(reserved) in (list, tuple) and not reserved:
        # 整个导频符号都不承载数据，直接展开笛卡尔积，避免 nonzero 同步设备。
        rows = [s for s in range(start, end) if s not in symbols]
        if not rows:
            raise ValueError("empty data allocation")
        if GPU:
            return _contiguous_plan(rows, symbols, k0, k1 - k0, layers, qm)
        data_l = xp.repeat(xp.asarray(rows, dtype=xp.int32), k1 - k0)
        data_k = xp.tile(xp.arange(k0, k1, dtype=xp.int32), len(rows))
    else:
        exclusions = []
        for pattern in reserved:
            begin = _integer(pattern["rb_begin"], 0, width - 1, "rb_begin")
            stop = _integer(pattern["rb_end"], begin + 1, width, "rb_end")
            step = _integer(pattern["rb_stride"], 1, 275, "rb_stride")
            for s in pattern["symbols"]:
                _integer(s, 0, 13, "reserved symbol")
                for offset in pattern["re_offsets"]:
                    _integer(offset, 0, 11, "RE offset")
                    exclusions.append((s, 12 * begin + offset, 12 * stop, 12 * step))
        # 先校验并展开可变配置，再按实际坐标匹配。仅缓存最近一次不规则分配，
        # 避免重复 nonzero 引起的主机同步。连续路径仍直接发射一个核。
        if GPU:
            stream = xp.cuda.get_current_stream()
            key = (xp.cuda.Device().id, width, start, end, k0, k1, cdm, tuple(symbols),
                   layers, qm, tuple(exclusions))
            if getattr(_irregular, 'stream', None) is stream and _irregular.key == key:
                return _copy_plan(_irregular.plan)
        mask = xp.zeros((14, 12 * width), dtype=xp.bool_)
        mask[start:end, k0:k1] = True
        for s in symbols:
            mask[s, k0:k1:(1 if cdm == 2 else 2)] = False
        for s, begin, stop, step in exclusions:
            mask[s, begin:stop:step] = False
        data_l, data_k = (a.astype(xp.int32) for a in xp.nonzero(mask))
        if not data_l.size:
            raise ValueError("empty data allocation")
    pilot_l = xp.repeat(xp.asarray(symbols, dtype=xp.int32), 6 * count)
    even = xp.tile(xp.arange(k0, k1, 2, dtype=xp.int32), len(symbols))
    pilot_k = xp.stack([even + port // 2 for port in range(layers)])
    plan = ResourcePlan(data_l, data_k, pilot_l, pilot_k, int(data_l.size) * layers * qm)
    if GPU:  # GPU 连续分配已在上方直接返回。
        _irregular.plan = plan
        _irregular.key = key
        _irregular.stream = stream
        return _copy_plan(plan)
    return plan
