"""9 号固定几何的单流审计加速。只在显式作用域内持有一张图。"""

from contextlib import contextmanager
import gc
from threading import local, RLock
from types import SimpleNamespace

from ..common.backend import GPU, xp

_state = local()
_capture_lock = RLock()


@contextmanager
def _capture_workspace(allocator):
    # 循环回收可能在捕获期间触发旧显存的 cudaFree，使整张图失效。
    # GC 开关是进程级的，串行化本模块的短捕获区，预热和重放不持锁。
    with _capture_lock, xp.cuda.using_allocator(allocator):
        enabled = gc.isenabled()
        try:
            if enabled:
                gc.disable()
            yield
        finally:
            if enabled:
                gc.enable()


def _geometry(cfg):
    return (tuple(cfg.rx_ports), tuple(cfg.dmrs_symbols), cfg.numerology, cfg.rb_count)


class _Replay:
    def __init__(self, cfg):
        from cupy.cuda import cufft
        from . import _ul_front_fast as front

        if cufft.get_current_plan() is not None:
            raise RuntimeError('cannot prepare audit inside an active FFT plan')
        self.device = xp.cuda.Device().id
        self.stream = xp.cuda.get_current_stream()
        self.key = _geometry(cfg)
        ports, symbols, _, rb = self.key
        width = 6 * rb
        size = len(symbols) * width
        # 私有池只用于预热和建图。图执行期间禁止向池申请内存，避免覆盖中间地址。
        self.pool = xp.cuda.MemoryPool()
        capture = xp.cuda.Stream(non_blocking=True)
        with capture, xp.cuda.using_allocator(self.pool.malloc):
            self.rx = xp.ones((len(ports), size), xp.complex64)
            self.pilots = xp.ones(size, xp.complex64)
            self.constants = front._audit_constants(cfg)
            _, half, coefs = self.constants
            n = 6 if rb == 1 else min(12, half)
            probe = xp.empty(width + 2 * n, xp.complex64)
            if (front._choose_conv_method is None or
                    front._choose_conv_method(probe, coefs, 'same') != 'fft'):
                raise NotImplementedError('audit graph requires the FFT convolution path')
            fft_size = front.next_fast_len(probe.size + coefs.size - 1)
            # 不借用 CuPy 的 FFT 缓存。即使缓存逐出，图使用的工作区仍由本实例持有。
            self.plan = cufft.Plan1d(fft_size, cufft.CUFFT_C2C, len(ports))
            # 固定几何的拟合参数、滤波器频谱只算一次。图只记录地址，
            # 因此这些数组必须由会话持有，不能依赖普通路径的线程缓存。
            self.edges = front._edge_constants(n)
            with cufft.Plan1d(fft_size, cufft.CUFFT_C2C, 1):
                self.filters = {fft_size: xp.fft.fft(coefs, fft_size)}
            args = self.rx, cfg, self.pilots, self.constants, self.plan
            options = dict(geometry=self.edges, spectra=self.filters)
            # 预热后按申请顺序保留每块内存。只预热内存池仍可能因碎片在捕获中触发 cudaMalloc。
            sample = front._audit_arrays(*args, **options)
            # 一次重放的所有审计结果共用一块连续存储，按 complex64 对齐。
            self.layout = []
            offset = 0
            for a in sample:
                self.layout.append((slice(offset, offset + a.nbytes), a.dtype, a.shape))
                offset += (a.nbytes + 7) // 8 * 8
            self.packed = xp.zeros(offset, xp.uint8)
            targets = self._views(self.packed)
            for target, a in zip(targets, sample):
                xp.copyto(target, a)
            self.workspace = []

            def reserve(size):
                ptr = self.pool.malloc(size)
                self.workspace.append((size, ptr))
                return ptr

            with xp.cuda.using_allocator(reserve):
                front._audit_arrays(*args, **options)
            blocks = iter(self.workspace)

            def reuse(size):
                block = next(blocks, None)
                if block is None or size != block[0]:
                    raise RuntimeError('audit allocation order changed during capture')
                return block[1]

            capture.synchronize()
            with _capture_workspace(reuse):
                capture.begin_capture(mode=xp.cuda.runtime.streamCaptureModeThreadLocal)
                try:
                    for target, a in zip(targets, front._audit_arrays(*args, **options)):
                        xp.copyto(target, a)
                finally:
                    self.graph = capture.end_capture()

    def _views(self, storage):
        return tuple(storage[sl].view(dtype).reshape(shape)
                     for sl, dtype, shape in self.layout)

    def run(self, received, pilots):
        xp.copyto(self.rx, received)
        xp.copyto(self.pilots, pilots)
        self.graph.launch(self.stream)
        # 保证下一次重放不会改写调用方持有的历史阶段。
        return self._views(self.packed.copy())


def replay_if_active(received, cfg, pilots):
    session = getattr(_state, 'session', None)
    if (session is None or session.device != xp.cuda.Device().id or
            session.stream != xp.cuda.get_current_stream() or session.key != _geometry(cfg)):
        return None
    return session.run(received, pilots)


@contextmanager
def audit_replay(cfg):
    """在当前线程、设备和流上复用固定几何。其他配置与 NumPy 仍逐次计算。"""
    from .ul import validate
    validate(cfg)
    if not GPU:
        yield
        return
    if getattr(_state, 'session', None) is not None:
        raise RuntimeError('nested audit replay is not supported')
    session = _Replay(SimpleNamespace(**cfg))
    _state.session = session
    try:
        yield
    finally:
        del _state.session
        # 即使调用者抛出异常，也要等最后一次输出复制完成再释放图和计划。
        with xp.cuda.Device(session.device):
            session.stream.synchronize()
