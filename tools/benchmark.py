"""Synchronized latency measurements and test-only CuPy pool tracking."""
import hashlib
import statistics
from contextlib import contextmanager
from time import perf_counter


@contextmanager
def pool_peak(xp, result):
    if xp.__name__ == "numpy":
        result["pool_peak_bytes"] = None
        yield
        return

    class Peak(xp.cuda.MemoryHook):
        name = "IntegrationPeak"
        current = peak = xp.get_default_memory_pool().used_bytes()

        def malloc_postprocess(self, **info):
            if info["mem_ptr"]:
                self.current += info["mem_size"]
                self.peak = max(self.peak, self.current)

        def free_postprocess(self, **info):
            self.current -= info["mem_size"]

    tracker = Peak()
    with tracker:
        try:
            yield
        finally:
            result["pool_peak_bytes"] = tracker.peak


def synchronized(xp):
    if xp.__name__ == "cupy":
        xp.cuda.get_current_stream().synchronize()


def input_digest(xp, data):
    """Keep the single-array digest compatible with the native fixture protocol."""
    def host(item):
        return xp.asnumpy(item) if xp.__name__ == "cupy" else item

    if not isinstance(data, tuple):
        primary = host(data)
        return primary, hashlib.sha256(primary.tobytes()).hexdigest()

    if not data:
        raise ValueError("Missing benchmark inputs")
    digest = hashlib.sha256()
    for index, item in enumerate(data):
        array = host(item)
        if index == 0:
            primary = array
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return primary, digest.hexdigest()


def measure(xp, args, workloads, fixtures=None):
    import numpy as np
    timings = []
    for case, parameters, operations in workloads:
        for name, operation in operations.items():
            data, call, *checks = operation
            host, digest = input_digest(xp, data)
            if fixtures is not None:
                if isinstance(data, tuple):
                    raise ValueError("C++ fixtures require one input")
                # Stage the exact input and an untimed reference. The C++ process
                # validates its output against this reference before timing.
                reference = call()
                if isinstance(reference, tuple):
                    reference = reference[0]
                if not isinstance(reference, xp.ndarray):
                    raise RuntimeError(f"Unexpected reference backend for {name}")
                ref = xp.asnumpy(reference) if xp.__name__ == "cupy" else reference
                stem = fixtures / str(len(timings))
                host.tofile(stem.with_suffix(".bin"))
                np.save(stem.with_suffix(".npy"), ref, allow_pickle=False)
                del reference, ref
            for _ in range(args.warmup):
                call()
            synchronized(xp)
            samples = []
            for _ in range(args.repeats):
                synchronized(xp)
                start = perf_counter()
                output = call()
                synchronized(xp)
                samples.append((perf_counter() - start) * 1000)
                arrays = output if isinstance(output, tuple) else (output,)
                if not isinstance(arrays[0], xp.ndarray):
                    raise RuntimeError(f"Unexpected output backend for {name}")
                for check in checks:
                    check(output)
                del arrays, output
            median = statistics.median(samples)
            print(f"{case} {name} median={median:.4f} ms")
            timings.append(dict(case=case, parameters=parameters, operation=name, ms=median,
                                input_sha256=digest, shape=list(host.shape),
                                dtype=str(host.dtype), samples_ms=samples))
    return timings
