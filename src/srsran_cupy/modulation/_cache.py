from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock, get_ident
from typing import Callable, TypeVar

from srsran_cupy.common import backend
from srsran_cupy.common.backend import xp

value_type = TypeVar("value_type")


@dataclass(frozen=True)
class CacheSpec:
    max_entries: int = 16


class BoundedReadOnlyCache:
    def __init__(self, spec: CacheSpec = CacheSpec()) -> None:
        if spec.max_entries < 1:
            raise ValueError(f"max_entries must be positive, got {spec.max_entries}")
        self._spec = spec
        self._entries: OrderedDict[tuple, object] = OrderedDict()
        self._lock = RLock()

    @property
    def max_entries(self) -> int:
        return self._spec.max_entries

    def get_or_create(self, key: tuple, factory: Callable[[], value_type]) -> value_type:
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                return cached
        created = factory()
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                return cached
            self._entries[key] = created
            while len(self._entries) > self._spec.max_entries:
                self._entries.popitem(last=False)
            return created

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


class ModulationCacheRegistry:
    def __init__(self, spec: CacheSpec = CacheSpec()) -> None:
        self.host_tables = BoundedReadOnlyCache(spec)
        self.device_tables = BoundedReadOnlyCache(spec)
        self.kernels = BoundedReadOnlyCache(spec)
        self.instances = BoundedReadOnlyCache(spec)

    def clear(self) -> None:
        self.host_tables.clear()
        self.device_tables.clear()
        self.kernels.clear()
        self.instances.clear()


def execution_context_key() -> tuple:
    if not backend.GPU:
        return ("cpu", 0, 0)
    device_id = int(xp.cuda.runtime.getDevice())
    stream = xp.cuda.get_current_stream()
    thread_id = get_ident() if stream == xp.cuda.Stream.ptds else 0
    return (device_id, stream, thread_id)


def device_key() -> tuple:
    if not backend.GPU:
        return ("cpu",)
    return (int(xp.cuda.runtime.getDevice()),)


cache_registry = ModulationCacheRegistry()
