"""Reference signal grid operations, independent of DMRS sequence generation."""

from dataclasses import replace

import numpy as np
import pytest

from srsran_cupy.sequences.grid import (
    ReferenceSignals,
    extract_reference_cpu,
    extract_reference_gpu,
    map_reference_cpu,
    map_reference_gpu,
)


@pytest.fixture(params=[pytest.param("cpu", marks=pytest.mark.cpu), pytest.param("gpu", marks=pytest.mark.gpu)])
def backend(request):
    if request.param == "cpu":
        return np, map_reference_cpu, extract_reference_cpu
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA unavailable: {exc}")
    return cp, map_reference_gpu, extract_reference_gpu


def _signals(xp):
    # Deliberately out of order, sharing (symbol, subcarrier) on two ports.
    return ReferenceSignals(
        xp.asarray([1, 0, 0, 1], dtype=xp.int32),
        xp.asarray([2, 0, 2, 1], dtype=xp.int32),
        xp.asarray([11, 0, 11, 3], dtype=xp.int32),
        xp.asarray([2j, 1, -3 + 5j, -1j], dtype=xp.complex64),
    )


def test_grid_write_and_read_in_order(backend):
    xp, scatter, gather = backend
    refs = _signals(xp)
    # Exercise a non-contiguous view and check its complete backing grid.
    backing = xp.zeros((2, 3, 24), dtype=xp.complex64)
    backing[0, 1, 0] = 9 + 1j
    grid = backing[:, :, ::2]
    expected = backing.copy()
    expected[1, 2, 22], expected[0, 0, 0] = 2j, 1
    expected[0, 2, 22], expected[1, 1, 6] = -3 + 5j, -1j
    assert scatter(refs, grid) is grid
    xp.testing.assert_array_equal(backing, expected)
    received = gather(refs, grid * xp.complex64(0.5j))
    assert isinstance(received, xp.ndarray) and received.dtype == xp.complex64
    xp.testing.assert_array_equal(received, refs.value * xp.complex64(0.5j))


def test_grid_collision_and_explicit_replacement(backend):
    xp, scatter, gather = backend
    refs = _signals(xp)
    grid = xp.zeros((2, 3, 12), dtype=xp.complex64)
    grid[1, 1, 3] = 2j
    before = grid.copy()
    with pytest.raises(ValueError, match="nonzero"):
        scatter(refs, grid)
    with pytest.raises(TypeError, match="overwrite"):
        scatter(refs, grid, overwrite="false")
    xp.testing.assert_array_equal(grid, before)
    scatter(refs, grid, overwrite=True)
    xp.testing.assert_array_equal(gather(refs, grid), refs.value)


@pytest.mark.parametrize("field,bad", [
    ("port", -1), ("port", 2), ("symbol", -1), ("symbol", 3),
    ("subcarrier", -1), ("subcarrier", 12), ("port", 0),  # duplicate at (0, 2, 11)
])
def test_invalid_coordinates_are_rejected_before_access(backend, field, bad):
    xp, scatter, gather = backend
    refs = _signals(xp)
    getattr(refs, field)[0] = bad
    grid = xp.ones((2, 3, 12), dtype=xp.complex64)
    before = grid.copy()
    error = "duplicate" if bad == 0 else "bounds"
    with pytest.raises(ValueError, match=error):
        scatter(refs, grid, overwrite=True)
    with pytest.raises(ValueError, match=error):
        gather(refs, grid)
    xp.testing.assert_array_equal(grid, before)


def test_grid_arrays_and_backend_validation(backend):
    xp, scatter, gather = backend
    refs = _signals(xp)
    grid = xp.zeros((2, 3, 12), dtype=xp.complex64)
    for bad in (
        replace(refs, port=refs.port.astype(xp.int64)),
        replace(refs, symbol=refs.symbol.astype(xp.float32)),
        replace(refs, value=refs.value.astype(xp.complex128)),
        replace(refs, value=[0j] * 4),
    ):
        with pytest.raises(TypeError):
            scatter(bad, grid)
    with pytest.raises(ValueError, match="length"):
        gather(replace(refs, symbol=refs.symbol[:-1]), grid)
    with pytest.raises(ValueError, match="dimensional"):
        scatter(replace(refs, value=refs.value[:, None]), grid)
    with pytest.raises(TypeError, match="complex64"):
        scatter(refs, grid.astype(xp.complex128))
    with pytest.raises(ValueError, match="shape"):
        gather(refs, grid[0])
    if xp is not np:
        with pytest.raises(TypeError):
            scatter(_signals(np), grid)
        with pytest.raises(TypeError):
            map_reference_cpu(refs, np.zeros(grid.shape, dtype=np.complex64))
        with pytest.raises(TypeError):
            gather(refs, np.zeros(grid.shape, dtype=np.complex64))
    xp.testing.assert_array_equal(grid, xp.zeros_like(grid))


def test_empty_reference_set(backend):
    xp, scatter, gather = backend
    empty = xp.empty(0, dtype=xp.int32)
    refs = ReferenceSignals(empty, empty, empty, xp.empty(0, dtype=xp.complex64))
    grid = xp.ones((2, 3, 12), dtype=xp.complex64)
    assert scatter(refs, grid) is grid
    xp.testing.assert_array_equal(gather(refs, grid), refs.value)
    xp.testing.assert_array_equal(grid, xp.ones_like(grid))


def test_grid_alias_and_broadcast(backend):
    xp, scatter, _ = backend
    grid = xp.asarray(np.arange(1024), dtype=xp.complex64).reshape(1, 1, -1)
    zeros = xp.zeros(1024, dtype=xp.int32)
    reverse = xp.asarray(np.arange(1024)[::-1], dtype=xp.int32)
    refs = ReferenceSignals(zeros, zeros, reverse, grid[0, 0])
    expected = grid[:, :, ::-1].copy()
    scatter(refs, grid, overwrite=True)
    xp.testing.assert_array_equal(grid, expected)
    with pytest.raises(ValueError, match="broadcast"):
        scatter(refs, xp.broadcast_to(grid, (2, 1, 1024)), overwrite=True)
    xp.testing.assert_array_equal(grid, expected)


@pytest.mark.parametrize("count", [1, 12, 72, 256, 257, 1024, 1025])
def test_map_snapshots_aliased_values_across_warps(backend, count):
    xp, scatter, _ = backend
    grid = xp.arange(count, dtype=xp.float32).astype(xp.complex64).reshape(1, 1, count)
    zeros = xp.zeros(count, dtype=xp.int32)
    reverse = xp.arange(count - 1, -1, -1, dtype=xp.int32)
    refs = ReferenceSignals(zeros, zeros, reverse, grid[0, 0])
    expected = grid[:, :, ::-1].copy()
    assert scatter(refs, grid, overwrite=True) is grid
    xp.testing.assert_array_equal(grid, expected)


@pytest.mark.parametrize("count", [72, 1024, 1025])
def test_map_rechecks_coordinates_and_rejects_entire_write(backend, count):
    xp, scatter, _ = backend
    grid = xp.zeros((1, 1, count), dtype=xp.complex64)
    zeros = xp.zeros(count, dtype=xp.int32)
    k = xp.arange(count, dtype=xp.int32)
    refs = ReferenceSignals(zeros, zeros, k, xp.ones(count, dtype=xp.complex64))
    scatter(refs, grid)
    grid[:, :, 1:] = 0
    before = grid.copy()
    # Overlap at index 0, duplicate across warps, then out of bounds.
    k[-1] = 1
    k[-2] = count
    with pytest.raises(ValueError, match="bounds"):
        scatter(refs, grid)
    xp.testing.assert_array_equal(grid, before)
    k[-2] = count - 2
    with pytest.raises(ValueError, match="duplicate"):
        scatter(refs, grid)
    xp.testing.assert_array_equal(grid, before)
    k[-1] = count - 1
    with pytest.raises(ValueError, match="nonzero"):
        scatter(refs, grid)
    xp.testing.assert_array_equal(grid, before)
