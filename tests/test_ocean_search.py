"""Run with pytest -q tests/test_ocean_search.py (Metal parity skips without Metal)."""

from contextlib import nullcontext
import builtins

import numpy as np
import pytest

from badapple_china import ocean_search as search


@pytest.fixture
def descriptors():
    rng = np.random.default_rng(118)
    return rng.random((61, 384), dtype=np.float32), rng.random((17, 384), dtype=np.float32)


def test_null_native_device_does_not_import_mlx(monkeypatch):
    class Metal:
        MTLCreateSystemDefaultDevice = staticmethod(lambda: None)
        objc_release = staticmethod(lambda handle: pytest.fail("released a null device"))

    import_module = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert not name.startswith("mlx")
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(search.sys, "platform", "darwin")
    monkeypatch.setattr(search.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(search.ctypes, "CDLL", lambda path: Metal())
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    # Exercise a fresh probe without touching the real hardware probe cache.
    monkeypatch.setattr(search, "_metal_module", search._metal_module.__wrapped__)
    assert not search.metal_available()


def test_auto_falls_back_without_metal(monkeypatch, descriptors):
    monkeypatch.setattr(search, "_metal_module", lambda: None)
    vectors, queries = descriptors
    auto = search.make_index(vectors, "auto")
    assert auto.backend == "cpu"
    expected = search.make_index(vectors, "cpu").search(queries, 5)
    for actual, reference in zip(auto.search(queries, 5), expected):
        np.testing.assert_array_equal(actual, reference)
    with pytest.raises(RuntimeError, match="Metal is unavailable"):
        search.make_index(vectors, "metal")


def test_cpu_never_probes_metal(monkeypatch, descriptors):
    monkeypatch.setattr(search, "_metal_module", lambda: pytest.fail("probed Metal"))
    vectors, queries = descriptors
    index = search.make_index(vectors, "cpu")
    assert index.backend == "cpu"
    assert index.search(queries, 1)[1].shape == (len(queries), 1)


def test_metal_initialization_failure(monkeypatch, descriptors):
    def broken(*args):
        raise RuntimeError("device setup failed")

    monkeypatch.setattr(search, "_metal_module", object)
    monkeypatch.setattr(search, "_MetalIndex", broken)
    vectors, _ = descriptors
    assert search.make_index(vectors, "auto").backend == "cpu"
    with pytest.raises(RuntimeError, match="initialization failed: device setup failed"):
        search.make_index(vectors, "metal")


def test_metal_search_failure_switches_auto_to_cpu(monkeypatch, descriptors):
    class BrokenMetal:
        backend = "metal"

        def __init__(self, *args):
            pass

        def search(self, queries, k):
            raise RuntimeError("GPU execution failed")

    monkeypatch.setattr(search, "_metal_module", object)
    monkeypatch.setattr(search, "_MetalIndex", BrokenMetal)
    vectors, queries = descriptors
    expected = search.make_index(vectors, "cpu").search(queries, 7)
    auto = search.make_index(vectors, "auto")
    explicit = search.make_index(vectors, "metal")
    assert auto.backend == "metal"
    vectors[:] = 0  # Fallback must index the original descriptors.
    for _ in range(2):
        for actual, reference in zip(auto.search(queries, 7), expected):
            np.testing.assert_array_equal(actual, reference)
        assert auto.backend == "cpu"
    with pytest.raises(RuntimeError, match="Metal search failed: GPU execution failed"):
        explicit.search(queries, 7)


class _NumpyMLX:
    """Exercise tiled search and merge on any host, without importing MLX."""

    gpu = object()

    def __getattr__(self, name):
        return getattr(np, name)

    def stream(self, device):
        assert device is self.gpu
        return nullcontext()

    def eval(self, *arrays):
        pass


@pytest.fixture(params=["numpy", "metal"])
def metal_index(request, monkeypatch):
    if request.param == "metal":
        if not search.metal_available():
            pytest.skip("MLX Metal is not available in this process")
    else:
        monkeypatch.setattr(search, "_metal_module", _NumpyMLX)
    return lambda vectors: search.make_index(vectors, "metal")


@pytest.fixture
def tiled_index(metal_index, monkeypatch):
    monkeypatch.setattr(search, "_QUERY_BATCH", 4)
    monkeypatch.setattr(search, "_VECTOR_BATCH", 13)
    return metal_index


@pytest.mark.parametrize("k", [1, 13, 27, 68])
def test_tiled_topk_matches_faiss(tiled_index, descriptors, k):
    vectors, queries = descriptors
    # Uneven tiles/batches, strided input, and k both below and above tile size.
    vectors = vectors[:, ::-1]
    queries = queries[:, ::-1]
    index = tiled_index(vectors)
    assert index.backend == "metal"
    actual_d, actual_i = index.search(queries, k)
    expected_d, expected_i = search.make_index(vectors, "cpu").search(queries, k)
    assert actual_d.dtype == np.float32
    assert actual_i.dtype == np.int64
    np.testing.assert_array_equal(actual_i, expected_i)
    np.testing.assert_allclose(actual_d, expected_d, rtol=2e-5, atol=1e-4)
    assert np.all(actual_d[:, :-1] <= actual_d[:, 1:])
    assert np.all(actual_d[:, len(vectors):] == np.finfo(np.float32).max)


def test_empty_index_and_queries(tiled_index, descriptors):
    vectors, queries = descriptors
    index = tiled_index(vectors[:0])
    distances, indices = index.search(queries, 3)
    assert distances.shape == indices.shape == (len(queries), 3)
    assert np.all(distances == np.finfo(np.float32).max)
    assert np.all(indices == -1)
    for result in tiled_index(vectors).search(queries[:0], 3):
        assert result.shape == (0, 3)


def test_production_tile_boundaries(metal_index):
    rng = np.random.default_rng(269)
    vectors = rng.random((32_769, 537), dtype=np.float32)
    queries = rng.random((65, 537), dtype=np.float32)
    actual_d, actual_i = metal_index(vectors).search(queries, 16)
    expected_d, expected_i = search.make_index(vectors, "cpu").search(queries, 16)
    # Near-ties may cross at the cutoff or change order across float32 kernels.
    np.testing.assert_allclose(actual_d, expected_d, rtol=2e-5, atol=1e-4)
    direct_d = np.square(queries[:, None] - vectors[actual_i]).sum(axis=2)
    np.testing.assert_allclose(direct_d, expected_d, rtol=2e-5, atol=1e-4)
    assert np.all(np.diff(np.sort(actual_i, axis=1), axis=1) > 0)
    assert np.all(actual_i >= 0)
