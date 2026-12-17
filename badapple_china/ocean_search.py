"""Exact (non-approximate) flat descriptor search for the Ocean renderer."""

import ctypes
from functools import lru_cache
import operator
import platform
import sys

import numpy as np


_VECTOR_BATCH = 32_768
_QUERY_BATCH = 64
_MISSING_DISTANCE = np.finfo(np.float32).max


def _has_metal_device():
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        device = metal.MTLCreateSystemDefaultDevice
        device.argtypes = []
        device.restype = ctypes.c_void_p
        release = ctypes.CDLL("/usr/lib/libobjc.A.dylib").objc_release
        release.argtypes = [ctypes.c_void_p]
        release.restype = None
        handle = device()
        if not handle:
            return False
        release(handle)  # MTLCreateSystemDefaultDevice returns a retained object.
        return True
    except (OSError, AttributeError):
        return False


@lru_cache(maxsize=1)
def _metal_module():
    # Do not even import MLX when a sandbox or the platform denies Metal.
    if not _has_metal_device():
        return None
    try:
        import mlx.core as mx

        if mx.metal.is_available():
            return mx
    except (ImportError, OSError, RuntimeError):
        pass
    return None


def metal_available():
    """Return whether this process can see a Metal device and load MLX."""
    return _metal_module() is not None


def _matrix(value, name):
    value = np.asarray(value)
    if value.ndim != 2 or value.dtype != np.float32:
        raise ValueError(f"{name} must be a 2D float32 array")
    return np.ascontiguousarray(value)


class _CPUIndex:
    backend = "cpu"

    def __init__(self, vectors):
        import faiss

        self._index = faiss.IndexFlatL2(vectors.shape[1])
        self._index.add(vectors)

    def search(self, queries, k):
        return self._index.search(queries, k)


class _MetalIndex:
    backend = "metal"

    def __init__(self, vectors, mx):
        self._mx = mx
        self._size = len(vectors)
        self._tiles = []
        with mx.stream(mx.gpu):
            for start in range(0, len(vectors), _VECTOR_BATCH):
                tile = mx.array(vectors[start:start + _VECTOR_BATCH])
                norms = mx.sum(mx.square(tile), axis=1)
                mx.eval(tile, norms)
                self._tiles.append((start, tile.T, norms))

    def _search_batch(self, queries, k):
        mx = self._mx
        q = mx.array(queries)
        q_norms = mx.sum(mx.square(q), axis=1, keepdims=True)
        best_d = best_i = None
        for start, tile, norms in self._tiles:
            # Float32 norm/dot-product L2, as in FAISS's batched path.
            d = mx.maximum(q_norms + norms - 2 * (q @ tile), 0)
            n = tile.shape[1]
            if k < n:
                i = mx.argpartition(d, k - 1, axis=1)[:, :k]
                d = mx.take_along_axis(d, i, axis=1)
            else:
                i = mx.broadcast_to(mx.arange(n, dtype=mx.uint32), d.shape)
            i = i + start
            if best_d is not None:
                d = mx.concatenate((best_d, d), axis=1)
                i = mx.concatenate((best_i, i), axis=1)
                if d.shape[1] > k:
                    keep = mx.argpartition(d, k - 1, axis=1)[:, :k]
                    d = mx.take_along_axis(d, keep, axis=1)
                    i = mx.take_along_axis(i, keep, axis=1)
            best_d, best_i = d, i
            # MLX is lazy; finish each tile so the graph and live scores do
            # not grow with the table. Nothing is read back here.
            mx.eval(best_d, best_i)
        order = mx.argsort(best_d, axis=1)
        d = mx.take_along_axis(best_d, order, axis=1)
        i = mx.take_along_axis(best_i, order, axis=1)
        mx.eval(d, i)
        return np.asarray(d), np.asarray(i)

    def search(self, queries, k):
        distances = np.full((len(queries), k), _MISSING_DISTANCE, np.float32)
        indices = np.full((len(queries), k), -1, np.int64)
        keep = min(k, self._size)
        if keep:
            with self._mx.stream(self._mx.gpu):
                for start in range(0, len(queries), _QUERY_BATCH):
                    rows = slice(start, start + _QUERY_BATCH)
                    d, i = self._search_batch(queries[rows], keep)
                    distances[rows, :keep] = d
                    indices[rows, :keep] = i
        return distances, indices


class _SearchIndex:
    def __init__(self, index, dimension, fallback_vectors=None):
        self._index = index
        self._dimension = dimension
        self._fallback_vectors = fallback_vectors

    @property
    def backend(self):
        return self._index.backend

    def search(self, queries, k):
        queries = _matrix(queries, "queries")
        if queries.shape[1] != self._dimension:
            raise ValueError("queries must have the same descriptor width as vectors")
        k = operator.index(k)
        if k <= 0:
            raise ValueError("k must be positive")
        try:
            return self._index.search(queries, k)
        except (RuntimeError, OSError, MemoryError) as exc:
            if self._fallback_vectors is None:
                if self.backend == "metal":
                    raise RuntimeError(f"MLX Metal search failed: {exc}") from exc
                raise
        # Leave the exception handler before allocating the FAISS table.
        self._index = _CPUIndex(self._fallback_vectors)
        self._fallback_vectors = None
        return self._index.search(queries, k)


def make_index(vectors, backend="auto"):
    """Build an index returning sorted float32 L2² and int64 row IDs.

    ``auto`` tries Metal and switches to FAISS if initialization or a search
    fails. When using Metal it keeps a host copy for that fallback. ``metal``
    requires usable MLX Metal; ``cpu`` never probes or imports MLX.

    As with FAISS, order among equal scores is unspecified. Float32 rounding
    can differ between backends, especially for nearly identical descriptors.
    """
    if backend not in ("auto", "metal", "cpu"):
        raise ValueError("backend must be 'auto', 'metal', or 'cpu'")
    vectors = _matrix(vectors, "vectors")
    dimension = vectors.shape[1]
    if not dimension:
        raise ValueError("vectors must have a positive descriptor width")
    if backend != "cpu":
        mx = _metal_module()
        if mx is not None:
            try:
                fallback = vectors.copy() if backend == "auto" else None
                return _SearchIndex(_MetalIndex(vectors, mx), dimension, fallback)
            except (RuntimeError, OSError, MemoryError) as exc:
                if backend == "metal":
                    raise RuntimeError(f"MLX Metal initialization failed: {exc}") from exc
                fallback = None
        elif backend == "metal":
            raise RuntimeError(
                "MLX Metal is unavailable: requires a visible Metal device on "
                "Apple Silicon and the ocean-metal optional dependency"
            )
    return _SearchIndex(_CPUIndex(vectors), dimension)
