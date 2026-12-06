from pathlib import Path

import numpy as np

from badapple_china import matcher
from badapple_china.features import DARK, EDGE, LUMINANCE_HIGH, LUMINANCE_LOW, write_feature_bundle
from badapple_china.matcher import FeatureIndex, TemporalMatcher


def to_view(value: float) -> int:
    return int(round(LUMINANCE_LOW + value * (LUMINANCE_HIGH - LUMINANCE_LOW)))


def split_views(left: float, right: float) -> np.ndarray:
    view = np.empty((16, 16), dtype=np.uint8)
    view[:, :8], view[:, 8:] = to_view(left), to_view(right)
    return view.reshape(256)


def write_index(path: Path, views: np.ndarray, kinds: np.ndarray, augment_d4: bool = True) -> FeatureIndex:
    count = len(views)
    write_feature_bundle(
        path,
        views,
        kinds,
        {
            "tile_ids": np.arange(count),
            "paths": np.asarray([f"{i}.jpg" for i in range(count)]),
            "lons": np.zeros(count),
            "lats": np.zeros(count),
            "provinces": np.asarray(["test"] * count),
            "elevations": np.zeros(count),
            "crops": np.zeros(count, dtype=np.uint8),
            "warmth": np.zeros(count, dtype=np.float32),
        },
        count,
        augment_d4,
    )
    return FeatureIndex(path)


def make_solid_index(path: Path) -> FeatureIndex:
    values = np.linspace(0, 1, 32)
    views = np.repeat([to_view(v) for v in values], 256).reshape(32, 256)
    return write_index(path, views, np.full(32, DARK, dtype=np.uint8))


def test_static_cells_eventually_rotate(tmp_path):
    index = make_solid_index(tmp_path / "features.npz")
    matcher_ = TemporalMatcher(index, solid_top_k=8, max_hold=2, seed=7)
    queries = np.zeros((16, 256), dtype=np.float32)
    history = [matcher_.match(queries, frame).indices.copy() for frame in range(6)]
    assert any(np.any(frame != history[0]) for frame in history[3:])


def test_static_cells_stay_stable_before_max_hold(tmp_path):
    index = make_solid_index(tmp_path / "features.npz")
    matcher_ = TemporalMatcher(index, solid_top_k=8, max_hold=18, seed=7)
    queries = np.zeros((16, 256), dtype=np.float32)
    history = np.stack([matcher_.match(queries, frame).indices for frame in range(12)])
    assert np.mean(history[1:] != history[:-1]) < 0.02


def test_solids_stay_1x_and_edges_expand_d4(tmp_path):
    solids = np.repeat([to_view(0.0), to_view(0.02)], 256).reshape(2, 256)
    edge = split_views(0.0, 1.0)[None]
    views = np.concatenate([solids, edge, edge])
    kinds = np.asarray([DARK, DARK, EDGE, EDGE], dtype=np.uint8)
    index = write_index(tmp_path / "features.npz", views, kinds)
    assert index.solid_count == 2
    assert index.edge_count == 16
    assert index.descriptor_count == 18
    assert np.all(index.transforms[:2] == 0)
    assert np.array_equal(index.transforms[2:10], np.arange(8))
    # A top/bottom query is matched by a rotated variant of the left/right edge tile.
    query = np.zeros((16, 16), dtype=np.float32)
    query[8:, :] = 1.0
    queries = np.repeat(query.reshape(1, 256), 16, axis=0)
    result = TemporalMatcher(index, solid_top_k=2).match(queries, 0)
    assert result.mean_absolute_error < 1e-6
    assert np.all(index.transforms[result.indices] != 0)


def test_edge_cells_pick_exact_best_without_cooldown(tmp_path):
    views = np.stack([split_views(0.0, 1.0)] + [np.full(256, to_view(0.0))] * 3)
    kinds = np.asarray([EDGE, DARK, DARK, DARK], dtype=np.uint8)
    index = write_index(tmp_path / "edge.npz", views, kinds)
    matcher_ = TemporalMatcher(index, solid_top_k=2, edge_top_k=1, cooldown_penalty=10.0, seed=3)
    query = np.zeros((16, 16), dtype=np.float32)
    query[:, 8:] = 1.0
    queries = np.repeat(query.reshape(1, 256), 16, axis=0)
    for frame in range(5):
        result = matcher_.match(queries, frame)
        assert np.all(index.tile_ids[result.indices] == 0)
        assert result.mean_absolute_error < 1e-6


def test_edge_binary_rerank_beats_lower_l2(tmp_path):
    binary_exact = split_views(0.49, 0.51)  # perfect binary match, worse L2
    lower_l2 = split_views(0.0, 1.0).reshape(16, 16).copy()
    lower_l2[0, :8] = to_view(0.6)  # 8 binary mismatches, much lower L2
    views = np.stack([binary_exact, lower_l2.reshape(256)])
    index = write_index(tmp_path / "rerank.npz", views, np.full(2, EDGE, dtype=np.uint8), augment_d4=False)
    query = np.zeros((16, 16), dtype=np.float32)
    query[:, 8:] = 1.0
    queries = np.repeat(query.reshape(1, 256), 16, axis=0)
    candidates = index.search_edge(queries[:1], 32)[1][0]
    l2_order = [int(index.tile_ids[candidate]) for candidate in candidates]
    assert l2_order[0] == 1  # plain L2 would choose the lower-L2 tile
    result = TemporalMatcher(index, edge_candidates=32).match(queries, 0)
    assert np.all(index.tile_ids[result.indices] == 0)


def test_ivf_scalar_quantizer_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(matcher, "IVF_LISTS", 8)
    monkeypatch.setattr(matcher, "IVF_NPROBE", 8)
    monkeypatch.setattr(matcher, "IVF_MIN_DESCRIPTORS", 200)
    rng = np.random.default_rng(1)
    views = rng.integers(35, 196, size=(100, 256), dtype=np.uint8)
    index = write_index(tmp_path / "ivf.npz", views, np.full(100, EDGE, dtype=np.uint8))
    assert type(index.edge_index).__name__ == "IndexIVFScalarQuantizer"
    assert index.edge_count == 800
    query = ((views[17].astype(np.float32) - LUMINANCE_LOW) / (LUMINANCE_HIGH - LUMINANCE_LOW))[None]
    _, ids = index.search_edge(query, 32)
    assert any(int(index.tile_ids[i]) == 17 for i in ids[0])


def test_faiss_solid_search_returns_nearest(tmp_path):
    index = make_solid_index(tmp_path / "features.npz")
    distances, indices = index.search_solid(np.full((1, 256), 0.51, dtype=np.float32), 3)
    assert distances.shape == indices.shape == (1, 3)
    assert int(indices[0, 0]) in {15, 16}
