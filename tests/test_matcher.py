from pathlib import Path

import numpy as np

from badapple_china.features import LUMINANCE_HIGH, LUMINANCE_LOW, write_feature_bundle
from badapple_china.matcher import FeatureIndex, TemporalMatcher


def to_view(value: float) -> int:
    return int(round(LUMINANCE_LOW + value * (LUMINANCE_HIGH - LUMINANCE_LOW)))


def write_index(path: Path, views: np.ndarray, augment_d4: bool = False) -> FeatureIndex:
    count = len(views)
    write_feature_bundle(
        path,
        views,
        {
            "tile_ids": np.arange(count),
            "paths": np.asarray([f"{i}.jpg" for i in range(count)]),
            "lons": np.zeros(count),
            "lats": np.zeros(count),
            "provinces": np.asarray(["test"] * count),
            "elevations": np.zeros(count),
            "crops": np.zeros(count, dtype=np.uint8),
            "tile_classes": np.asarray(["edge"] * count),
        },
        augment_d4,
        count,
    )
    return FeatureIndex(path)


def make_index(path: Path) -> FeatureIndex:
    values = np.linspace(0, 1, 32)
    views = np.repeat([to_view(v) for v in values], 256).reshape(32, 256)
    return write_index(path, views)


def test_static_cells_eventually_rotate(tmp_path):
    index = make_index(tmp_path / "features.npz")
    matcher = TemporalMatcher(index, solid_top_k=8, edge_top_k=3, max_hold=2, seed=7)
    queries = np.zeros((16, 256), dtype=np.float32)
    history = [matcher.match(queries, frame).indices.copy() for frame in range(6)]
    assert any(np.any(frame != history[0]) for frame in history[3:])


def test_static_cells_stay_stable_before_max_hold(tmp_path):
    index = make_index(tmp_path / "features.npz")
    matcher = TemporalMatcher(index, solid_top_k=8, edge_top_k=3, max_hold=18, seed=7)
    queries = np.zeros((16, 256), dtype=np.float32)
    history = np.stack([matcher.match(queries, frame).indices for frame in range(12)])
    change_rate = np.mean(history[1:] != history[:-1])
    assert change_rate < 0.02


def test_d4_variants_do_not_consume_physical_top_k(tmp_path):
    physical_values = np.linspace(0.0, 0.2, 5)
    views = np.repeat([to_view(v) for v in physical_values], 256).reshape(5, 256)
    index = write_index(tmp_path / "augmented.npz", views, augment_d4=True)
    assert index.max_variants == 8
    matcher = TemporalMatcher(
        index,
        solid_top_k=4,
        edge_top_k=3,
        cooldown_penalty=0.5,
        max_hold=18,
        seed=7,
    )
    result = matcher.match(np.zeros((16, 256), dtype=np.float32), 0)
    assert len(set(index.tile_ids[result.indices].tolist())) >= 3


def test_edge_cells_pick_exact_best_without_cooldown(tmp_path):
    edge = np.full((16, 16), LUMINANCE_LOW, dtype=np.float32)
    edge[:, 8:] = LUMINANCE_HIGH
    views = np.stack([edge.reshape(256)] + [np.full(256, to_view(0.5))] * 5)
    index = write_index(tmp_path / "edge.npz", views)
    matcher = TemporalMatcher(index, solid_top_k=4, edge_top_k=1, cooldown_penalty=10.0, seed=3)
    query = np.zeros((16, 16), dtype=np.float32)
    query[:, 8:] = 1.0
    queries = np.repeat(query.reshape(1, 256), 16, axis=0)
    for frame in range(5):
        result = matcher.match(queries, frame)
        assert np.all(result.indices == 0)
        assert result.mean_absolute_error < 1e-6


def test_faiss_search_returns_nearest(tmp_path):
    index = make_index(tmp_path / "features.npz")
    distances, indices = index.search(np.full((1, 256), 0.51, dtype=np.float32), 3)
    assert distances.shape == indices.shape == (1, 3)
    assert int(indices[0, 0]) in {15, 16}
