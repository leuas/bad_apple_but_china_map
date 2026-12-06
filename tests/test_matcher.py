from pathlib import Path

import numpy as np

from badapple_china.matcher import FeatureIndex, TemporalMatcher


def make_index(path: Path) -> FeatureIndex:
    values = np.linspace(0, 1, 32, dtype=np.float32)
    features = np.repeat(values[:, None], 256, axis=1)
    np.savez_compressed(
        path,
        features=features,
        tile_ids=np.arange(32),
        paths=np.asarray([f"{i}.jpg" for i in range(32)]),
        lons=np.zeros(32),
        lats=np.zeros(32),
        provinces=np.asarray(["test"] * 32),
        elevations=np.zeros(32),
        contrast=np.asarray([20, 235], dtype=np.float32),
    )
    return FeatureIndex(path)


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
    path = tmp_path / "augmented.npz"
    physical_values = np.linspace(0.0, 0.2, 5, dtype=np.float32)
    features = np.repeat(np.repeat(physical_values, 8)[:, None], 256, axis=1)
    np.savez_compressed(
        path,
        features=features,
        tile_ids=np.repeat(np.arange(5), 8),
        paths=np.repeat(np.asarray([f"{i}.jpg" for i in range(5)]), 8),
        lons=np.zeros(40),
        lats=np.zeros(40),
        provinces=np.asarray(["test"] * 40),
        elevations=np.zeros(40),
        transforms=np.tile(np.arange(8), 5),
        contrast=np.asarray([20, 235], dtype=np.float32),
        base_tile_count=np.asarray([5]),
    )
    index = FeatureIndex(path)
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


def test_numpy_search_returns_nearest(tmp_path):
    index = make_index(tmp_path / "features.npz")
    distances, indices = index.search(np.full((1, 256), 0.51, dtype=np.float32), 3)
    assert distances.shape == indices.shape == (1, 3)
    assert int(indices[0, 0]) in {15, 16}
