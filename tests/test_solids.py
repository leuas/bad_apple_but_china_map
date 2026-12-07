import numpy as np
from PIL import Image

from badapple_china.features import BRIGHT
from badapple_china.solids import select_bright_solids
from test_matcher import write_index


def build(tmp_path, colors):
    """One solid-bright tile per RGB colour; the indexed luma is the colour's mean."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    views = []
    for number, rgb in enumerate(colors):
        Image.new("RGB", (256, 256), rgb).save(data_dir / f"{number}.jpg", quality=100)
        views.append(np.full(256, round(float(np.mean(rgb))), dtype=np.uint8))
    index = write_index(data_dir / "features.npz", np.stack(views), np.full(len(colors), BRIGHT, dtype=np.uint8))
    return data_dir, index


COLORS = [
    (212, 212, 212),  # 0 neutral, on target
    (205, 205, 205),  # 1 neutral, slightly dim
    (180, 180, 180),  # 2 neutral but dim
    (190, 214, 196),  # 3 green cast at the right brightness
    (225, 225, 225),  # 4 neutral, bright
    (200, 215, 198),  # 5 green cast
]


def test_clean_pool_drops_dim_and_greenish_tiles(tmp_path):
    data_dir, index = build(tmp_path, COLORS)
    allowed, info = select_bright_solids(index, data_dir, max_tiles=3, min_tiles=3)
    kept = {int(index.tile_ids[d]) for d in range(index.solid_count) if allowed[d]}
    assert kept == {0, 1, 4}  # on-target neutral tiles win; dim and green-cast ones are dropped
    assert info["tiles"] == 3 and info["dropped_views"] == 3 and info["cast_excess"] == 0.0


def test_clean_pool_never_shrinks_below_the_minimum(tmp_path):
    data_dir, index = build(tmp_path, COLORS)
    allowed, info = select_bright_solids(index, data_dir, max_tiles=1, min_tiles=5)
    assert info["tiles"] == 5 and int(allowed.sum()) == 5  # a full-white frame still needs enough distinct tiles
    assert not allowed[[d for d in range(index.solid_count) if int(index.tile_ids[d]) == 3]].any()  # the worst goes first


def test_clean_pool_keeps_non_bright_descriptors(tmp_path):
    data_dir, index = build(tmp_path, COLORS)
    allowed, _ = select_bright_solids(index, data_dir, max_tiles=1, min_tiles=1)
    assert allowed.shape == (index.descriptor_count,) and allowed.sum() == 1
