import numpy as np
from PIL import Image

from badapple_china.features import BRIGHT, DARK, EDGE
from badapple_china.solids import ToneModel, select_bright_solids
from test_matcher import write_index


def build(tmp_path, tiles, kinds=None):
    """One tile per entry (an RGB tuple or an HxWx3 array); the indexed view is a flat patch at the mean luma."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    views = []
    for number, tile in enumerate(tiles):
        pixels = np.full((256, 256, 3), tile, dtype=np.uint8) if not isinstance(tile, np.ndarray) else tile
        Image.fromarray(pixels).save(data_dir / f"{number}.jpg", quality=100, subsampling=0)
        views.append(np.full(256, round(float(pixels.mean())), dtype=np.uint8))
    kinds = np.full(len(tiles), BRIGHT, dtype=np.uint8) if kinds is None else np.asarray(kinds, dtype=np.uint8)
    index = write_index(data_dir / "features.npz", np.stack(views), kinds)
    return data_dir, index


def cloud():
    rng = np.random.default_rng(0)
    patchy = np.where(rng.random((8, 8, 1)) < 0.5, 140, 255).repeat(32, axis=0).repeat(32, axis=1)
    return np.repeat(patchy, 3, axis=2).astype(np.uint8)  # neutral but blotchy: luma std ~ 57


TILES = [
    (205, 205, 205),  # 0 neutral, on the target
    (200, 200, 200),  # 1 neutral
    (230, 215, 170),  # 2 cream: strong chroma
    (190, 225, 190),  # 3 green: strong chroma
    cloud(),  # 4 blotchy cloud
    (150, 150, 150),  # 5 too dim
    (210, 210, 210),  # 6 neutral
]


def test_tone_model_reads_view_colours(tmp_path):
    half = np.zeros((256, 256, 3), dtype=np.uint8)
    half[:, :128] = (30, 30, 30)
    half[:, 128:] = (200, 180, 160)
    data_dir, index = build(tmp_path, [(205, 205, 205), (190, 225, 190), half], [BRIGHT, BRIGHT, EDGE])
    tones = ToneModel(index, data_dir)
    assert np.allclose(tones.solid_rgb[0], (205, 205, 205), atol=1.5)
    assert np.allclose(tones.solid_rgb[1], (190, 225, 190), atol=1.5)
    edge = index.solid_count  # the first edge descriptor
    assert np.allclose(tones.bright_pixel_rgb(edge), (200, 180, 160), atol=2.0)  # only the bright side counts
    assert np.allclose(tones.stats(edge).mean_rgb, (115, 105, 95), atol=2.0)
    assert tones.stats(edge) is tones.stats(edge + 5)  # the eight D4 variants of a view share one measurement
    dark_data, dark_index = build(tmp_path / "d", [(20, 20, 20), (205, 205, 205)], [DARK, BRIGHT])
    assert np.isnan(ToneModel(dark_index, dark_data).solid_rgb[0]).all()  # only bright views are measured up front


def test_clean_pool_drops_chroma_cloud_and_dim_tiles(tmp_path):
    data_dir, index = build(tmp_path, TILES)
    tones = ToneModel(index, data_dir)
    allowed, info = select_bright_solids(index, tones, max_tiles=3, min_tiles=3)
    kept = {int(index.tile_ids[d]) for d in range(index.solid_count) if allowed[d]}
    assert kept == {0, 1, 6}  # cream, green, cloud and dim tiles are all dropped
    assert info["tiles"] == 3 and info["dropped_views"] == 4
    assert 195 <= info["luma_min"] <= info["luma_max"] <= 215 and info["chroma"] == 0.0


def test_clean_pool_ranks_by_distance_to_the_matching_target(tmp_path):
    data_dir, index = build(tmp_path, TILES)
    allowed, _ = select_bright_solids(index, ToneModel(index, data_dir), max_tiles=1, min_tiles=1)
    assert {int(index.tile_ids[d]) for d in range(index.solid_count) if allowed[d]} == {0}  # luma 205 is the target


def test_clean_pool_relaxes_the_hard_limits_rather_than_starve(tmp_path):
    data_dir, index = build(tmp_path, TILES)
    allowed, info = select_bright_solids(index, ToneModel(index, data_dir), max_tiles=1, min_tiles=6)
    assert info["tiles"] == 6 and int(allowed.sum()) == 6  # a full frame still needs enough distinct tiles


def test_clean_pool_keeps_non_bright_descriptors_allowed(tmp_path):
    data_dir, index = build(tmp_path, [(205, 205, 205), (20, 20, 20), (200, 200, 200)], [BRIGHT, DARK, BRIGHT])
    allowed, _ = select_bright_solids(index, ToneModel(index, data_dir), max_tiles=1, min_tiles=1)
    assert allowed.shape == (index.descriptor_count,) and allowed[1] and allowed.sum() == 2  # the dark view stays
