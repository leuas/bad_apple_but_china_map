import numpy as np
from PIL import Image

from badapple_china import render
from badapple_china.catalog import backfill_image_blobs, connect
from badapple_china.features import (
    LUMINANCE_HIGH,
    LUMINANCE_LOW,
    build_features,
    classify_tile,
    crop_box,
    d4_variants,
    diagnose_catalog,
)
from badapple_china.matcher import FeatureIndex
from badapple_china.render import LEVELS_LUT, TileCache


def make_catalog(data_dir):
    tile_dir = data_dir / "tiles"
    tile_dir.mkdir(parents=True)
    half = np.full((256, 256), 190, dtype=np.uint8)
    half[:, :128] = 60
    images = {
        "dark.png": np.full((256, 256), 50, dtype=np.uint8),
        "muddy.png": np.full((256, 256), 120, dtype=np.uint8),
        "bright.png": np.full((256, 256), 200, dtype=np.uint8),
        "contrast.png": half,
    }
    db = connect(data_dir / "catalog.sqlite3")
    for number, (name, pixels) in enumerate(images.items(), 1):
        Image.fromarray(pixels).save(tile_dir / name)
        db.execute(
            """INSERT INTO tiles
               (z,x,y,lon,lat,province,province_code,sample_zone,image_path,elevation_m,status)
               VALUES (10,?,?,?,?,?,?,?,?,?,'downloaded')""",
            (number, number, 100.0, 30.0, "Test", "00", "test", f"tiles/{name}", 100.0),
        )
    db.commit()
    return db


def test_shifted_crops_strict_pool_and_d4(tmp_path):
    data_dir = tmp_path / "data"
    db = make_catalog(data_dir)
    backfill_image_blobs(db, data_dir, 4)
    assert db.execute("SELECT COUNT(*) FROM tiles WHERE image_blob IS NOT NULL").fetchone()[0] == 4
    db.close()

    # Dark, bright, and contrast tiles receive nine crops; the muddy tile receives none.
    assert diagnose_catalog(data_dir) == {
        "rejected": 1,
        "solid_dark": 10,
        "solid_bright": 10,
        "edge": 10,
    }
    blob_image = TileCache(data_dir).get("tiles/does-not-exist.png", tile_id=1)
    assert np.asarray(blob_image).mean() == LEVELS_LUT[50]

    output = data_dir / "features.npz"
    build_features(data_dir, output, augment_d4=True, max_descriptors=10_000)
    bundle = np.load(output)
    assert int(bundle["base_tile_count"][0]) == 3
    assert bundle["views"].shape == (30, 256)
    assert set(bundle["tile_ids"].tolist()) == {1, 3, 4}
    assert set(bundle["crops"].tolist()) == set(range(10))
    assert np.allclose(bundle["contrast"], [LUMINANCE_LOW, LUMINANCE_HIGH])
    index = FeatureIndex(output)
    assert index.features.shape == (240, 256)
    assert np.array_equal(index.transforms[:8], np.arange(8))
    assert np.all(index.crops[:8] == index.crops[0])


def test_descriptor_cap_preserves_bright_and_edge_quotas(tmp_path):
    data_dir = tmp_path / "data"
    make_catalog(data_dir).close()
    output = data_dir / "features.npz"
    build_features(data_dir, output, augment_d4=True, max_descriptors=8 * 12)
    bundle = np.load(output)
    classes = bundle["tile_classes"].tolist()
    assert len(classes) == 12
    assert classes.count("solid_bright") == 3
    assert classes.count("solid_dark") == 1
    assert classes.count("edge") == 8


def test_crop_geometry():
    assert crop_box(0) == (0, 0, 256, 256)
    assert crop_box(1) == (0, 0, 160, 160)
    assert crop_box(5) == (48, 48, 208, 208)
    assert crop_box(9) == (96, 96, 256, 256)
    assert crop_box(5, 512) == (96, 96, 416, 416)


def test_displayed_crop_and_transform_match_descriptor(tmp_path, monkeypatch):
    monkeypatch.setattr(render, "LEVELS_LUT", list(range(256)) * 3)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    connect(data_dir / "catalog.sqlite3").close()
    yy, xx = np.mgrid[0:256, 0:256]
    pixels = (30 + 180 * np.exp(-(((xx - 190) / 55.0) ** 2 + ((yy - 70) / 25.0) ** 2))).astype(np.uint8)
    Image.fromarray(pixels).save(data_dir / "asymmetric.png")
    base = Image.fromarray(pixels)
    for crop in (0, 5, 9):
        view = np.asarray(base.crop(crop_box(crop)).resize((16, 16), Image.Resampling.LANCZOS), dtype=np.float32)
        variants = d4_variants(view[None])
        for transform in range(8):
            shown = TileCache(data_dir).get("asymmetric.png", transform, crop=crop)
            shown_view = np.asarray(shown.convert("L").resize((16, 16), Image.Resampling.LANCZOS), dtype=np.float32)
            assert np.abs(shown_view - variants[transform]).max() <= 3.0


def test_strict_filter_boundaries():
    full = lambda value: np.full((16, 16), value, dtype=np.float32)  # noqa: E731
    assert classify_tile(full(59)) == "solid_dark"
    assert classify_tile(full(60)) is None
    assert classify_tile(full(181)) == "solid_bright"
    assert classify_tile(full(180)) is None

    def split(low: float, high: float) -> np.ndarray:
        return np.pad(np.full((16, 8), low, dtype=np.float32), ((0, 0), (0, 8)), constant_values=high)

    assert classify_tile(split(168, 232)) is None  # mean 200, std exactly 32, spread 64
    assert classify_tile(split(50, 116)) == "edge"  # p95 - p05 = 66
    assert classify_tile(split(50, 115)) is None  # p95 - p05 = 65
    corner = full(50)
    corner[:5, :5] = 230  # ~10% corner edge now qualifies without a std floor
    assert classify_tile(corner) == "edge"
