import io

import numpy as np
from PIL import Image

from badapple_china import render
from badapple_china.catalog import backfill_image_blobs, connect
from badapple_china.features import (
    BRIGHT,
    DARK,
    EDGE,
    LUMINANCE_HIGH,
    LUMINANCE_LOW,
    build_features,
    classify_tile,
    crop_box,
    d4_variants,
    diagnose_catalog,
    extract_tile_views,
    select_neutral_bright,
)
from badapple_china.matcher import FeatureIndex
from badapple_china.render import LEVELS_LUT, TileCache


def make_catalog(data_dir):
    tile_dir = data_dir / "tiles"
    tile_dir.mkdir(parents=True)
    noise = np.random.default_rng(0).integers(-12, 13, size=(256, 256))
    half = np.full((256, 256), 190, dtype=np.uint8)
    half[:, :128] = 60
    images = {
        "dark.png": np.clip(50 + noise, 0, 255).astype(np.uint8),
        "muddy.png": np.full((256, 256), 120, dtype=np.uint8),
        "bright.png": np.clip(200 + noise, 0, 255).astype(np.uint8),
        "contrast.png": half,
        "cloud.png": np.full((256, 256), 200, dtype=np.uint8),  # blank: std 0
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
    backfill_image_blobs(db, data_dir, 5)
    assert db.execute("SELECT COUNT(*) FROM tiles WHERE image_blob IS NOT NULL").fetchone()[0] == 5
    db.close()

    # Dark, bright, and contrast tiles receive nine crops; the muddy tile receives none.
    assert diagnose_catalog(data_dir) == {
        "rejected": 1,
        "solid_dark": 10,
        "solid_bright": 20,  # includes the blank cloud tile, excluded later by texture
        "edge": 10,
    }
    blob_image = TileCache(data_dir).get("tiles/does-not-exist.png", tile_id=2)
    assert np.asarray(blob_image).mean() == LEVELS_LUT[120]

    output = data_dir / "features.npz"
    build_features(data_dir, output, augment_d4=True)
    bundle = np.load(output)
    assert int(bundle["base_tile_count"][0]) == 3  # the blank cloud tile is not indexed
    assert 5 not in bundle["tile_ids"].tolist()
    assert bundle["views"].shape == (30, 256)
    assert np.all(bundle["texture"][bundle["kinds"] != EDGE] >= 4.0)
    assert set(bundle["tile_ids"].tolist()) == {1, 3, 4}
    assert set(bundle["crops"].tolist()) == set(range(10))
    assert np.allclose(bundle["contrast"], [LUMINANCE_LOW, LUMINANCE_HIGH])
    index = FeatureIndex(output)
    # Solids stay 1x; every edge view expands to the eight D4 orientations.
    assert index.solid_count == 20
    assert index.edge_count == 80
    assert index.descriptor_count == 100
    assert np.all(index.transforms[:20] == 0)
    assert np.array_equal(index.transforms[20:28], np.arange(8))
    assert index.tile_ids[0] in {1, 3}
    assert index.tile_classes[25] == "edge"


def test_solid_caps_keep_darkest_and_limit_bright(tmp_path):
    data_dir = tmp_path / "data"
    make_catalog(data_dir).close()
    output = data_dir / "features.npz"
    build_features(data_dir, output, augment_d4=True, dark_views=3, bright_views=4)
    kinds = np.load(output)["kinds"].tolist()
    assert kinds.count(DARK) == 3
    assert kinds.count(BRIGHT) == 4
    assert kinds.count(EDGE) == 10


def test_neutral_bright_selection_uses_strict_warmth_when_enough():
    candidates = np.arange(1000)
    warmth = np.where(candidates < 500, 5.0, 70.0).astype(np.float32)
    means = np.full(1000, 200.0, dtype=np.float32)
    kept, cap, strict = select_neutral_bright(candidates, means, warmth)
    assert strict == 500 and cap == 16.0
    assert len(kept) == 500 and kept.max() < 500


def test_neutral_bright_selection_relaxes_just_enough():
    candidates = np.arange(1000)
    warmth = np.concatenate([np.full(100, 4.0), np.linspace(18.0, 80.0, 900)]).astype(np.float32)
    means = np.full(1000, 200.0, dtype=np.float32)
    kept, cap, strict = select_neutral_bright(candidates, means, warmth)
    assert strict == 100
    assert len(kept) == 600
    assert np.isclose(cap, np.sort(warmth)[599])
    assert warmth[kept].max() <= cap


def test_extracted_warmth_separates_neutral_and_cream_tiles():
    def encode(color):
        buffer = io.BytesIO()
        Image.new("RGB", (256, 256), color).save(buffer, format="PNG")
        return buffer.getvalue()

    _, _, neutral, _ = extract_tile_views(encode((220, 220, 220)))
    _, _, cream, flat = extract_tile_views(encode((235, 205, 150)))
    assert np.all(np.abs(neutral) < 1.0)
    assert np.all(cream > 60.0)
    assert np.all(flat < 1.0)  # a blank tile has no texture


def test_display_curve_is_soft_s_curve():
    lut = LEVELS_LUT[:256]
    assert lut[10] == 0 and lut[235] == 255
    assert all(a <= b for a, b in zip(lut, lut[1:]))
    # Highlights and shadows roll off instead of clipping: neighbouring tones stay distinct.
    assert lut[220] < 255 and lut[225] < lut[230] < lut[235]
    assert lut[25] > 0 and lut[20] < lut[25] < lut[30]
    assert lut[122] - lut[110] > 12  # mid-tone slope is above 1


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
    assert classify_tile(full(179)) == "solid_bright"
    assert classify_tile(full(178)) is None

    def split(low: float, high: float) -> np.ndarray:
        return np.pad(np.full((16, 8), low, dtype=np.float32), ((0, 0), (0, 8)), constant_values=high)

    assert classify_tile(split(168, 232)) is None  # mean 200, std exactly 32, spread 64
    assert classify_tile(split(50, 116)) == "edge"  # p95 - p05 = 66
    assert classify_tile(split(50, 115)) is None  # p95 - p05 = 65
    corner = full(50)
    corner[:5, :5] = 230  # ~10% corner edge now qualifies without a std floor
    assert classify_tile(corner) == "edge"
