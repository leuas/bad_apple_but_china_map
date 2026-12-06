import io

import numpy as np
from PIL import Image

from badapple_china.catalog import backfill_image_blobs, connect
from badapple_china.features import (
    BINARY_THRESHOLD,
    BRIGHT,
    DARK,
    EDGE,
    FINE_ANGLES,
    FINE_EXT,
    FINE_SHIFTS,
    LUMINANCE_HIGH,
    LUMINANCE_LOW,
    TARGET_HIGH,
    ViewTable,
    apply_d4,
    append_features,
    artifact_flags,
    build_features,
    classify_tile,
    collect_views,
    crop_box,
    d4_variants,
    diagnose_catalog,
    extract_tile_views,
    fine_center,
    fine_image,
    fine_window,
    fine_window_seam_span,
    has_mosaic_seam,
    seam_span,
    has_void_strip,
    laplacian_variance,
    select_neutral_bright,
    select_views,
)
from badapple_china.matcher import FeatureIndex
from badapple_china.render import TileCache


def wavy_edge(low: int, high: int, seed: int = 1) -> np.ndarray:
    """A curved (non-straight) dark/bright boundary with texture noise."""
    yy, xx = np.mgrid[0:256, 0:256]
    boundary = 128 + 18 * np.sin(yy / 17.0)
    noise = np.random.default_rng(seed).integers(-10, 11, size=(256, 256))
    return np.clip(np.where(xx < boundary, low, high) + noise, 0, 255).astype(np.uint8)


def make_catalog(data_dir):
    tile_dir = data_dir / "tiles"
    tile_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    noise = rng.integers(-12, 13, size=(256, 256))
    seam = np.where(np.arange(256)[None, :] < 128, 60, 160) + rng.integers(-6, 7, size=(256, 256))
    void = wavy_edge(50, 190, seed=2)
    void[:, :12] = 0  # a nodata border
    clipped = np.clip(215 + noise // 3, 0, 255)
    clipped[rng.random((256, 256)) < 0.2] = 255
    images = {
        "dark.png": np.clip(50 + noise, 0, 255),
        "muddy.png": np.full((256, 256), 120),
        "bright.png": np.clip(200 + noise, 0, 255),
        "contrast.png": wavy_edge(60, 190),
        "cloud.png": np.full((256, 256), 200),  # blank: no texture
        "seam.png": seam,  # a ruler-straight mosaic seam
        "void.png": void,
        "clipped.png": clipped,
    }
    db = connect(data_dir / "catalog.sqlite3")
    for number, (name, pixels) in enumerate(images.items(), 1):
        Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(tile_dir / name)
        db.execute(
            """INSERT INTO tiles
               (z,x,y,lon,lat,province,province_code,sample_zone,image_path,elevation_m,status)
               VALUES (10,?,?,?,?,?,?,?,?,?,'downloaded')""",
            (number, number, 100.0, 30.0, "Test", "00", "test", f"tiles/{name}", 100.0),
        )
    db.commit()
    return db


def test_artifact_views_are_filtered_and_pool_is_authentic(tmp_path):
    data_dir = tmp_path / "data"
    db = make_catalog(data_dir)
    backfill_image_blobs(db, data_dir, 8)
    assert db.execute("SELECT COUNT(*) FROM tiles WHERE image_blob IS NOT NULL").fetchone()[0] == 8
    db.close()

    table = collect_views(data_dir, use_cache=False)
    flags = artifact_flags(table)
    tile_of = np.asarray([table.rows[row]["id"] for row in table.view_rows])
    for tile, reason in ((5, "blurry"), (6, "seam"), (7, "clipped"), (8, "clipped")):
        assert flags[reason][tile_of == tile].all(), (tile, reason)
    for tile in (1, 3, 4):  # the genuine tiles survive every filter
        assert not any(flags[reason][tile_of == tile].any() for reason in flags), tile

    counts = diagnose_catalog(data_dir)
    assert counts["solid_dark"] == 10 and counts["solid_bright"] == 30 and counts["edge"] >= 20
    blob_image = TileCache(data_dir).get("tiles/does-not-exist.png", tile_id=2)
    assert np.asarray(blob_image).mean() == 120  # raw pixels, no color grade

    output = data_dir / "features.npz"
    build_features(data_dir, output, augment_d4=True)
    bundle = np.load(output)
    assert set(bundle["tile_ids"].tolist()) == {1, 3, 4}  # artifacts never reach the index
    assert np.all(bundle["texture"][bundle["kinds"] != EDGE] >= 4.0)
    assert np.all(bundle["laplacian"] >= 12.0)
    assert set(bundle["crops"].tolist()) == set(range(10))
    assert np.allclose(bundle["contrast"], [LUMINANCE_LOW, LUMINANCE_HIGH])
    assert float(bundle["binary_threshold"][0]) == BINARY_THRESHOLD == 120.0
    index = FeatureIndex(output)
    solids, edges = index.solid_count, index.edge_count
    assert solids == 20 and edges % 8 == 0  # solids stay 1x; edge views expand 8x
    assert index.descriptor_count == solids + edges
    assert np.all(index.transforms[:solids] == 0)
    assert np.array_equal(index.transforms[solids : solids + 8], np.arange(8))
    assert index.tile_classes[solids + 3] == "edge"
    # Stage-2 patches exist for every edge base view, and the centre window always allows 0 degrees.
    assert index.fine_patches.shape == (edges // 8, len(FINE_ANGLES), FINE_EXT, FINE_EXT)
    assert index.fine_valid.all()  # windows come from the full parent tile, so no slot is skipped


def test_solid_caps_rank_by_target_closeness(tmp_path):
    data_dir = tmp_path / "data"
    make_catalog(data_dir).close()
    output = data_dir / "features.npz"
    build_features(data_dir, output, augment_d4=True, dark_views=3, bright_views=4)
    kinds = np.load(output)["kinds"].tolist()
    assert kinds.count(DARK) == 3
    assert kinds.count(BRIGHT) == 4


def test_select_views_prefers_means_near_the_target_and_respects_usable():
    classes = np.asarray([DARK] * 5 + [BRIGHT] * 5 + [EDGE] * 3, dtype=np.uint8)
    means = np.asarray([5, 33, 37, 58, 20, 170, 204, 206, 230, 180, 90, 90, 90], dtype=np.float32)
    chroma = np.zeros(13, dtype=np.float32)
    texture = np.full(13, 20.0, dtype=np.float32)
    usable = np.ones(13, dtype=bool)
    usable[1] = False  # an artifact view is never selected
    usable[11] = False
    selected, _ = select_views(classes, means, chroma, texture, usable, dark_views=2, bright_views=2)
    assert selected.tolist() == [2, 4, 6, 7, 10, 12]  # darks nearest 35 (37, 20), whites nearest 205
    assert 1 not in selected and 11 not in selected


def test_neutral_bright_selection_is_strict_and_ranks_by_target():
    candidates = np.arange(1000)
    chroma = np.where(candidates < 300, 6.0, 40.0).astype(np.float32)
    chroma[290:300] = 25.9  # just inside the cap
    chroma[300:310] = 26.0  # exactly at the cap is rejected
    means = np.linspace(170.0, 232.0, 1000).astype(np.float32)
    kept, passing = select_neutral_bright(candidates, means, chroma, maximum=2500)
    assert passing == 300
    assert len(kept) == 300 and kept.max() < 300  # no relaxation, even though fewer than 400 pass
    trimmed, _ = select_neutral_bright(candidates, means, chroma, maximum=50)
    assert len(trimmed) == 50
    assert np.all(np.abs(means[trimmed] - TARGET_HIGH) < 35.0)  # nearest the 205 white target


def test_extracted_chroma_rejects_peach_and_mint_tints():
    def encode(color):
        buffer = io.BytesIO()
        Image.new("RGB", (256, 256), color).save(buffer, format="PNG")
        return buffer.getvalue()

    chroma = {
        name: extract_tile_views(encode(color))["chroma"]
        for name, color in {
            "neutral": (220, 220, 220),
            "mint": (205, 232, 222),
            "peach": (235, 205, 150),
        }.items()
    }
    assert np.all(chroma["neutral"] < 1.0)
    assert np.all(chroma["mint"] >= 22.0)  # a visible mint cast is now excluded
    assert np.all(chroma["peach"] > 60.0)
    assert np.all(extract_tile_views(encode((200, 200, 200)))["texture"] < 1.0)  # blank tile: no texture


def test_crop_geometry():
    assert crop_box(0) == (0, 0, 256, 256)
    assert crop_box(1) == (0, 0, 160, 160)
    assert crop_box(5) == (48, 48, 208, 208)
    assert crop_box(9) == (96, 96, 256, 256)
    assert crop_box(5, 512) == (96, 96, 416, 416)


def test_displayed_crop_and_transform_match_descriptor(tmp_path):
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
    assert classify_tile(full(170)) == "solid_bright"
    assert classify_tile(full(169)) is None
    assert classify_tile(full(232)) == "solid_bright"
    assert classify_tile(full(233)) is None  # blown-out whites are not "solid bright"

    def split(low: float, high: float) -> np.ndarray:
        return np.pad(np.full((16, 8), low, dtype=np.float32), ((0, 0), (0, 8)), constant_values=high)

    assert classify_tile(split(168, 232)) is None  # mean 200, std exactly 32, spread 64
    assert classify_tile(split(50, 116)) == "edge"  # p95 - p05 = 66
    assert classify_tile(split(50, 115)) is None  # p95 - p05 = 65
    corner = full(50)
    corner[:5, :5] = 230  # ~10% corner edge now qualifies without a std floor
    assert classify_tile(corner) == "edge"


def test_fine_windows_come_from_the_full_tile_without_black_corners():
    assert fine_window(0, 0.0) == fine_window(5, 0.0) == 202  # 180 px scored window + 2 px pad each side
    assert fine_window(0, 37.5) == 178  # shrinks only as far as the rotated square must fit the tile
    white = Image.new("L", (256, 256), 255)
    for crop in range(10):
        for angle in FINE_ANGLES:
            side = fine_window(crop, angle)
            cx, cy = fine_center(crop, angle)
            half = side / 2.0 * (abs(np.cos(np.radians(angle))) + abs(np.sin(np.radians(angle))))
            assert half <= min(cx, cy, 256 - cx, 256 - cy)  # the rotated window stays inside the tile
            for shift_x in FINE_SHIFTS:
                for shift_y in FINE_SHIFTS:
                    window = fine_image(white, crop, angle, (shift_x, shift_y))
                    assert window.size == (round(side * 32 / FINE_EXT),) * 2
                    assert np.asarray(window).min() == 255, (crop, angle)  # never samples the black fill
    assert fine_center(5, 0.0) == (128.0, 128.0)  # the middle crop is already centred and never nudged


def test_apply_d4_matches_the_descriptor_variants():
    rng = np.random.default_rng(4)
    views = rng.integers(0, 255, size=(3, 16, 16)).astype(np.uint8)
    variants = d4_variants(views)
    for tile in range(3):
        for transform in range(8):
            assert np.array_equal(apply_d4(views[tile], transform), variants[tile * 8 + transform])
    stacked = apply_d4(views[None], 6)  # leading axes pass through
    assert np.array_equal(stacked[0, 1], variants[1 * 8 + 6])


def test_mosaic_seam_detector_flags_only_ruler_straight_steps():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 3, size=(160, 160))
    straight = noise + np.where(np.arange(160)[None, :] < 70, 60.0, 120.0)
    assert has_mosaic_seam(straight)
    assert has_mosaic_seam(straight.T)  # horizontal seams too
    ramp = noise + np.linspace(60, 120, 160)[None, :]
    assert not has_mosaic_seam(ramp)  # a gradual ramp is terrain, not a seam
    yy = np.arange(160)[:, None]
    wavy = noise + np.where(np.arange(160)[None, :] < 70 + 25 * np.sin(yy / 15.0), 60.0, 120.0)
    assert not has_mosaic_seam(wavy)  # a meandering coastline is not a seam
    assert not has_mosaic_seam(noise + 90)


def test_mosaic_seam_detector_catches_partial_seams():
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 3, size=(160, 160))
    ground = noise + 90.0
    half = ground.copy()
    half[:80, 70:] += 60.0  # an L-shaped patch border: a straight step over 50% of the rows
    assert has_mosaic_seam(half)
    assert seam_span(half) >= 0.45
    short = ground.copy()
    short[:56, 70:110] += 60.0  # a 35%-by-25% block corner: short edges, not a stitch line
    assert not has_mosaic_seam(short)


def test_void_strip_and_laplacian_floor():
    rng = np.random.default_rng(2)
    terrain = np.clip(rng.normal(100, 30, size=(256, 256)), 0, 255)
    assert not has_void_strip(terrain)
    black = terrain.copy()
    black[:, :9] = 0
    assert has_void_strip(black)
    white = terrain.copy()
    white[200:210, :] = 255
    assert has_void_strip(white)
    assert laplacian_variance(np.full((64, 64), 120.0, dtype=np.float32)) == 0.0
    assert laplacian_variance(terrain.astype(np.float32)) > 12.0


def test_clipped_fraction_thresholds():
    table = ViewTable(
        rows=[], views=np.zeros((4, 16, 16), np.uint8), view_rows=np.zeros(4, np.int32),
        crops=np.zeros(4, np.uint8), chroma=np.zeros(4, np.float32), texture=np.zeros(4, np.float32),
        laplacian=np.full(4, 100.0, np.float32),
        clip_high=np.asarray([0.14, 0.16, 0.0, 0.0], np.float32),
        clip_low=np.asarray([0.0, 0.0, 0.14, 0.16], np.float32),
        seam_span=np.asarray([0.0, 0.46, 0.44, 0.9], np.float32), void=np.zeros(4, np.bool_),
    )
    assert artifact_flags(table)["clipped"].tolist() == [False, True, False, True]
    assert artifact_flags(table)["seam"].tolist() == [False, True, False, True]


def test_mosaic_seam_detector_catches_diagonal_seams():
    rng = np.random.default_rng(5)
    noise = rng.normal(0, 3, size=(160, 160))
    yy, xx = np.mgrid[:160, :160]
    down = noise + np.where(xx - yy < 20, 60.0, 120.0)  # a 45 degree seam
    up = noise + np.where(xx + yy < 150, 60.0, 120.0)  # a 135 degree seam
    assert has_mosaic_seam(down) and has_mosaic_seam(up)
    assert seam_span(down) > 0.9
    corner = noise + 90.0 + np.where((xx - yy >= 20) & (yy < 56) & (xx < 90), 60.0, 0.0)  # a 35% diagonal run
    assert not has_mosaic_seam(corner)
    stub = noise + np.where(xx + yy < 30, 60.0, 120.0)  # a short corner diagonal is not a stitch line
    assert not has_mosaic_seam(stub)
    assert not has_mosaic_seam(noise + np.where(xx < 70 + 25 * np.sin(yy / 15.0), 60.0, 120.0))  # coastline
    assert not has_mosaic_seam(noise + (xx + yy) * 0.4)  # a gradual ramp


def test_stage2_windows_are_checked_for_seams_before_rotation():
    rng = np.random.default_rng(6)
    tile = rng.normal(0, 3, size=(256, 256)) + np.where(np.arange(256)[None, :] < 120, 60.0, 130.0)
    clean = rng.normal(100, 3, size=(256, 256))
    for angle in FINE_ANGLES:  # a vertical seam crosses every window, however it is rotated
        assert fine_window_seam_span(tile.astype(np.float32), 5, angle) >= 0.45
        assert fine_window_seam_span(clean.astype(np.float32), 5, angle) < 0.45


def test_append_matches_a_full_rebuild_for_new_edge_and_bright_tiles(tmp_path):
    data_dir = tmp_path / "data"
    db = make_catalog(data_dir)
    db.execute("UPDATE tiles SET status='queued' WHERE id IN (3, 4)")  # bright.png and contrast.png arrive later
    db.commit()
    partial = data_dir / "partial.npz"
    build_features(data_dir, partial, augment_d4=True, use_cache=False)
    db.execute("UPDATE tiles SET status='downloaded' WHERE id IN (3, 4)")
    db.commit()
    db.close()
    full = data_dir / "full.npz"
    build_features(data_dir, full, augment_d4=True, use_cache=False)

    assert append_features(data_dir, partial, since_id=2, until_id=4) > 0
    assert append_features(data_dir, partial, since_id=2, until_id=4) == 0  # a rerun changes nothing

    def views(path):
        bundle = np.load(path)
        keep = bundle["kinds"] != DARK  # appending never touches the fixed-size solid-dark pool
        return sorted(
            (int(t), int(c), v.tobytes()) for t, c, v in zip(bundle["tile_ids"][keep], bundle["crops"][keep], bundle["views"][keep])
        )

    assert views(partial) == views(full)
    merged, reference = np.load(partial), np.load(full)
    assert int(merged["base_tile_count"][0]) == int(reference["base_tile_count"][0])
    index = FeatureIndex(partial)  # the appended bundle is a valid index
    assert index.fine_patches.shape[0] == index.edge_count // 8
    assert index.edge_binary_index.ntotal == index.edge_count
