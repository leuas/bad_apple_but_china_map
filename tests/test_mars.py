import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from badapple_china import mars
from badapple_china.cli import make_parser
from badapple_china.features import EDGE, FINE_ANGLES, FINE_PAD, apply_d4
from badapple_china.geo import haversine_km
from badapple_china.matcher import TemporalMatcher


def test_crop_centres_and_mars_distance():
    centre = np.array([10670, 5335]) - mars.SIDE // 2
    xy = np.array([centre, centre + [100, 100]])
    origin, southeast = mars.coordinates(*xy.T)
    assert np.allclose(origin, 0)
    assert np.allclose(southeast, [1.687, -1.687], atol=0.001)
    assert haversine_km((179, 0), (-179, 0), mars.MARS_RADIUS_KM) == pytest.approx(118.32, abs=0.01)


def test_viking_cache_rejects_incomplete_download(tmp_path):
    (tmp_path / "viking.jpg").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="checksum"):
        mars.load_viking(tmp_path)


def test_bundled_source_has_limited_range(tmp_path):
    args = make_parser().parse_args(["mars-color"])
    assert not args.full and args.source_video is None
    with pytest.raises(ValueError, match="--source-video"):
        mars.render_mars(tmp_path, None, tmp_path / "out.mp4", tmp_path, 899, 905)


@pytest.fixture(scope="module")
def mosaic():
    # Three regions with texture at descriptor scale: dark, light, and alternating bands.
    y, x = np.indices((192, 288))
    tone = np.where((x < 96) | ((x >= 192) & (x % 16 < 8)), 60, 150)
    values = tone + (x + y) % 2 * 12 - 6
    rgb = np.stack([values + 30, values - 10, values - 20], axis=-1)
    return Image.fromarray(rgb.astype(np.uint8)).resize((2304, 1536), Image.Resampling.NEAREST)


def test_crop_limit_counts_distinct_positions_before_d4(mosaic):
    assert mars.CROP_LIMIT == 100_000
    index, xy = mars.build_index(mosaic, crop_limit=1000)
    assert len(xy) == len(np.unique(xy, axis=0)) == 1000
    assert index.descriptor_count == index.solid_count + 8 * (1000 - index.solid_count)
    assert index.edge_count >= mars.GRID**2 * 8
    with pytest.raises(ValueError, match="Crop limit"):
        mars.build_index(mosaic, crop_limit=64)


def test_descriptors_match_ungraded_rgb_crops(mosaic):
    index, xy = mars.build_index(mosaic)
    assert index.solid_count >= 128 and index.edge_count >= 64 * 8
    for descriptor in range(index.solid_count, index.solid_count + 8):
        x, y = xy[index.base_of[descriptor]]
        shown = mars.tile(mosaic, x, y, index.transforms[descriptor])
        reference = mosaic.crop((x, y, x + 128, y + 128))
        assert shown.getcolors() and sorted(shown.getcolors()) == sorted(reference.getcolors())
        assert np.allclose(index.features_of(descriptor)[0] * 255, np.asarray(shown.convert("L").reduce(8)).ravel())


def test_mars_refines_edge_with_rotation_and_shift():
    # A vertical step, requested at a tilt and offset that D4 alone cannot reproduce.
    image = Image.new("RGB", (320, 320), (60, 60, 60))
    image.paste((150, 150, 150), (160, 0, 320, 320))
    xy = np.array([[96, 96]])
    view = np.asarray(mars.tile(image, 96, 96, 0).convert("L").reduce(8))
    index = mars.MarsIndex(image, xy, view[None], np.array([EDGE]))
    matcher = TemporalMatcher(index, cells=1, target_range=mars.TARGET)
    y, x = np.mgrid[:32, :32] + 0.5
    target = np.where(x - 14 > (y - 16) * np.tan(np.radians(22.5)), 150, 60).astype(np.float32) / 255
    query = target.reshape(16, 2, 16, 2).mean(axis=(1, 3)).reshape(1, 256)
    result = matcher.match(query, 0, target.reshape(1, 1024))
    assert result.fine[0] and abs(result.angles[0]) == 22.5
    assert np.any(result.shifts)
    origin = mars.shifted_origins(xy, result.angles, result.shifts)[0]
    transform = index.transforms[result.indices[0]]
    shown = mars.tile(image, *origin, transform, result.angles[0]).convert("L")
    assert shown.getextrema()[0] > 0
    error = np.mean((np.asarray(shown.reduce(4)) >= 105) != (target * 255 >= 105))
    assert error < 0.01


def test_fine_proxy_agrees_with_render_and_excludes_map_boundary():
    y, x = np.mgrid[:320, :320]
    pixels = (40 + x // 3 + y // 5).astype(np.uint8)
    image = Image.fromarray(pixels).convert("RGB")
    xy = np.array([[0, 0], [96, 96]])
    index = mars.MarsIndex(image, xy, np.zeros((2, 256), np.uint8), np.array([EDGE, EDGE]))
    slots = np.arange(len(FINE_ANGLES))
    assert index.fine_windows(np.array([0]), slots) is None
    patches, valid = index.fine_windows(np.array([0, 8]), slots)
    assert not valid[0].any() and valid[1].all()
    for slot, angle in enumerate(FINE_ANGLES):
        dx, dy = 2, -2
        px, py = FINE_PAD + dx, FINE_PAD + dy
        selected = patches[1, slot, py:py + 32, px:px + 32]
        origin = mars.shifted_origins(xy[1:], np.array([angle]), np.array([[dx, dy]]))[0]
        transform = slot % 8
        shown = mars.tile(image, *origin, transform, angle).convert("L").reduce(4)
        assert np.allclose(np.asarray(shown), apply_d4(selected, transform), atol=2)


def test_mars_binary_loss_uses_map_threshold():
    # 110 is bright on Mars but dark at the China threshold of 120.
    index = mars.DescriptorIndex(np.zeros((1, 256), np.uint8), np.array([EDGE]), np.array([0]), 105)
    matcher = TemporalMatcher(index, hybrid_binary_weight=0.1)
    patch = np.full((1, 32, 32), 110, dtype=np.uint8)
    assert matcher._loss(patch, patch / 255, patch >= 105)[0] == pytest.approx(0)


def test_detail_preserves_aspect_and_reuses_static_terrain(mosaic):
    from badapple_china.mars_detail import DetailMosaic, SIZE

    assert make_parser().parse_args(["mars-color", "--detail"]).detail
    renderer = DetailMosaic(mosaic)
    source = Image.new("L", SIZE, 255)
    plain, centres, edges = renderer.compose(source)
    assert plain.size == (1024, 768) and len(centres) == 64 and not len(edges)
    source.paste(0, (256, 160, 537, 640))
    panel, _, edges = renderer.compose(source)
    assert len(edges) == 30  # one non-aligned side spans 480 / 16 patches
    assert np.array_equal(np.asarray(plain)[:, :256], np.asarray(panel)[:, :256])
    assert np.array_equal(np.asarray(panel), np.asarray(renderer.compose(source)[0]))
    assert panel.crop((256, 160, 528, 640)).convert("L").getextrema()[1] < mars.THRESHOLD
    # Entire edge squares come from the reported map positions, not a source-shaped overlay.
    for i, (cx, cy) in enumerate(edges):
        y = 160 + 16 * i
        actual = panel.crop((528, y, 544, y + 16))
        original = mosaic.crop((cx - 8, cy - 8, cx + 8, cy + 8))
        assert sorted(actual.getcolors()) == sorted(original.getcolors())


def test_terrain_refreshes_in_staggered_groups():
    from badapple_china.mars_detail import field_slots, HOLD

    assert make_parser().parse_args(["mars-color", "--terrain"]).terrain
    slots = np.stack([field_slots(frame) for frame in range(944, 944 + HOLD + 1)])
    changes = slots[1:] != slots[:-1]
    assert np.all(changes.sum(axis=0) == 1)
    assert set(changes.sum(axis=1)) == {5, 6}


def test_terrain_crater_is_a_native_crop_and_never_covers_an_edge(mosaic, monkeypatch):
    from badapple_china import mars_detail as detail

    for sites in detail.CRATERS:
        for _, lat, lon in sites:
            x, y = detail.crater_centre(lat, lon)
            actual = mars.coordinates(np.array([x - mars.SIDE // 2]), np.array([y - mars.SIDE // 2]))
            assert np.allclose(actual[0], (lon, lat), atol=0.01)

    # Give the small test mosaic a known landmark within its bright region.
    monkeypatch.setattr(detail, "crater_centre", lambda lat, lon: (1152, 768))
    renderer = detail.DetailMosaic(mosaic, moving=True)
    source = Image.new("L", detail.SIZE, 255)
    panel, centres, _ = renderer.compose(source, 944)
    cell = next(iter(renderer.landmarks))
    x, y = cell % 8 * mars.SIDE, cell // 8 * detail.CELL_HEIGHT
    assert tuple(centres[cell]) == (1152, 768)
    assert np.array_equal(np.asarray(panel.crop((x, y, x + 128, y + 96))),
                          np.asarray(mosaic.crop((1088, 720, 1216, 816))))
    source.paste(0, (x, y, x + 6, y + 48))
    _, _, edges = renderer.compose(source, 944)
    assert len(edges) and cell not in renderer.landmarks


def test_atlas_manifest_reconstructs_64_whole_cells(mosaic):
    from badapple_china.mars_atlas import ATLAS, UHD, _compose, _dashboard, cell_xy, crop_manifest
    from badapple_china.mars_detail import DetailMosaic
    from PIL import ImageOps

    assert make_parser().parse_args(["mars-color", "--atlas"]).atlas
    renderer = DetailMosaic(mosaic, moving=True, layout=ATLAS)
    source = Image.new("RGB", (640, 480), "white")
    source.paste("black", (160, 120, 431, 321))
    panel, fields, edges = renderer.compose(source, 944)
    assert panel.size == (2560, 1920) and len(edges)
    canvas = _compose(_dashboard(mosaic), np.asarray(mosaic), renderer, panel, source, fields, edges, 944)
    assert canvas.size == UHD
    record = crop_manifest(renderer, 944)
    assert np.asarray(record["crops"]).shape == (8, 8, 3)
    assert len(fields) + len(edges) == 64
    assert len(np.unique(np.concatenate([fields, edges]), axis=0)) == 64
    for row, crops in enumerate(record["crops"]):
        for col, (x, y, t) in enumerate(crops):
            w, h = (240, 320) if t % 2 else (320, 240)
            patch = mosaic.crop((x, y, x + w, y + h))
            if t >= 4:
                patch = ImageOps.mirror(patch)
            patch = patch.rotate(90 * (t % 4), expand=True)
            left, top = cell_xy(row * 8 + col)
            assert patch.tobytes() == canvas.crop((left, top, left + 320, top + 240)).tobytes()


def test_adaptive_atlas_splits_only_contours_and_draws_gutters(mosaic):
    from badapple_china.mars_atlas import ADAPTIVE, GAP, _compose, _dashboard, cell_xy, crop_manifest
    from badapple_china.mars_detail import DetailMosaic

    assert make_parser().parse_args(["mars-color", "--adaptive"]).adaptive
    renderer = DetailMosaic(mosaic, moving=True, layout=ADAPTIVE)
    source = Image.new("L", (640, 480), 255)
    renderer.compose(source)
    assert not renderer.split.any()

    # A straight edge exactly at a child boundary must split the parent, too.
    source.paste(0, (0, 0, 120, 480))
    panel, fields, edges = renderer.compose(source)
    assert np.array_equal(np.flatnonzero(renderer.split.any(axis=0)), [1])
    assert len(fields) + len(edges) == 56 + 8 * 4
    source.paste(0, (120, 0, 137, 480))
    panel, fields, edges = renderer.compose(source)
    assert len(edges) == 16
    base = _dashboard(mosaic)
    canvas = _compose(base, np.asarray(mosaic), renderer, panel, source, fields, edges, 0)
    record = crop_manifest(renderer, 0)
    for cell, crops in enumerate(record["cells"]):
        x, y = cell_xy(cell)
        if cell % 8 != 1:
            assert len(crops) == 1
            sx, sy, t = crops[0]
            assert t == 0
            assert canvas.crop((x, y, x + 320, y + 240)).tobytes() == mosaic.crop((sx, sy, sx + 320, sy + 240)).tobytes()
            continue
        assert len(crops) == 4
        half = GAP // 2
        vertical = canvas.crop((x + 160 - half, y, x + 160 + half, y + 240))
        horizontal = canvas.crop((x, y + 120 - half, x + 320, y + 120 + half))
        assert vertical.getcolors() == [(GAP * 240, base.getpixel((0, 0)))]
        assert horizontal.getcolors() == [(GAP * 320, base.getpixel((0, 0)))]
    renderer.compose(Image.new("L", source.size, 0), 1)
    assert not renderer.split.any()


def test_quadtree_splits_to_64_and_rejoins_flat_regions():
    from badapple_china.mars_quadtree import EDGE, GRID, Leaf, SIZE, partition

    assert make_parser().parse_args(["mars-color", "--quadtree"]).quadtree
    frame = np.full(SIZE[::-1], 255, np.uint8)
    assert partition(frame) == [Leaf(0, 0, GRID, 1)]
    frame[8, 8] = 0
    tiles = partition(frame)
    assert len(tiles) == 1 + 3 * 6
    assert tiles[0] == Leaf(0, 0, 1, EDGE)
    assert {tile.span for tile in tiles} == {1, 2, 4, 8, 16, 32}
    coverage = np.zeros_like(frame)
    for tile in tiles:
        x, y, r, b = tile.box
        coverage[y:b, x:r] += 1
    assert np.all(coverage == 1)
    frame[:, :SIZE[0] // 2] = 0
    assert [t.span for t in partition(frame)] == [32] * 4
    frame[:] = 0
    assert partition(frame) == [Leaf(0, 0, GRID, 0)]


def test_static_quadtree_keeps_unchanged_tiles_when_time_and_other_regions_change(mosaic):
    from badapple_china import mars_quadtree as tree

    assert make_parser().parse_args(["mars-color", "--quadtree-static"]).quadtree_static
    renderer = tree.QuadtreeMosaic(mosaic, cycle_terrain=False)
    frame = np.full(tree.SIZE[::-1], 255, np.uint8)
    frame[300:650, 453:843] = 0
    panel, leaves, sources, focus = renderer.compose(frame, 900)
    assert focus[1] == "TERRAIN SAMPLE"
    assert leaves[focus[0]].span == max(t.span for t in leaves)
    for leaf, (x, y, _) in zip(leaves, sources):
        if leaf.span == 8:
            assert np.any(np.all(renderer.solids[8][leaf.tone] == [x, y], axis=1))
    later, later_leaves, later_sources, later_focus = renderer.compose(frame, 947)
    assert (leaves, sources, focus) == (later_leaves, later_sources, later_focus)
    assert panel.tobytes() == later.tobytes()

    frame[10:40, 10:40] = 0
    changed, _, _, _ = renderer.compose(frame, 1000)
    assert np.array_equal(np.asarray(panel)[:, 640:], np.asarray(changed)[:, 640:])
    assert not np.array_equal(np.asarray(panel)[:, :640], np.asarray(changed)[:, :640])


def test_quadtree_gaps_at_every_scale():
    from badapple_china.mars_quadtree import SIZE, draw_sheet, partition

    frame = np.full(SIZE[::-1], 255, np.uint8)
    frame[0, 0] = 0
    tiles = partition(frame)
    panel = Image.new("RGB", SIZE, "white")
    sheet = np.asarray(draw_sheet(panel, tiles))
    for tile in tiles:
        x, y, r, b = tile.box
        assert np.all(sheet[y + 1:b - 1, x + 1:r - 1] == 255)
        assert np.all(sheet[[y, b - 1], x:r] == [18, 16, 17])
        assert np.all(sheet[y:b, [x, r - 1]] == [18, 16, 17])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_mars_render_local_video(tmp_path, monkeypatch, mosaic):
    source = tmp_path / "input.mp4"
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=white:s=640x480:r=30:d=0.2",
        "-vf", "drawbox=x=0:y=0:w=320:h=480:c=black:t=fill", str(source),
    ], check=True)
    monkeypatch.setattr(mars, "load_viking", lambda path: mosaic)
    result = mars.render_mars(tmp_path, source, tmp_path / "mars.mp4", tmp_path, 1, 3)
    stats = json.loads(result.with_suffix(".summary.json").read_text())
    assert stats["frames"] == 2 and stats["grid"] == 8
    assert stats["indexed_crops"] == stats["solid_crops"] + stats["edge_crops"]
    assert stats["descriptors"] == stats["solid_crops"] + 8 * stats["edge_crops"]
    assert stats["binary_match_mean"] == 100 and stats["unique_crops"] >= 64
    with Image.open(tmp_path / "frame_00001.png") as frame:
        assert frame.size == (1920, 1080)
        grid = np.asarray(frame)[28:1052, 28:1052]
        assert grid[:, :512].mean() < grid[:, 512:].mean()
        assert np.all(grid[:, :, 0] > grid[:, :, 2])
