import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from badapple_china.catalog import connect
from badapple_china.features import build_features
from badapple_china.matcher import MatchResult
from badapple_china.features import TARGET_HIGH, TARGET_LOW, fine_image
from badapple_china.render import TileCache, _queries, cell_metrics, cell_mse, render_clip

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")


@pytest.fixture
def render_env(tmp_path):
    data_dir = tmp_path / "data"
    tiles = data_dir / "tiles"
    tiles.mkdir(parents=True)
    noise = np.random.default_rng(0).integers(-12, 13, size=(256, 256))
    yy, xx = np.mgrid[0:256, 0:256]
    wavy = np.where(xx < 128 + 18 * np.sin(yy / 17.0), 40, 200)  # curved, so it is not a seam
    images = {
        "dark.png": np.clip(40 + noise, 0, 255),
        "bright.png": np.clip(205 + noise, 0, 255),
        "edge.png": np.clip(wavy + noise, 0, 255),
    }
    db = connect(data_dir / "catalog.sqlite3")
    for number, (name, pixels) in enumerate(images.items(), 1):
        Image.fromarray(pixels.astype(np.uint8)).save(tiles / name)
        db.execute(
            """INSERT INTO tiles (z,x,y,lon,lat,province,province_code,sample_zone,image_path,elevation_m,status)
               VALUES (11,?,?,100,30,'Test','00','test',?,1000,'downloaded')""",
            (number, number, f"tiles/{name}"),
        )
    db.commit()
    db.close()
    features = data_dir / "features.npz"
    build_features(data_dir, features, augment_d4=True)

    geojson = tmp_path / "china.geojson"
    ring = [[75, 20], [135, 20], [135, 50], [75, 50], [75, 20]]
    geojson.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"name": "Test"},
                        "geometry": {"type": "Polygon", "coordinates": [ring]},
                    }
                ],
            }
        )
    )
    source = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=1",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-shortest", "-pix_fmt", "yuv420p", str(source),
        ],
        check=True,
    )
    return data_dir, features, geojson, source


def test_render_clip_smoke(tmp_path, render_env):
    data_dir, features, geojson, source = render_env
    output = tmp_path / "clip.mp4"
    samples = tmp_path / "samples"
    render_clip(data_dir, features, geojson, source, output, samples, 0, 5)
    assert output.stat().st_size > 0
    summary = json.loads(output.with_suffix(".summary.json").read_text())
    assert summary["frames"] == 5
    assert summary["binary_match_min"] <= summary["binary_match_median"] <= summary["binary_match_max"]
    assert 0 <= summary["provinces_hit"] <= 34 and summary["file_size_bytes"] == output.stat().st_size
    assert summary["render_seconds"] > 0 and summary["km_travelled"] >= 0
    assert len(list(samples.glob("*.png"))) == 5
    with Image.open(next(samples.glob("*.png"))) as frame:
        assert frame.size == (1920, 1080)
    assert summary["grid"] == 4
    assert summary["raw_mse_255"] >= 0
    assert set(summary["by_cell_type"]["edge"]) >= {"binary_match", "raw_mae_255", "raw_mse_255"}


def test_render_clip_8x8_light_smoke(tmp_path, render_env):
    data_dir, features, geojson, source = render_env
    output = tmp_path / "clip8.mp4"
    samples = tmp_path / "samples8"
    render_clip(data_dir, features, geojson, source, output, samples, 0, 4, grid=8, light=True)
    summary = json.loads(output.with_suffix(".summary.json").read_text())
    assert summary["grid"] == 8 and summary["frames"] == 4
    assert sum(kind["cells"] for kind in summary["by_cell_type"].values()) == 4 * 64
    assert len(list(samples.glob("*.png"))) == 4
    with Image.open(next(samples.glob("*.png"))) as frame:
        assert frame.size == (1920, 1080)


def test_render_clip_8x8_max_accuracy_smoke(tmp_path, render_env):
    data_dir, features, geojson, source = render_env
    output = tmp_path / "accurate8.mp4"
    render_clip(data_dir, features, geojson, source, output, tmp_path / "s8", 0, 3, grid=8, max_accuracy=True)
    summary = json.loads(output.with_suffix(".summary.json").read_text())
    assert summary["max_accuracy"] and summary["solid_hold"] == 0 and summary["bright_tiles"] == 0
    pure = tmp_path / "pure8.mp4"
    render_clip(data_dir, features, geojson, source, pure, tmp_path / "sp", 0, 3, grid=8, max_accuracy=True, pure_best=True)
    assert json.loads(pure.with_suffix(".summary.json").read_text())["pure_best"]


def test_presets_are_alternatives(tmp_path, render_env):
    data_dir, features, geojson, source = render_env
    with pytest.raises(ValueError):
        render_clip(data_dir, features, geojson, source, tmp_path / "x.mp4", tmp_path / "s", 0, 2, grid=8, light=True, max_accuracy=True)


def test_render_rejects_a_grid_that_does_not_tile_the_panel(tmp_path, render_env):
    data_dir, features, geojson, source = render_env
    with pytest.raises(ValueError):
        render_clip(data_dir, features, geojson, source, tmp_path / "x.mp4", tmp_path / "s", 0, 2, grid=7)


def test_cell_metrics_use_one_fixed_threshold():
    target = np.zeros((16, 256), dtype=np.float32)
    target[8:] = 1.0  # eight dark cells, eight bright cells
    matched = target.copy()
    matched[0, :64] = 0.6  # 25% of one dark cell crosses T=128 (0.6*255=153)
    matched[8, :] = 0.4  # a bright cell stays below T=128 everywhere
    edge = np.zeros(16, dtype=bool)
    edge[15] = True
    result = MatchResult(
        np.zeros(16, dtype=np.int64), 0.0, target.reshape(4, 4, 16, 16), matched.reshape(4, 4, 16, 16), edge,
        np.zeros(16, dtype=np.float32), np.zeros(16, dtype=np.bool_), np.zeros((16, 2), dtype=np.int8),
    )
    binary, raw_mae, types = cell_metrics(result, 128.0)
    assert np.isclose(binary[0], 0.75)
    assert np.isclose(binary[8], 0.0)
    assert np.isclose(raw_mae[0], 0.25 * 0.6 * 255.0)
    assert np.isclose(raw_mae[8], 0.6 * 255.0)
    assert types[0] == 0 and types[8] == 1 and types[15] == 2
    assert binary[3] == 1.0 and raw_mae[3] == 0.0


def test_tiles_are_displayed_as_raw_pixels(tmp_path):
    """Only crop/resize/rotate/transpose: pixel-for-pixel the decoded JPEG, never a colour grade."""
    rng = np.random.default_rng(7)
    pixels = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    path = tmp_path / "tiles" / "raw.jpg"
    path.parent.mkdir()
    Image.fromarray(pixels).save(path, quality=90)
    connect(tmp_path / "catalog.sqlite3").close()
    decoded = Image.open(path).convert("RGB")
    reference = np.asarray(decoded)
    cache = TileCache(tmp_path)
    assert np.array_equal(np.asarray(cache.get("tiles/raw.jpg")), reference)  # identity is exact
    for transform in range(8):  # the D4 variants are pure permutations of the same pixels
        shown = np.asarray(cache.get("tiles/raw.jpg", transform)).reshape(-1, 3)
        assert np.array_equal(np.sort(shown, axis=0), np.sort(reference.reshape(-1, 3), axis=0))
    cropped = cache.get("tiles/raw.jpg", 0, crop=5)
    expected = decoded.crop((48, 48, 208, 208)).resize((256, 256), Image.Resampling.LANCZOS)
    assert np.array_equal(np.asarray(cropped), np.asarray(expected))
    rotated = cache.get("tiles/raw.jpg", 0, crop=0, angle=15.0)
    window = fine_image(decoded, 0, 15.0).resize((256, 256), Image.Resampling.LANCZOS)
    assert np.array_equal(np.asarray(rotated), np.asarray(window))
    slid = cache.get("tiles/raw.jpg", 0, crop=0, angle=15.0, shift=(2, -2))
    slid_window = fine_image(decoded, 0, 15.0, (2, -2)).resize((256, 256), Image.Resampling.LANCZOS)
    assert np.array_equal(np.asarray(slid), np.asarray(slid_window))
    assert not np.array_equal(np.asarray(slid), np.asarray(rotated))


def test_targets_map_silhouette_to_realistic_luminance():
    black = Image.new("RGB", (640, 480), (0, 0, 0))
    white = Image.new("RGB", (640, 480), (255, 255, 255))
    coarse, fine = _queries(black)
    assert coarse.shape == (16, 256) and fine.shape == (16, 1024)
    assert np.allclose(coarse, TARGET_LOW / 255.0) and np.allclose(fine, TARGET_LOW / 255.0)
    coarse, fine = _queries(white)
    assert np.allclose(coarse, TARGET_HIGH / 255.0, atol=1e-4)


def test_queries_scale_with_the_grid():
    frame = Image.new("RGB", (640, 480), (255, 255, 255))
    for grid in (4, 8):
        coarse, fine = _queries(frame, grid)
        assert coarse.shape == (grid * grid, 256) and fine.shape == (grid * grid, 1024)
    assert np.array_equal(_queries(frame)[0], _queries(frame, 4)[0])  # 4x4 is the default
    left_half = Image.new("RGB", (640, 480), (0, 0, 0))
    left_half.paste((255, 255, 255), (320, 0, 640, 480))
    coarse, _ = _queries(left_half, 8)
    cells = coarse.reshape(8, 8, 256)
    assert np.all(cells[:, :3] < TARGET_LOW / 255.0 + 0.02) and np.all(cells[:, 5:] > TARGET_HIGH / 255.0 - 0.02)


def test_tile_cache_resizes_to_the_cell_size(tmp_path):
    pixels = np.random.default_rng(1).integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    path = tmp_path / "tiles" / "t.jpg"
    path.parent.mkdir()
    Image.fromarray(pixels).save(path, quality=90)
    connect(tmp_path / "catalog.sqlite3").close()
    assert TileCache(tmp_path, tile_px=128).get("tiles/t.jpg").size == (128, 128)
    assert TileCache(tmp_path).get("tiles/t.jpg").size == (256, 256)


def test_cell_mse_is_squared_raw_pixel_error():
    target = np.zeros((16, 256), dtype=np.float32)
    matched = target.copy()
    matched[0] = 10.0 / 255.0
    matched[1, :128] = 20.0 / 255.0
    result = MatchResult(
        np.zeros(16, dtype=np.int64), 0.0, target.reshape(4, 4, 16, 16), matched.reshape(4, 4, 16, 16),
        np.zeros(16, dtype=bool), np.zeros(16, dtype=np.float32), np.zeros(16, dtype=bool), np.zeros((16, 2), dtype=np.int8),
    )
    mse = cell_mse(result)
    assert np.isclose(mse[0], 100.0) and np.isclose(mse[1], 200.0) and np.all(mse[2:] == 0)
