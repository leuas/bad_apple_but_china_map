import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from badapple_china.catalog import connect
from badapple_china.features import build_features
from badapple_china.render import render_clip

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")


def test_render_clip_smoke(tmp_path):
    data_dir = tmp_path / "data"
    tiles = data_dir / "tiles"
    tiles.mkdir(parents=True)
    noise = np.random.default_rng(0).integers(-12, 13, size=(256, 256))
    split = np.full((256, 256), 200, dtype=np.uint8)
    split[:, :128] = 40
    images = {
        "dark.png": np.clip(40 + noise, 0, 255),
        "bright.png": np.clip(205 + noise, 0, 255),
        "edge.png": np.clip(split.astype(int) + noise, 0, 255),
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
    output = tmp_path / "clip.mp4"
    samples = tmp_path / "samples"
    render_clip(data_dir, features, geojson, source, output, samples, 0, 5)
    assert output.stat().st_size > 0
    assert len(list(samples.glob("*.png"))) == 5
    with Image.open(next(samples.glob("*.png"))) as frame:
        assert frame.size == (1920, 1080)
