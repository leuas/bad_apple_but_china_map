import numpy as np
from PIL import Image

from badapple_china.catalog import connect
from badapple_china.features import LUMINANCE_HIGH, LUMINANCE_LOW, build_features


def test_bimodal_filter_fixed_luminance_and_d4(tmp_path):
    data_dir = tmp_path / "data"
    tile_dir = data_dir / "tiles"
    tile_dir.mkdir(parents=True)
    images = {
        "dark.png": np.full((32, 32), 50, dtype=np.uint8),
        "muddy.png": np.full((32, 32), 120, dtype=np.uint8),
        "bright.png": np.full((32, 32), 200, dtype=np.uint8),
        "contrast.png": np.pad(
            np.full((32, 16), 60, dtype=np.uint8), ((0, 0), (0, 16)), constant_values=190
        ),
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
    db.close()

    output = data_dir / "features.npz"
    build_features(data_dir, output, augment_d4=True)
    bundle = np.load(output)
    assert int(bundle["base_tile_count"][0]) == 3
    assert bundle["features"].shape == (24, 256)
    assert set(bundle["tile_ids"].tolist()) == {1, 3, 4}
    assert np.array_equal(bundle["transforms"][:8], np.arange(8))
    assert np.allclose(bundle["contrast"], [LUMINANCE_LOW, LUMINANCE_HIGH])
    expected_dark = (50.0 - LUMINANCE_LOW) / (LUMINANCE_HIGH - LUMINANCE_LOW)
    assert np.allclose(bundle["features"][0], expected_dark)
