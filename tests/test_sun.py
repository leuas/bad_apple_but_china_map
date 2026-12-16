import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from badapple_china import sun_catalog
from badapple_china.cli import make_parser
from badapple_china.mars_quadtree import Leaf, SIZE, draw_sheet, partition
from badapple_china.sun import lookahead, measure
from badapple_china.sun_matcher import Clip, Library, SunMatcher, TURNS, WINDOW


def test_preview_defaults():
    args = make_parser().parse_args(["sun-video", "--source-video", "original.mp4"])
    assert (args.start_frame, args.end_frame, args.max_grid) == (900, 1050, 32)
    assert args.data_dir == Path("data/sun")


@pytest.mark.parametrize("turn", TURNS)
def test_inherit_is_the_exact_subrectangle_on_the_next_observation(turn):
    rgb = np.random.default_rng(3).integers(0, 256, (2, 120, 160, 3), dtype=np.uint8)
    clip = Clip(7, 12, 128, 0, turn)
    parent = Leaf(0, 0, 16, 0)
    image = Image.fromarray(rgb[1]).crop(clip.box)
    if turn >= 4:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if turn % 4:
        image = image.transpose(Image.Transpose.ROTATE_180)
    assert clip.advance().image(rgb).tobytes() == image.tobytes()
    for y in range(2):
        for x in range(2):
            child = clip.advance().child(parent, Leaf(8*x, 8*y, 8, 0))
            expected = image.crop((64*x, 48*y, 64*x+64, 48*y+48))
            assert child.image(rgb).tobytes() == expected.tobytes()


def test_grid_pair_has_identical_bounds_and_black_t_junctions():
    blank = np.zeros(SIZE[::-1], np.uint8)
    edge = blank.copy()
    edge[11, 10] = 255
    tiles = partition(blank, 32, adjacent=edge)
    assert [t.box for t in tiles] == [t.box for t in partition(edge, 32, adjacent=blank)]
    assert min(t.span for t in tiles) == 2
    assert len(partition(blank, 32, adjacent=blank)) == 1
    panel = np.asarray(draw_sheet(Image.new("RGB", SIZE, "white"), tiles, "black"))
    for tile in tiles:
        x, y, r, b = tile.box
        assert panel[y+1:b-1, x+1:r-1].min() == 255
        assert not panel[[y, b-1], x:r].any()
        assert not panel[y:b, [x, r-1]].any()


def test_motion_under_a_static_target_does_not_reset_at_window_end():
    # Tiny moving test pattern, not a substitute data source for the renderer.
    y, x = np.indices((192, 256))
    gray = np.stack([np.where(x < 128, 24, 135) + (x + y + i) % 24 - 12 for i in range(35)])
    rgb = np.repeat(gray.astype(np.uint8)[..., None], 3, axis=-1)
    lib = Library(rgb, WINDOW + 4, count=500)
    matcher = SunMatcher(lib)
    frames = [Image.new("L", SIZE)] * 3
    box = (0, 0, *SIZE)
    first = matcher.match(frames)[1][box]
    for step in range(1, WINDOW + 4):
        clip = matcher.match(frames)[1][box]
        assert clip == first.advance(step)
    assert clip.image(rgb).tobytes() != first.image(rgb).tobytes()
    white = [Image.new("L", SIZE, 255)] * 3
    assert matcher.match(white)[1][box].x != first.x


def test_lookahead_stops_at_cut_and_motion_excludes_replacements():
    frames = [Image.new("L", SIZE, value) for value in (0, 10, 20)]
    future = list(lookahead(frames))
    assert [[i.getpixel((0, 0)) for i in goals] for _, goals in future] == [[0, 10, 20], [10, 20, 20], [20]*3]
    clip = Clip(0, 0, 32, 3)
    left, right = (0, 0, 640, 480), (640, 0, 1280, 480)
    previous = {left: clip, right: clip}
    _, last = measure(frames[0], frames[0], previous, {}, None)
    metrics, _ = measure(frames[0], frames[1], {left: clip.advance(), right: clip}, previous, last)
    assert metrics["retained"] == metrics["replaced"] == 1
    assert metrics["static_pixels"] == 638 * 478
    assert metrics["static_abs_sum"] == metrics["static_pixels"] * 10


def test_moving_edge_never_produces_a_one_frame_still():
    y, x = np.indices((192, 256))
    gray = np.stack([np.where(x < 128, 24, 135) + (x + y + i) % 24 - 12 for i in range(30)])
    rgb = np.repeat(gray.astype(np.uint8)[..., None], 3, axis=-1)
    matcher = SunMatcher(Library(rgb, 4, count=500))
    blank = Image.new("L", SIZE)
    moving = blank.copy()
    moving.paste(255, (420, 50, 710, 690))
    leaves, first = matcher.match([blank, moving, blank])
    _, second = matcher.match([moving, blank, blank])
    assert len(leaves) > 1
    assert second == {box: clip.advance() for box, clip in first.items()}
    assert len(matcher.match([blank] * 3)[0]) == 1


@pytest.mark.parametrize("times", [[10, 10], [10, 47], [10, 9]])
def test_reject_catalog_time_discontinuities(tmp_path, times):
    cache = tmp_path / sun_catalog.RUN
    cache.mkdir()
    (cache / "times.json").write_text(json.dumps({"frames": times}))
    with pytest.raises(ValueError, match="cadence"):
        sun_catalog.acquire(tmp_path)


def test_cache_rejects_duplicate_rgb_even_at_distinct_times(tmp_path, monkeypatch):
    monkeypatch.setattr(sun_catalog, "WIDTH", 16)
    cache = tmp_path / sun_catalog.RUN
    cache.mkdir()
    (cache / "times.json").write_text(json.dumps({"frames": [10, 46]}))
    for t in (10, 46):
        meta = dict(name="AIA 171", date=f"1970-01-01 00:00:{t}", id=str(t))
        (cache / f"{t}.json").write_text(json.dumps(meta))
        Image.new("RGB", (16, 16)).save(cache / f"{t}.jpg")
    with pytest.raises(ValueError, match="rgb_sha256"):
        sun_catalog.acquire(tmp_path)
