import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from badapple_china.cli import make_parser
from badapple_china.ocean import mosaic, timeline, trace
from badapple_china.ocean_continuity import (
    Option, crossings, join_cost, motion_deviation, neighbours, optimize, paired_edges, palette,
    seam_weights, warm,
)
from badapple_china.ocean_detail import camera_path, detail_weights, follow, intervals
from badapple_china.ocean_match import (
    HORIZON, MIN_SHOT, TICK, Segment, Shot, best_path, boundaries, master_grid, motion,
    select_masters, shortlist,
)
from badapple_china.ocean_sources import SOURCES, TOP, WALL
from badapple_china.ocean_time import (
    Take, events, intervals as edit_intervals, moving_foam, select, stable_takes, sustained_motion, take_cost,
)
from badapple_china.ocean_motion import HandReview, camera_beam, motion_error, refine_pan, shortlist as motion_shortlist, trajectory
from badapple_china.ocean_shapes import (
    KINDS, balanced_forks, dominant, geometry, inspect_row, mine, shape_search, usable,
)


def test_preview_cli():
    args = make_parser().parse_args(["ocean-video"])
    assert args.data_dir.as_posix() == "data/ocean"
    assert args.baseline_dir is None
    assert not args.wall_only
    assert not args.detail and make_parser().parse_args(["ocean-video", "--detail"]).detail
    assert make_parser().parse_args(["ocean-video", "--shapes"]).shapes
    assert make_parser().parse_args(["ocean-video", "--motion"]).motion
    assert make_parser().parse_args(["ocean-video", "--adaptive-time"]).adaptive_time
    assert make_parser().parse_args(["ocean-video", "--continuity"]).continuity
    assert make_parser().parse_args(["ocean-shapes", "--kind", "fork"]).kind == "fork"
    assert make_parser().parse_args(["ocean-shapes", "--row", "0"]).row == 0
    with pytest.raises(SystemExit):
        make_parser().parse_args(["ocean-video", "--detail", "--shapes"])
    with pytest.raises(SystemExit):
        make_parser().parse_args(["ocean-video", "--motion", "--shapes"])
    with pytest.raises(SystemExit):
        make_parser().parse_args(["ocean-video", "--adaptive-time", "--motion"])
    with pytest.raises(SystemExit):
        make_parser().parse_args(["ocean-video", "--adaptive-time", "--continuity"])


def test_continuity_has_112_shared_boundaries_and_no_row_wrap():
    assert set(neighbours(7)) == {(6, 3), (15, 2)}
    assert set(neighbours(56)) == {(48, 0), (57, 1)}
    assert sum(len(list(neighbours(i))) for i in range(64)) == 224
    for cell in range(64):
        for other, side in neighbours(cell):
            assert (cell, (side+2) % 4) in set(neighbours(other))


def test_matching_crossing_requires_both_tiles_not_a_white_fill():
    target = np.zeros((1, 64, 24, 32), np.uint8)
    target[:, 3, -1, 10:13] = 255
    target[:, 11, 0, 9:12] = 255
    weights = seam_weights(target, np.ones_like(target, np.float32))
    for cell, row in [(3, -1), (11, 0)]:
        assert weights[0, cell, row, 10] > weights[0, cell, row, 9]
        assert weights[0, cell, row, 11] > weights[0, cell, row, 12]
    assert weights[0, 3, 15, 15] == 1
    left = np.zeros((1, 32, 3), np.float32)
    right = left.copy()
    left[:, 10:13, 0] = 213
    right[:, 9:12, 0] = 213
    wanted = target[:, 3, -1] >= 128, target[:, 11, 0] >= 128
    assert join_cost(left, right, *wanted) == pytest.approx(0)
    assert join_cost(left*0, right, *wanted) > 0
    assert join_cost(np.full_like(left, 213), right, *wanted) > 0


def test_continuity_measures_visible_pixels_excluding_gutters():
    tiles = np.zeros((64, 120, 160, 3), np.uint8)
    tiles[3, -4:-1, 25:35] = 200
    tiles[11, 1:4, 25:35] = 200
    image = np.asarray(mosaic(tiles))
    vertical, horizontal = paired_edges(image)
    assert vertical[0].shape == (8, 7, 118, 3)
    assert horizontal[0].shape == (7, 8, 158, 3)
    assert not vertical[0].any() and not vertical[1].any()
    a, b = horizontal
    hit, expected, found, jump, _ = crossings(a[..., :1], b[..., :1], a, b)
    assert (hit, expected, found, jump) == (10, 10, 10, 0)
    assert crossings(a[..., :1], b[..., :1], a, b*0)[0] == 0


def test_continuity_prefers_cool_water_and_keeps_the_input_unmodified():
    blue = np.array([[[12, 31, 47]]], np.uint8)
    brown = blue[..., ::-1].copy()+20
    original = brown.copy()
    assert not warm(blue).any() and warm(brown).all()
    assert palette(blue, np.array([[False]])) < palette(brown, np.array([[False]]))
    np.testing.assert_array_equal(brown, original)
    truth = np.zeros((3, 24, 32), bool)
    truth[1, 4:19, 6:10] = True
    assert motion_deviation(truth, truth) == 0
    assert motion_deviation(np.roll(truth, 5, axis=2), truth) > 0
    assert motion_deviation(np.zeros_like(truth), truth) > 0


def test_continuity_keeps_baseline_when_a_cheaper_crop_is_taken_or_loses_detail():
    edges = tuple(np.zeros((150, width, 3), np.float32) for width in (32, 24, 32, 24))

    def option(i, kind, price, mismatch=0.):
        shot = Shot(0, 10, i*4, 0, 160, 120)
        return Option(shot, kind, 0., mismatch, 1., 0., price, 0., edges)

    choices = {(i, 0, 150): [option(i, "baseline", .2)] for i in range(64)}
    choices[0, 0, 150] += [option(1, "offset", 0.), option(80, "cool", 0., .2)]
    choices[2, 0, 150].append(option(81, "cool", .1))
    plan, edits = optimize(choices, np.zeros((150, 64, 24, 32), np.uint8))
    assert [(e["cell"], e["kind"]) for e in edits] == [(2, "cool")]
    assert all(row[0][0].x == 0 and row[2][0].x == 324 for row in plan)


def test_timing_only_unlocks_cuts_for_brief_moving_details():
    ref = np.zeros((30, 24, 32), np.uint8)
    priority = np.full_like(ref, 2, dtype=np.float32)
    assert not list(events(ref, priority))
    assert not list(events(255-ref, priority))
    ref[:, :, 2:10] = 255
    assert not list(events(ref, priority))
    ref[:] = 0
    ref[4:8, :, 2:10] = 255
    ref[16:22, :, 15:18] = 255
    crossings = list(events(ref, priority))
    assert crossings == [(4, 8, True), (16, 22, False)]
    choices = list(edit_intervals(0, 30, crossings))
    assert (4, 8, "fast") in choices and (16, 22, "fine") in choices
    assert all(b-a >= (6 if kind == "fine" else 3) for a, b, kind in choices)
    assert not list(edit_intervals(0, 30, []))
    assert not list(events(ref, np.ones_like(priority)))


def test_adaptive_timing_charges_for_cuts_and_never_jumps_within_a_film():
    baseline = Shot(0, 0, 0, 0, 160, 120)
    wave = Shot(1, 0, 0, 0, 160, 120)
    options = {0: [Take(0, 15, baseline, "baseline", .5), Take(0, 6, baseline, "hold")],
               6: [Take(6, 9, baseline, "fast"), Take(6, 9, wave, "fast", .1)],
               9: [Take(9, 15, baseline, "hold")]}
    assert len(select(options, 15)) == 1
    options[0][0] = Take(0, 15, baseline, "baseline", 3)
    assert [t.shot.source for t in select(options, 15)] == [0, 1, 0]
    del options[9]
    assert len(select(options, 15)) == 1


def test_timing_does_not_reward_splitting_the_same_pixels():
    pixels = np.random.default_rng(1).integers(256, size=(12, 24, 32), dtype=np.uint8)
    target = np.zeros_like(pixels)
    target[4:9, :, 3:8] = 255
    w = np.ones_like(pixels, np.float32)
    assert take_cost(pixels, target, w) == pytest.approx(
        take_cost(pixels[:4], target[:4], w[:4]) + take_cost(pixels[4:], target[4:], w[4:]))


def test_foam_filter_does_not_confuse_a_pan_with_a_moving_wave():
    frames = np.full((16, 48, 96), 30, np.uint8)
    frames[:, 8:20, 12:22] = 200
    shot = Shot(0, 5, 0, 0, 128, 96, dx=4)
    assert not moving_foam(shot, frames, 2)
    frames[8:, 8:20, 12:22] = 30
    assert moving_foam(shot, frames, 2)


def test_one_active_pose_does_not_validate_a_static_take():
    frames = np.full((20, 48, 96), 30, np.uint8)
    frames[:, 8:20, 12:22] = 200
    frames[1, 8:20, 12:22] = 30
    shot = Shot(0, 5, 0, 0, 128, 96)
    ref = np.full((6, 24, 32), 50, np.uint8)
    assert moving_foam(shot, frames, 0)
    assert not sustained_motion(shot, frames, ref)
    frames[2:6, 8:20, 12:22] = 30
    assert sustained_motion(shot, frames, ref)


@pytest.mark.parametrize("value, minimum", [(0., 60), (1., 30)])
def test_stable_run_extends_locked_take_only_when_source_is_long_enough(value, minimum):
    rows = [{"cells": [dict(id=str(i//40), frame=i, rect=[0, 0, 160, 120],
                            ccw=0, mirror=False)]} for i in range(80)]
    ids = {"0": 0, "1": 1}
    fill = np.full(80, value)
    cuts = [0, 40, 80]
    records = [{"frames": 80}, {"frames": 80}]
    takes = list(stable_takes(rows, 0, fill, cuts, records, ids))
    assert takes and all(t.kind == "stable" and (t.start, t.stop) == (0, 80) for t in takes)
    assert not list(stable_takes(rows, 0, fill, cuts, [{"frames": 40}]*2, ids))
    fill[minimum-1:] = .5
    assert not list(stable_takes(rows, 0, fill, cuts, records, ids))


def test_motion_distinguishes_direction_at_identical_centre_pose():
    sequence = np.zeros((9, 24, 32), np.uint8)
    for t, image in enumerate(sequence):
        image[4:20, 2*t+3:2*t+7] = 220
    forward = trajectory(sequence)
    backward = trajectory(sequence[::-1])
    assert np.array_equal(sequence[4], sequence[::-1][4])
    assert not any(motion_error(forward, forward).values())
    assert motion_error(forward, backward)["tips"] > .3
    assert motion_error(forward, (forward[0][:, ::-1], *forward[1:]))["tips"] == 0
    sequence[4] = 0
    assert motion_error(forward, trajectory(sequence))["presence"] == pytest.approx(1/9)


def test_native_ranking_prefers_real_motion_over_an_identical_static_pose():
    moving = np.zeros((12, 24, 32), np.uint8)
    for t, frame in enumerate(moving):
        frame[2:22, 3+t:8+t] = 220
    still = np.broadcast_to(moving[4], moving.shape)
    ref = moving[TICK[:12]]
    key = (4, 25)
    seeds = {key: [(i, Shot(i, 4, 0, 0, 128, 96)) for i in range(2)]}
    ranked = motion_shortlist(seeds, key, 20, ref, [still, moving], set(), False)
    assert [row[1] for row in ranked] == [1, 0]
    assert ranked[0][-1] == 0 and ranked[1][-1] > 0
    assert ranked[0][2].first == 0 and ranked[0][3] == 5
    assert not motion_shortlist(seeds, key, 20, ref, [still, moving], {0, 1}, False)


def test_motion_tracks_width_rotation_and_new_branch():
    still = np.zeros((6, 24, 32), np.uint8)
    still[:, 2:22, 14:17] = 255
    changed = still.copy()
    changed[1, 2:22, 12:19] = 255
    changed[2] = 0
    changed[2, 10:13, 4:24] = 255
    changed[3, 10:13, 15:29] = 255
    errors = motion_error(trajectory(still), trajectory(changed))
    assert errors["axis_and_extent"] > 0
    assert errors["junctions"] > 0


def test_camera_beam_limits_velocity_and_acceleration():
    costs = np.ones((17, 15, 32), np.float32)
    x = np.array([3, 4, 6, 9, 12, 15, 18, 20, 21, 21, 20, 18, 15, 12, 9, 6, 3])
    costs[np.arange(len(x)), 5, x] = 0
    costs[8, 14, 0] = -.2  # A single impossible teleport must not win.
    path = camera_beam(costs, 3)
    np.testing.assert_array_equal(path[:, 0], x)
    assert (path[:, 1] == 5).all()
    assert np.abs(np.diff(path, axis=0)).max() <= 3
    assert np.abs(np.diff(path, n=2, axis=0)).max() <= 1


def test_retrack_keeps_scale_and_clock_while_following_a_moving_stripe():
    stream = np.zeros((12, 72, 96), np.uint8)
    stream[:, 18:36, 45:50] = 220
    shot = Shot(0, 0, 128, 64, 128, 96, positions=((128, 64),)*12)
    target = np.stack([stream[0, 16:40, x:x+32] for x in [30, 31, 32, 33, 34, 35, 36, 35, 34, 33, 32, 31]])
    result = refine_pan(shot, stream, 64, target, np.ones_like(target, np.float32), trajectory(target), 4)
    assert result is not None
    assert (result.first, result.source, result.width, result.height) == (0, 0, 128, 96)
    assert all(result.at(j)[0] == shot.at(j)[0] for j in range(len(target)))
    assert min(y for x, y in result.positions) >= 64
    assert result.positions[6][0] > result.positions[0][0]
    assert result.positions[6][0] > result.positions[-1][0]


def test_hand_review_does_not_invent_motion_across_missing_foam(tmp_path):
    from PIL import Image

    review = HandReview()
    for t in range(5):
        images = []
        for i, dx in enumerate([4, 6, 4]):
            pixels = np.zeros((960, 1280), np.uint8)
            if not (i == 1 and t == 2):
                pixels[390:450, 340+t*dx:352+t*dx] = 255
            images.append(Image.fromarray(255-pixels if not i else pixels))
        review.add(1026+t, images)
    review.save(tmp_path)
    result = json.loads((tmp_path/"hand_motion.json").read_text())
    assert result["valid_pairs"] == 2
    assert result["v4"] == {"missing_frames": 1, "displacement_mae_px": 2}
    assert result["v5"] == {"missing_frames": 0, "displacement_mae_px": 0}


def test_geometry_distinguishes_spines_tapers_and_junctions():
    masks = np.zeros((6, 24, 32), np.uint8)
    cv2.line(masks[0], (3, 10), (28, 10), 1, 3)
    for tip in [(6, 2), (26, 2), (16, 22)]:
        cv2.line(masks[1], (16, 12), tip, 1, 2)
    cv2.fillConvexPoly(masks[2], np.array([[2, 12], [26, 7], [26, 17]], np.int32), 1)
    cv2.ellipse(masks[3], (16, 16), (12, 11), 0, 180, 360, 1, 2)
    masks[4, 1:23, 15] = 1
    masks[5, 3:21, 4:27] = 1
    shape, spine, ends, forks = geometry(masks)
    for i, kind in enumerate(("ribbon", "fork", "tip", "arc", "filament")):
        assert shape[i]["tags"] & (1 << KINDS.index(kind))
    assert shape[0]["tags"] & (1 << KINDS.index("isolated"))
    assert not shape[5]["tags"]
    assert shape[0]["length"] > shape[0]["width"] * 4
    assert shape[0]["angle"] == pytest.approx(0, abs=.05)
    assert shape[1]["ends"] == 3 and shape[1]["branches"] == 1
    bank = dict(shape=shape, endpoints=np.packbits(ends, axis=2), junctions=np.packbits(forks, axis=2))
    assert balanced_forks(bank).tolist() == [1]
    assert not np.any(spine & (1-masks))
    assert dominant(np.zeros((24, 32), np.uint8)) is None


def test_shape_mining_rejects_stills_and_retrieves_mirrored_crop():
    frames = np.full((18, 108, 144), 30, np.uint8)
    frames[:, 40:61, 43:47] = 191
    rgb = np.full((18, 36, 48, 3), 180, np.uint8)
    assert not list(mine(frames, 0, 0, rgb))
    frames[11:, :, :] += 20
    chunks = list(mine(frames, 0, 64, rgb))
    bank = {k: np.concatenate([part[k] for part in chunks]) for k in chunks[0]}
    assert np.all(bank["anchor"][:, 3] >= 64)
    assert np.all(bank["persistence"] == 1)
    query = bank["gray"][0, :, ::-1]
    hits = shape_search(bank, {0: query, 1: np.zeros_like(query)}, limit=3)
    assert 1 not in hits
    idx, shot = hits[0][0]
    assert shot.first == bank["anchor"][idx, 1]
    np.testing.assert_array_equal(shot.extract(frames[shot.first], 0, divisor=4, size=(32, 24)), query)
    bank["foam_rgb"][:] = [193, 149, 100]
    assert not usable(bank).any()
    assert not shape_search(bank, {0: query})


def test_shape_inspector_preserves_source_order(tmp_path, monkeypatch):
    from PIL import Image
    from badapple_china import ocean_shapes

    frames = np.full((18, 108, 144), 30, np.uint8)
    frames[:, 40:61, 43:47] = 191
    frames[11:] += 20
    rgb = np.full((18, 36, 48, 3), 180, np.uint8)
    bank = next(mine(frames, 0, 0, rgb))
    bank["source_ids"] = ["test"]
    monkeypatch.setattr(ocean_shapes, "read_video", lambda path: (
        np.full((432, 576, 3), t*10, np.uint8) for t in range(18)))
    inspect_row(tmp_path, tmp_path, bank, 0)
    row = json.loads((tmp_path / "shape_0.json").read_text())
    assert (row["first"], row["frame"], row["last"]) == (0, 8, 16)
    with Image.open(tmp_path / "shape_0.png") as clip:
        assert clip.n_frames == 17
        for i in range(17):
            clip.seek(i)
            assert clip.getpixel((160, 120)) == (10*i,)*3
    with pytest.raises(ValueError):
        inspect_row(tmp_path, tmp_path, bank, -1)


def test_shape_catalogue_frame_provenance():
    path = Path("data/ocean/foam_shapes.npz")
    if not path.exists():
        pytest.skip("requires ocean-shapes")
    with np.load(path) as bank:
        assert bank["kinds"].tolist() == list(KINDS)
        assert bank["hashes"].tolist() == [digest for _, _, digest in SOURCES]
        assert len(np.unique(bank["anchor"], axis=0)) == len(bank["anchor"])
        s, t, x, y, w, h, turn = bank["anchor"].T
        assert np.all(np.where(turn, w*4 == h*3, w*3 == h*4))
        assert np.all((turn == 0) | (turn == 1))
        assert np.all(x >= 0) and np.all(t >= 8)
        for i, key in enumerate(bank["source_ids"]):
            cap = cv2.VideoCapture(f"data/ocean/{key}.mp4")
            selected = s == i
            assert np.all(y[selected] >= TOP.get(key, 0))
            assert np.all((x+w)[selected] <= cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            assert np.all((y+h)[selected] <= cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            assert np.all(t[selected]+8 < cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()


def test_reviewed_catalog_and_wall():
    ids = [slug.split("-")[-1] for _, slug, _ in SOURCES]
    assert len(set(ids)) == len(ids) >= 30
    assert len(set(WALL)) == len(WALL) == 16
    assert set(WALL) | set(TOP) <= set(ids)
    assert all(len(bytes.fromhex(h)) == 32 for _, _, h in SOURCES)


def test_master_takes_prefer_diversity_without_forcing_poor_choices():
    entries = [(cost, Shot(source, t, 0, 0, 256, 192))
               for source, cost in enumerate((0, 1, 1000)) for t in range(64)]
    shots = select_masters(entries)
    assert len(set(shots)) == 64
    assert {s.source for s in shots} == {0, 1}
    assert len(select_masters(entries[:64])) == 64


@pytest.mark.parametrize("shape", [(270, 480), (480, 270)])
def test_last_master_crop_fits_both_sensor_orientations(shape):
    proxy = np.zeros(shape, np.uint8)
    rows, cols = master_grid(proxy).shape[:2]
    shot = Shot(0, 0, (cols-1)*128, (rows-1)*128, 256, 192)
    assert shot.extract(proxy, 0, divisor=4).shape == (120, 160)
    assert shot.extract(np.zeros(tuple(i*4 for i in shape), np.uint8), 0).shape == (120, 160)


def test_long_tracks_stay_in_reviewed_part_of_image():
    stream = np.zeros((TICK[HORIZON-1]+1, 270, 480), np.uint8)
    shot = Shot(0, 0, 576, 384, 192, 144)
    tracks = shortlist([stream], [shot], np.zeros((HORIZON, 24, 32), np.uint8),
                       [MIN_SHOT, HORIZON], [{"top": 384}])
    assert tracks[shot] == HORIZON
    for candidate, duration in tracks.items():
        for age in range(duration):
            frame, x, y = candidate.at(age)
            assert 0 <= frame < len(stream)
            assert 384 <= y <= 1080-candidate.height and 0 <= x <= 1920-candidate.width


def test_strict_grid_has_only_internal_two_pixel_gutters():
    tiles = np.broadcast_to(np.arange(1, 65, dtype=np.uint8)[:, None, None, None], (64, 120, 160, 3))
    result = np.asarray(mosaic(tiles))
    assert result.shape == (960, 1280, 3)
    y, x = np.indices(result.shape[:2])
    expected = y//120*8 + x//160 + 1
    expected[((x+1) % 160 < 2) & (x > 0) & (x < 1279)] = 0
    expected[((y+1) % 120 < 2) & (y > 0) & (y < 959)] = 0
    np.testing.assert_array_equal(result[:, :, 0], expected)


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("mirror", [False, True])
def test_single_crop_rotation_and_continuous_translation(turn, mirror):
    frame = np.random.default_rng(1).integers(256, size=(240, 320, 3), dtype=np.uint8)
    w, h = (120, 160) if turn % 2 else (160, 120)
    shot = Shot(0, 100, 20, 30, w, h, turn, mirror, 2, -1)
    assert shot.at(5) == (104, 30, 25)
    expected = np.rot90(frame[25:25+h, 30:30+w], turn)
    np.testing.assert_array_equal(shot.extract(frame, 5), expected[:, ::-1] if mirror else expected)
    with pytest.raises(ValueError):
        shot.extract(frame, 40)


def test_flow_follows_advancing_edge():
    left = np.zeros((1, 24, 32), np.uint8)
    left[:, :, :10] = 255
    right = left.copy()
    right[:, :, 10] = 255
    flow, _ = motion(left, right)
    assert flow[0, 0] > 0 and flow[0, 1] == 0


def test_staggered_shots_and_global_cut_cost(tmp_path):
    for cell in range(64):
        times = boundaries(cell)
        assert times[0] == 0 and times[-1] == 150 and min(np.diff(times)) >= 5
        assert times[1] >= MIN_SHOT and times[-2] <= 150 - MIN_SHOT
        if cell % 8:
            assert not set(times[1:-1]).intersection(boundaries(cell-1))

    def take(source, n, cost):
        return Segment(Shot(source, 10, 0, 0, 160, 120), n, cost, np.zeros((n, 5)))

    # The cheapest two 75-frame shots would jump to another position in
    # the same clip. The other cut costs more than the complete take.
    options = {0: [take(0, 75, 0), take(1, 150, .6)], 75: [take(0, 75, 0), take(1, 75, .3)]}
    assert best_path(options)[0].length == 150
    options[0].pop()
    path = best_path(options)
    assert [s.shot.source for s in path] == [0, 1]
    file = tmp_path / "trace.json"
    trace(timeline([path]*64), [0]*150, [{"id": "a"}, {"id": "b"}], list(range(150)), file)
    rows = json.loads(file.read_text())
    assert len(rows) == 150 and all(len(r["cells"]) == 64 for r in rows)
    assert rows[44]["original"] == 944
    assert rows[75]["cells"][0]["age"] == 0
    assert rows[75]["cells"][0]["id"] == "b"


def test_detail_priority_includes_thin_strokes_and_gaps_across_cells():
    image = np.full((384, 512, 3), 255, np.uint8)
    image[120:280, 125:135] = 0
    image[80:300, 220:475] = 0
    image[80:220, 295:304] = 255
    cells = detail_weights([image])
    weight = cells.reshape(8, 8, 24, 32).transpose(0, 2, 1, 3).reshape(192, 256)
    assert weight[80, 63] > 3 and weight[80, 65] > 3 and weight[80, 150] > 3
    assert weight[80, 130] == weight[0, 0] == 1


def test_camera_speed_and_acceleration_on_reversal():
    cost = np.ones((25, 30, 30), np.float32)
    cost[np.arange(25), 11, 27-2*np.abs(np.arange(25)-12)] = 0
    xy = camera_path(cost, 2)
    assert xy[12, 0] > xy[0, 0]+12 and xy[12, 0] > xy[-1, 0]+12
    assert np.abs(np.diff(xy, axis=0)).max() <= 2.001
    assert np.abs(np.diff(xy, n=2, axis=0)).max() <= 2/3+.001


def test_detail_refinement_preserves_sensor_bounds_and_original_option():
    rows = [{"cells": [{"age": i}]} for i in range(150)]
    strength = np.zeros(150)
    strength[51:61] = 1
    windows = list(intervals(rows, 0, strength))
    assert (0, 150) in windows and all(b-a >= MIN_SHOT for a, b in windows)
    target = np.zeros((12, 24, 32), np.uint8)
    target[:, :, 10:15] = 255
    stream = np.zeros((12, 270, 480), np.uint8)
    stream[:, :, 435:443] = 220
    seed = Shot(0, 0, 1776, 888, 144, 192, 1, True)
    shot = follow(seed, stream, 384, target, np.ones_like(target, np.float32), True)
    for t in range(12):
        _, x, y = shot.at(t)
        assert 0 <= x <= 1776 and 384 <= y <= 888
        assert shot.extract(stream[t], t, 4).shape == (120, 160)


@pytest.mark.parametrize("version", ["v2", "v3", "v4", "v5", "v6", "v7"])
def test_local_render_replays_from_native_frames(version):
    """Optional end-to-end check, independent of the renderer's Shot and mosaic."""
    output = Path(f"output/ocean_{version}")
    if not (output / "report.json").exists():
        pytest.skip("requires locally rendered ocean-video")
    sources = {r["id"]: r for r in json.loads((output / "sources.json").read_text())["sources"]}
    report = json.loads((output / "report.json").read_text())
    requests = defaultdict(lambda: defaultdict(list))
    expected = {}
    sample = {"v2": 944, "v6": 1041, "v7": 1041}.get(version, 1037)
    for name in (("b1", "b2", "b1_fixed") if version == "v2" else ("b1",)):
        rows = json.loads((output / f"{name}_tracks.json").read_text())
        assert [r["original"] for r in rows] == list(range(900, 1050))
        if version in ("v4", "v5", "v7"):
            if version == "v7":
                before = json.loads(Path("output/ocean_v6/b1_tracks.json").read_text())
                changes = json.loads((output / "continuity_edits.json").read_text())
                assert [row["pts"] for row in rows] == [row["pts"] for row in before]
            elif version == "v5":
                before = json.loads(Path("output/ocean_v4/b1_tracks.json").read_text())
                changes = json.loads((output / "motion_matches.json").read_text())
                for hit in changes:
                    assert hit["after"]["cost"] < hit["before"]["cost"]
                    assert hit["after"]["motion"] < hit["before"]["motion"]
                    assert hit["after"]["iou"] >= hit["before"]["iou"]
                    if hit["method"] == "retrack":
                        for t in range(hit["start"]-900, hit["stop"]-900):
                            old = before[t]["cells"][hit["cell"]]
                            new = rows[t]["cells"][hit["cell"]]
                            assert all(old[k] == new[k] for k in ("id", "frame", "ccw", "mirror"))
                            assert old["rect"][2:] == new["rect"][2:]
            else:
                before = json.loads(Path("output/ocean_v3/b1_tracks.json").read_text())
                changes = json.loads((output / "shape_matches.json").read_text())
                assert all(hit["cost"] < hit["original_cost"] for hit in changes)
            replaced = {(f, hit["cell"]) for hit in changes for f in range(hit["start"], hit["stop"])}
            for old, new in zip(before, rows, strict=True):
                for i, (a, b) in enumerate(zip(old["cells"], new["cells"], strict=True)):
                    assert a["age"] == b["age"]
                    if (new["original"], i) not in replaced:
                        assert a == b
        durations = []
        for i in range(64):
            cuts = [t for t, row in enumerate(rows) if row["cells"][i]["age"] == 0]
            assert cuts[0] == 0
            durations.extend(np.diff([*cuts, len(rows)]))
        if version == "v7":
            assert min(durations) >= 3
        elif version == "v6":
            timing = json.loads((output / "timing.json").read_text())
            assert min(durations) >= 3
            assert report[name]["max_simultaneous_cuts"] <= 5
            assert len(timing) == len(durations)
            for take in timing:
                start, stop = take["start"]-900, take["stop"]-900
                assert 0 <= start < stop <= 150
                if take["kind"] == "fast":
                    assert 3 <= stop-start <= 9
                if take["kind"] == "fine":
                    assert 6 <= stop-start <= 12
                if take["kind"] == "stable":
                    assert stop-start >= 30
                for age, row in enumerate(rows[start:stop]):
                    entry = row["cells"][take["cell"]]
                    assert entry["age"] == age and entry["id"] == take["id"]
        else:
            assert min(durations) >= MIN_SHOT
        assert len(durations) - 64 == report[name]["cuts"]
        assert np.mean(durations) == pytest.approx(report[name]["mean_shot_frames"])
        expected[name] = np.zeros((960, 1280, 3), np.uint8)
        for t, row in enumerate(rows):
            assert len(row["cells"]) == 64
            assert len({(c["id"], c["frame"], *c["rect"]) for c in row["cells"]}) == 64
            for i, c in enumerate(row["cells"]):
                src = sources[c["id"]]
                x, y, w, h = c["rect"]
                assert 0 <= x <= src["width"]-w and src["top"] <= y <= src["height"]-h
                assert 0 <= c["frame"] < src["frames"]
                if name == "b1_fixed":
                    assert c["velocity"] == [0, 0]
                if c["age"]:
                    prev = rows[t-1]["cells"][i]
                    assert c["id"] == prev["id"] and c["age"] == prev["age"]+1
                    assert c["frame"]-prev["frame"] in (0, 1)
                    assert c["ccw"] == prev["ccw"] and c["mirror"] == prev["mirror"]
                    assert c["rect"][2:] == prev["rect"][2:]
                    if version == "v2":
                        assert c["velocity"] == prev["velocity"]
                    for j in (0, 1):
                        assert abs(c["rect"][j]-prev["rect"][j]-c["velocity"][j]) < 1
                        if version in ("v3", "v4", "v5", "v6", "v7"):
                            unit = max(w, h)/24
                            assert abs(c["velocity"][j]) <= 5*unit+1
                            if c["age"] > 1:
                                assert abs(c["velocity"][j]-prev["velocity"][j]) <= 5*unit/3+2
                elif t:
                    assert c["id"] != rows[t-1]["cells"][i]["id"]
                if row["original"] == sample:
                    requests[c["id"]][c["frame"]].append((name, i, c))
    for key, indices in requests.items():
        cap = cv2.VideoCapture(f"data/ocean/{key}.mp4")
        for n in range(max(indices)+1):
            assert cap.grab()
            if n not in indices:
                continue
            ok, frame = cap.retrieve()
            assert ok
            for name, i, c in indices[n]:
                x, y, w, h = c["rect"]
                turns = c["ccw"] // 90
                size = (120, 160) if turns % 2 else (160, 120)
                tile = np.rot90(cv2.resize(frame[y:y+h, x:x+w], size, interpolation=cv2.INTER_AREA), turns)
                top, left = i//8*120, i%8*160
                expected[name][top:top+120, left:left+160] = tile[:, ::-1] if c["mirror"] else tile
        cap.release()
    for name, frame in expected.items():
        for i in range(1, 8):
            frame[i*120-1:i*120+1] = frame[:, i*160-1:i*160+1] = 0
        np.testing.assert_array_equal(frame, cv2.imread(str(output / f"{name}_main_{sample}.png")))
