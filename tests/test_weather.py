from pathlib import Path

import numpy as np
import pytest

from badapple_china.cli import make_parser
from badapple_china.weather import evaluate, motion, sheet, wall
from badapple_china.weather_data import _download
from badapple_china.weather_match import H, W, Shot, crop, cuts, inside, matrix, refine, schedule


def test_weather_is_an_independent_preview():
    options = make_parser().parse_args(["weather-video", "--source-video", "local.mp4"])
    assert options.data_dir == Path("data/weather")
    assert options.output_dir == Path("output/weather_v1")
    assert options.source_video == Path("local.mp4")


def test_scenes_use_a_separate_output_and_exclude_the_reference(monkeypatch):
    from badapple_china import cli, weather_scenes
    from badapple_china.weather import FRAMES, START

    used = set(range(START, START+FRAMES))
    assert len(weather_scenes.SCENES) == 6
    for _, _, start in weather_scenes.SCENES:
        indices = range(start, start+weather_scenes.COUNT)
        assert not used.intersection(indices)
        used.update(indices)
    calls = []
    monkeypatch.setattr(weather_scenes, "generalization", lambda *args, adaptive: calls.append((args, adaptive)))
    monkeypatch.setattr(cli.sys, "argv", ["badapple-china", "weather-video", "--scenes",
                                          "--source-video", "local.mp4"])
    cli.main()
    assert calls == [((Path("data/weather"), Path("local.mp4"), Path("output/weather_scenes")), False)]
    monkeypatch.setattr(cli.sys, "argv", ["badapple-china", "weather-video", "--scenes", "--wall-only"])
    with pytest.raises(SystemExit):
        cli.main()
    assert len(calls) == 1
    monkeypatch.setattr(cli.sys, "argv", ["badapple-china", "weather-video", "--v5", "--source-video", "local.mp4"])
    cli.main()
    assert calls[-1] == ((Path("data/weather"), Path("local.mp4"), Path("output/weather_v5")), True)


def test_scene_polarity_metric_does_not_reward_a_blank_background():
    from badapple_china.weather_scenes import overlap

    target = np.array([True]*99+[False])
    blank = np.ones(100, bool)
    score = overlap(target, blank)
    assert score == dict(dark_iou=99., light_iou=0., macro_iou=49.5)
    assert overlap(~target, ~blank)["macro_iou"] == score["macro_iou"]
    assert overlap(blank, blank) == dict(dark_iou=100., light_iou=None, macro_iou=100.)


def test_scene_summary_pools_edge_counts_and_preserves_absolute_worst_frame():
    from badapple_china.weather_scenes import aggregate

    rows = [dict(frame=1685+i, match=90., dark_iou=85., light_iou=65.-i,
                 macro_iou=75.-i/2, edge_error=None, white=215., details=[0, 0],
                 breaks=[i, 1+2*i], contour_breaks=[0, 0]) for i in range(2)]
    result = aggregate(rows)
    assert result["worst_frame"] == 1686
    assert result["breaks"] == 25.
    assert result["details"] is None and result["edge_error"] is None


def test_scene_timing_uses_actual_frame_pts(monkeypatch):
    import json
    from badapple_china import weather_scenes

    frames = [{"best_effort_timestamp_time": str(i/30 + .025)} for i in range(5400)]
    frames[1641]["best_effort_timestamp_time"] = "54.733"
    monkeypatch.setattr(weather_scenes.subprocess, "check_output", lambda _: json.dumps({"frames": frames}))
    clips = weather_scenes.scenes(Path("source.mp4"))
    inversion = next(s for s in clips if s.key == "inversion")
    assert inversion.audio_start == 54.733
    assert inversion.samples == (1641, 1685, 1686, 1730)
    frames.clear()
    with pytest.raises(ValueError, match="complete original"):
        weather_scenes.scenes(Path("too-short.mp4"))


def test_scene_audit_rejects_repeated_scans_after_a_cut(tmp_path, monkeypatch):
    import json
    from badapple_china import weather_scenes as study

    monkeypatch.setattr(study, "COUNT", 3)
    scene = study.Scene("test", "TEST", 100, 3.33)
    manifest = [dict(utc=str(i), event="A") for i in range(3)]
    rows = []
    for i, scan in enumerate(manifest):
        cells = [dict(**scan, scan=i, start=i == 0, lon=j, lat=0, hold=1, mirror=False,
                      motion=[0, 0, 0, 0], camera_budget=0) for j in range(64)]
        rows.append(dict(frame=100+i, cells=cells))

    def check():
        (tmp_path / "joint.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return study.audit(tmp_path, scene, manifest)

    assert check()["min_centers"] == 64
    rows[-1]["cells"][1].update(start=True, scan=0, utc="0")
    with pytest.raises(ValueError, match="Replayed"):
        check()


def test_weather_cache_validates_bytes_before_reuse(tmp_path, monkeypatch):
    import hashlib
    from badapple_china import weather_data

    dest = tmp_path / "scan.nc"
    dest.write_bytes(b"abc")
    digest = hashlib.md5(b"abc").hexdigest()
    calls = []

    def fake_download(cmd, check):
        calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"corrupt")

    monkeypatch.setattr(weather_data.subprocess, "run", fake_download)
    _download("url", dest, 3, digest)
    assert not calls
    dest.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Checksum"):
        _download("url", dest, 3, digest)
    assert len(calls) == 1 and dest.read_bytes() == b"bad"


def test_shots_stay_contiguous_across_cuts():
    target = np.full((150, 64, 12, 16), 255, np.uint8)
    target[50:110, 0] = 0
    assert cuts(target[:, 0], np.zeros(150)) == [0, 50, 110, 150]
    scans = np.full((150, 64), -1)
    for shot in schedule(target, 180):
        assert shot.stop - shot.start >= 8
        if shot.cell:
            assert (shot.start, shot.stop) == (0, 150)
        scans[shot.start:shot.stop, shot.cell] = np.arange(shot.start, shot.stop) + shot.offset
    assert np.all(np.diff(scans, axis=0) == 1)
    assert scans.min() == 0 and scans.max() == 179


def test_v5_reversal_is_a_single_hard_boundary_without_short_shots():
    from badapple_china.weather_match import MIN_HOLD, reversals

    frames = np.zeros((48, 64, 12, 16), np.uint8)
    frames[:, :, :, :6] = 255
    frames[24:] = 255 - frames[24:]
    frames[24:, :, 0] = 128
    assert reversals(frames) == [24]
    shots = list(schedule(frames, len(frames), adaptive=True))
    assert len(shots) == 128
    for cell in range(64):
        assert [(s.start, s.stop) for s in shots if s.cell == cell] == [(0, 24), (24, 48)]
    # Hard cuts too near the end, or too close to the previous one, cannot
    # create single-frame weather footage.
    frames[29:] = 255 - frames[29:]
    frames[-3:] = 255 - frames[-3:]
    assert reversals(frames) == [24]
    assert all(len(s.goal) >= MIN_HOLD for s in schedule(frames, 48, adaptive=True))


def test_v5_local_motion_can_overcome_cut_congestion_without_a_global_flip():
    from badapple_china.weather_match import reversals

    target = np.zeros((32, 64, 12, 16), np.uint8)
    target[12:20, :10, :, :2] = 255
    assert reversals(target) == []
    traffic = np.full(32, 8.)
    assert cuts(target[:, 0], traffic) == [0, 32]
    assert cuts(target[:, 0], traffic, adaptive=True) == [0, 12, 20, 32]
    assert cuts(target[:, 11], traffic, adaptive=True) == [0, 32]


def test_v5_balances_components_and_local_width_without_changing_the_image():
    from badapple_china.weather_joint import component_weights

    gray = np.full((120, 160), 255, np.uint8)
    gray[10:110, 10:60] = 0
    gray[54:57, 60:105] = 0
    gray[40:65, 120:140] = 0
    gray[115, 145] = 0
    gray.flags.writeable = False
    weight = component_weights(gray)
    assert np.array_equal(weight, component_weights(255-gray))
    assert weight[55, 80] > weight[50, 30]
    assert weight[50, 130] > weight[50, 30]
    assert weight[115, 145] == 1


def test_v5_prefers_natural_motion_in_the_right_direction():
    from badapple_china.weather_joint import motion_error

    goal = np.zeros((12, 12, 16), np.uint8)
    for i, frame in enumerate(goal):
        frame[:, :i+2] = 255
    correct, still, reverse = motion_error(np.stack([goal, np.repeat(goal[6:7], 12, 0), goal[::-1]]), goal)
    assert correct == 0 < still < reverse


def test_small_region_recall_counts_each_figure_once_and_ignores_gutters():
    from badapple_china.weather_scenes import small_regions

    target = np.zeros((240, 320), bool)
    target[10:80, 10:80] = True
    target[110:130, 155:170] = True
    missing = target.copy()
    missing[110:130] = False
    visible = target.copy()
    visible[119:121] = visible[:, 159:161] = False
    assert sorted(small_regions(target, [missing, visible])) == [[0., 1.], [1., 1.]]


def test_v5_does_not_replace_or_compare_unrelated_v4_results(tmp_path):
    from badapple_china.weather_scenes import compare_studies, generalization

    baseline = tmp_path / "weather_scenes"
    out = tmp_path / "weather_v5"
    video = tmp_path / "local.mp4"
    with pytest.raises(ValueError, match="preserve"):
        generalization(tmp_path, video, baseline, adaptive=True)
    baseline.mkdir()
    out.mkdir()
    (baseline / "sources.json").write_text('{"scans": [1]}')
    (out / "sources.json").write_text('{"scans": [2]}')
    with pytest.raises(ValueError, match="atlas"):
        compare_studies(out, [], video, baseline)
    assert not (out / "v4_vs_v5.mp4").exists()


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("mirror", [False, True])
def test_weather_is_one_whole_rigid_crop(turn, mirror):
    raw = np.random.default_rng(4).integers(0, 256, (400, 400), dtype=np.uint8)
    pose = [199.5, 199.5, 1, 90 * turn, -1 if mirror else 1]
    w, h = (H, W) if turn % 2 else (W, H)
    expected = np.rot90(raw[200-h//2:200+h//2, 200-w//2:200+w//2], turn)
    if mirror:
        expected = expected[:, ::-1]
    assert np.array_equal(crop(raw, pose), expected)


def test_refinement_bounds_camera_and_includes_locked_path():
    images = np.zeros((10, 400, 400), np.uint8)
    images[:, :, 200:] = 240
    goal = np.zeros((10, 12, 16), np.uint8)
    goal[:, :, 8:] = 255
    shot = Shot(0, 0, 10, 0, goal)
    fixed, moving = refine(images, shot, np.array([[199.5, 199.5, 1., 0., 1.]]))
    assert not fixed[1].any()
    start, rate = moving
    assert np.linalg.norm(rate[:2]) <= start[2] * 1.501
    assert abs(rate[2]) <= .002 * start[2] and abs(rate[3]) <= .28 and rate[4] == 0
    poses = start + (np.arange(10) - shot.middle)[:, None] * rate
    assert inside(poses, 400).all()
    assert np.allclose(np.diff(poses, n=2, axis=0), 0)
    assert np.allclose(matrix(poses) @ [79.5, 59.5, 1], poses[:, :2])


def test_weather_and_camera_contributions_are_not_conflated():
    raw = np.broadcast_to(np.arange(400, dtype=np.uint8), (400, 400)).copy()
    images = np.stack([raw, raw + 4])
    poses = np.array([[199.5, 199.5, 1, 0, 1]] * 2)
    new = poses.copy()
    new[1, 0] += 1
    old_tiles = np.stack([crop(images[0], p) for p in poses])
    new_tiles = np.stack([crop(images[1], p) for p in new])
    result = motion(images, [1, 1], old_tiles, new_tiles, poses, new)
    assert np.allclose(result[:, 0], result[0, 0]) and result[0, 0] > 0
    assert result[0, 1] == 0 and result[1, 1] > 0
    assert np.allclose(result[:, 3], [0, 1])


def test_exact_grid_and_pre_gutter_metrics():
    tiles = np.broadcast_to(np.arange(64, dtype=np.uint8)[:, None, None], (64, 120, 160))
    panel = sheet(tiles)
    assert panel.shape == (960, 1280)
    assert np.array_equal(panel[::120, ::160], np.arange(64).reshape(8, 8))
    scores = evaluate(tiles, np.zeros((384, 512, 3), np.uint8))
    assert scores == dict(match_pct=100, dark_iou_pct=100, edge_error_pct=None)
    test_wall = wall(np.full((2000, 2000), 200, np.uint8))
    assert test_wall.shape == (1080, 1920)
    assert not test_wall[:, 639:641].any() and not test_wall[359:361].any()


def test_pacific_color_and_luma_preserve_the_same_64_views():
    import cv2
    from badapple_china.weather import luminance

    rgb = np.random.default_rng(3).integers(0, 256, (64, H, W, 3), np.uint8)
    image = sheet(rgb)
    assert image.shape == (960, 1280, 3)
    assert np.array_equal(image[::H, ::W], rgb[:, 0, 0].reshape(8, 8, 3))
    assert np.array_equal(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), sheet(luminance(rgb)))


def test_ahi_clock_never_loops_or_extends_a_short_event():
    from badapple_china.weather_ahi import EVENTS, offsets
    from badapple_china.weather_pacific import clock

    for cell in range(64):
        shot = Shot(cell, 0, 150, 0, np.zeros((150, 12, 16)))
        for event, start in zip(EVENTS, offsets()):
            ids = clock(shot, event, start)
            if event.count < 50:
                assert ids is None
                continue
            assert ids.min() >= start and ids.max() < start + event.count
            assert np.isin(np.diff(ids), [0, 1]).all()
            assert np.max(np.bincount(ids)) == 3


def test_velocity_knot_path_improves_curving_edge_without_speed_spikes():
    from badapple_china.weather_pacific import LIMITS, camera_limits, path_cost, smooth_path
    from badapple_china.weather_match import previews

    n = 25
    image = np.broadcast_to(np.clip((np.arange(896)-448)*15 + 128, 0, 255).astype(np.uint8),
                            (896, 896)).copy()
    frames = np.broadcast_to(image, (n, 896, 896))
    linear = np.tile([448., 448., 1., 0., 1.], (n, 1))
    truth = linear.copy()
    truth[:, 0] += .055 * (np.arange(n)-12)**2
    goal = previews(image, truth)
    result = smooth_path(frames, goal, linear)
    a, b = path_cost(frames, goal, np.stack([linear, result]))
    assert b < a
    assert np.all(camera_limits(result) <= LIMITS+1e-8)
    assert camera_limits(result)[1, 0] > 0
    assert np.all(result[:, 4] == 1)


def test_hsd_registration_rejects_fill_and_undoes_integer_sector_motion(tmp_path, monkeypatch):
    import bz2
    import struct
    from badapple_china import weather_ahi as ahi

    monkeypatch.setattr(ahi, "SIDE", 4)
    event = ahi.Event("20230525", "TEST", 1, 2.5, 2.5)

    def sample(shift, fill=False):
        raw = bytearray(800)
        for i, offset in enumerate([0, 282, 332, 459, 598], 1):
            struct.pack_into("<BH", raw, offset, i, [282, 50, 127, 139, 202][i-1])
        raw[6:16] = b"Himawari-9"
        struct.pack_into("<3d2I", raw, 46, 60089., 60089.01, 0, 800, 48)
        struct.pack_into("<3HB", raw, 285, 16, 6, 4, 0)
        struct.pack_into("<dIIffddd", raw, 335, 140.7, 40932549, 40932549, 2.5+shift, 2.5,
                         42164., 6378.137, 6356.7523)
        struct.pack_into("<Hd3H3d", raw, 601, 2, .51, 11, 65535, 65534, .001, 0, 1)
        counts = np.full((4, 6), 65534, dtype="<u2")
        counts[:, shift:shift+4] = np.arange(16).reshape(4, 4)*50
        if fill:
            counts[1, shift] = 65535
        path = tmp_path / "band.bz2"
        path.write_bytes(bz2.compress(raw + counts.tobytes()))
        return ahi.read_band(path, event, 2)

    first, g1, m1 = sample(0)
    shifted, g2, m2 = sample(2)
    assert np.array_equal(first, shifted) and g1 == g2
    assert m1["origin"] == [0, 0] and m2["origin"] == [2, 0]
    with pytest.raises(ValueError, match="Missing"):
        sample(1, True)


def test_flow_clock_uses_fastest_rate_and_never_replays_reserved_observations():
    from badapple_china.weather_ahi import FLOW_EVENTS
    from badapple_china.weather_flow import shot_clock

    event = FLOW_EVENTS[0]
    goal = np.zeros((150, 12, 16))
    ids, hold = shot_clock(Shot(3, 0, 150, 0, goal), event, 42, 150)
    assert hold == 2 and np.all(np.diff(ids[::2]) == 1)
    assert 42 <= ids.min() <= ids.max() < 42 + event.count
    shot = Shot(3, 60, 72, 0, goal[:12])
    ids, hold = shot_clock(shot, event, 42, 150, [(0, 42, 67), (80, 84, 112)])
    assert hold == 1 and np.all(np.diff(ids) == 1)
    assert ids.min() > 67 and ids.max() < 84
    assert shot_clock(shot, event, 42, 150, [(0, 42, 80), (80, 84, 112)]) is None


def test_contour_descriptor_preserves_tip_direction_and_polarity():
    from badapple_china.weather_flow import contours

    edge = np.zeros((6, 8), np.uint8)
    edge[:, :3] = 220
    edge[2, 3:7] = 220
    samples = np.stack([edge, edge[:, ::-1], 255-edge, edge+6])
    features = contours(samples)
    assert features.shape[1] > 48
    distances = np.linalg.norm(features-features[0], axis=1)
    assert 0 < distances[3] < min(distances[1:3])


def test_motion_budget_includes_zoom_rotation_and_mirroring():
    from badapple_china.weather_pacific import limit_camera
    from badapple_china.weather_flow import local_flow

    still = np.zeros((8, 400, 400), dtype=np.uint8)
    pose = np.array([190., 190., .75, 25., -1.])
    assert local_flow(still, np.arange(8), pose) == 0
    paths = (pose + np.arange(8)[:, None] * [1., 2., .002, .28, 0])[None]
    locked = limit_camera(paths, 0.)
    assert not np.diff(locked, axis=1).any()
    limited = limit_camera(paths, .34)[0]
    assert np.array_equal(limited[3], paths[0, 3])
    for point in ([0, 0, 1], [159, 119, 1], [0, 119, 1], [159, 0, 1]):
        delta = np.diff(matrix(limited) @ point, axis=0)
        assert np.max(np.linalg.norm(delta, axis=1)/limited[:-1, 2]) <= .34


def test_flow_wall_uses_each_registered_window_independently():
    from badapple_china.weather_ahi import FLOW_EVENTS, SIDE, Pacific, offsets
    from badapple_china.weather_flow import wall_frame

    colors = np.zeros(sum(e.count for e in FLOW_EVENTS), np.uint8)
    colors[offsets(FLOW_EVENTS)] = np.arange(20, 29)
    images = np.broadcast_to(colors[:, None, None, None], (len(colors), SIDE, SIDE, 3))
    pixels, ids = wall_frame(Pacific(images, [], np.array([]), FLOW_EVENTS), 0, 150)
    assert ids == offsets(FLOW_EVENTS)
    assert pixels.shape == (1080, 1920, 3)
    assert np.array_equal(pixels[180::360, 320::640, 0].ravel(), np.arange(20, 29))
    assert not pixels[359:361].any() and not pixels[:, 639:641].any()


def test_white_filter_rejects_fading_or_mid_shot_dips_without_grading():
    from badapple_china.weather_joint import exposure_cost

    images = np.full((8, 240, 720), 225, np.uint8)
    images[:, :, 240:480] = np.linspace(245, 185, 8, dtype=np.uint8)[:, None, None]
    images[4, :, 480:] = 150
    images.flags.writeable = False
    poses = np.array([[x, 120, 1, 0, 1] for x in (120, 360, 600)])
    cost = exposure_cost(images, np.repeat(np.arange(8), 2), poses)
    assert cost[0] == 0 and np.isinf(cost[1:]).all()


def test_joint_white_clock_staggers_and_never_exceeds_archive():
    from badapple_china.weather_flow import shot_clock
    from badapple_china.weather_ahi import FLOW_EVENTS

    goal = np.full((150, 12, 16), 255, np.uint8)
    phases = []
    for cell in range(3):
        shot = Shot(cell, 0, 150, 0, goal)
        assert shot_clock(shot, FLOW_EVENTS[1], 76, 150) is None
        ids, hold = shot_clock(shot, FLOW_EVENTS[1], 76, 150, max_hold=3)
        assert hold == 3 and 76 <= ids[0] <= ids[-1] < 128
        assert set(np.diff(ids)) == {0, 1}
        phases.append(int(np.argmax(np.diff(ids))))
    assert sorted(phases) == [0, 1, 2]


def test_detail_mask_preserves_thin_shapes_across_cell_boundaries():
    from badapple_china.weather_joint import detail_masks

    target = np.full((60, 80), 255, np.uint8)
    target[15:45, 10:32] = 0
    target[29:31, 32:61] = 0
    for image in (target, 255-target):
        edge, thin = detail_masks(image)
        assert not thin[25, 20]
        assert thin[29, 39:41].all() and edge[29, 39:41].all()


def test_seam_cost_allows_real_silhouette_jumps_and_does_not_wrap_rows():
    from badapple_china.weather_joint import neighbors, seam_cost

    white = np.full(40, 255, np.uint8)
    dark = np.zeros_like(white)
    assert seam_cost(white, dark, white, dark) == 0
    assert seam_cost(white, dark, white, white) > 0
    assert seam_cost(dark, white, white, dark) > seam_cost(dark, dark, white, dark)
    assert set(neighbors(7)) == {(0, 6), (3, 15)}
    assert set(neighbors(8)) == {(1, 9), (2, 0), (3, 16)}


def test_joint_optimization_picks_a_whole_path_across_staggered_neighbor_cuts():
    from badapple_china.weather_joint import Options, _coordinate_descent, _sides

    targets = np.full((16, 64, 2, 30, 40), 255, np.uint8)
    plan = np.empty((16, 64, 5))
    options = []
    for cell in range(64):
        for a, b in ([(0, 8), (8, 16)] if cell == 1 else [(0, 16)]):
            shot = Shot(cell, a, b, 0, np.empty((b-a, 12, 16)))
            costs = np.array([0., .05]) if cell == 0 else np.array([0.])
            samples = np.full((len(costs), b-a, 30, 40), 255, np.uint8)
            if cell == 0:
                samples[0, :, :, -1] = 0
            if cell == 1 and a == 0:
                samples[0, :, :5, 0] = 0
            paths = np.zeros((len(costs), b-a, 5))
            paths[-1, :, 0] = 20 + np.arange(b-a)
            options.append(Options(shot, paths, costs, _sides(samples)))
    _coordinate_descent(options, targets, plan)
    assert np.array_equal(plan[:, 0, 0], 20 + np.arange(16))


def test_seam_diagnostics_ignore_black_gutters_and_real_edges():
    from PIL import Image
    from badapple_china.weather_joint import diagnostics_frame

    frame = np.full((960, 1280, 3), 255, np.uint8)
    frame[:, :160] = 0
    clean = frame.copy()
    clean[::H] = clean[H-1::H] = 0
    clean[:, ::W] = clean[:, W-1::W] = 0
    damaged = clean.copy()
    # Stop before the last visible row, which also borders a horizontal seam.
    damaged[1:118, 318] = 0
    a, b = diagnostics_frame(frame, [Image.fromarray(clean), Image.fromarray(damaged)])
    assert a["breaks"][0] == 0 and a["white"] == 255
    assert b["breaks"][0] == 117
