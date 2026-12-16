import json
from pathlib import Path

import numpy as np
import pytest

from badapple_china import cli, weather_long as study
from badapple_china.weather_ahi import FLOW_EVENTS, offsets
from badapple_china.weather_match import MIN_HOLD, Shot


def test_continuous_is_an_independent_30_second_run(monkeypatch):
    calls = []
    monkeypatch.setattr(study, "continuous", lambda *args: calls.append(args))
    args = ["badapple-china", "weather-video", "--continuous", "--source-video", "original.mp4"]
    monkeypatch.setattr(cli.sys, "argv", args)
    cli.main()
    assert calls == [(Path("data/weather"), Path("original.mp4"), Path("output/weather_30s"))]
    assert (study.START, study.COUNT) == (900, 900)
    for other in ("--v5", "--wall-only"):
        monkeypatch.setattr(cli.sys, "argv", args+[other])
        with pytest.raises(SystemExit):
            cli.main()


def test_full_requires_local_video_and_has_separate_output(monkeypatch, tmp_path):
    from badapple_china import weather_full

    video = tmp_path / "local.mp4"
    calls = []
    monkeypatch.setattr(weather_full, "full_video", lambda *args: calls.append(args))
    args = ["badapple-china", "weather-video", "--full", "--source-video", str(video)]
    monkeypatch.setattr(cli.sys, "argv", args)
    with pytest.raises(SystemExit):
        cli.main()
    video.touch()
    cli.main()
    assert calls == [(Path("data/weather"), video, Path("output/weather_full"))]
    for other in ("--continuous", "--wall-only"):
        monkeypatch.setattr(cli.sys, "argv", args+[other])
        with pytest.raises(SystemExit):
            cli.main()


def test_full_bounded_dp_keeps_absolute_index_after_window_moves():
    from badapple_china.weather_match import cuts, schedule

    target = np.zeros((600, 64, 2, 2), np.uint8)
    target[301:] = 255
    coverage = np.zeros(target.shape[:2], dtype=int)
    for shot in schedule(target, len(target), adaptive=True, bounded=True):
        assert MIN_HOLD <= len(shot.goal) <= 134
        assert not shot.start < 301 < shot.stop
        coverage[shot.start:shot.stop, shot.cell] += 1
    assert np.all(coverage == 1)
    # At this length a single rolling array index and an absolute boundary
    # cannot be interchanged, even when all frames have the same value.
    ends = cuts(target[:300, 0], np.zeros(300), max_hold=100)
    assert ends == [0, 100, 200, 300]


def test_full_refinement_keeps_entire_shots_and_frozen_neighbours(monkeypatch, tmp_path):
    from badapple_china import weather_full as full

    starts = ([0, 80, 170, 220], [0, 110, 190, 220])
    shots = [Shot(c, a, b, 0, np.zeros((b-a, 1, 1))) for c, times in enumerate(starts)
             for a, b in zip(times, times[1:])]
    shots.sort(key=lambda s: s.start)
    poses = np.zeros((220, 2, 5))
    poses[..., 0] = np.arange(220)[:, None]
    scans = np.zeros((220, 2), int)
    budgets = np.zeros_like(scans, dtype=float)
    touched = np.zeros_like(scans)
    monkeypatch.setattr(full, "joint_targets",
                        lambda frames, **kwargs: np.zeros((len(frames), 2, 2, 3, 4)))
    monkeypatch.setattr(full, "_views", lambda image, pose: np.full((1, 3, 4), pose[0, 0]))

    def optimize(targets, batch, luma, ids, plan, *args, borders, **kwargs):
        for shot in batch:
            t = plan[0, shot.start:shot.stop, shot.cell, 0].astype(int)
            assert (t[0], t[-1]+1) in list(zip(starts[shot.cell], starts[shot.cell][1:]))
            touched[t, shot.cell] += 1
        if len(batch) == 2:
            assert np.all(borders[0][:20, 1, 0] == np.arange(170, 190))

    monkeypatch.setattr(full, "optimize_grid", optimize)
    args = (np.arange(220), shots, [None], scans, poses, budgets, [], tmp_path)
    full.refine_batches(*args)
    assert np.all(touched == 1)
    full.refine_batches(*args)
    assert np.all(touched == 1)


def test_full_assembly_uses_short_final_segment_and_source_pts(monkeypatch, tmp_path):
    from badapple_china import weather_long_render as delivery

    def stub(cmd, check):
        assert cmd[cmd.index("-ss")+1] == "0.033"
        assert cmd[cmd.index("-t")+1] == "219.1"
        assert "setts=pts=PTS-STARTPTS:dts=DTS-STARTPTS" in cmd
        Path(cmd[-1]).touch()

    monkeypatch.setattr(delivery.subprocess, "run", stub)
    parts = [tmp_path / f"part_{i:04}" for i in range(0, 6573, 150)]
    delivery._assemble(tmp_path, parts, Path("source.mp4"), .033, 6573, "joint", tmp_path)
    lines = (tmp_path / "joint.ffconcat").read_text().splitlines()
    durations = [float(line.split()[1]) for line in lines if line.startswith("duration")]
    assert durations == [5.] * 43 + [4.1]


def test_staggered_background_has_no_forced_encoding_boundary_and_keeps_flip():
    target = np.full((340, 64, 2, 2), 255, np.uint8)
    target[211:] = 0
    coverage = np.zeros(target.shape[:2], np.uint8)
    cuts = np.zeros(len(target), int)
    for shot in study.continuous_shots(target):
        assert MIN_HOLD <= len(shot.goal) <= 152
        assert np.array_equal(shot.goal, target[shot.start:shot.stop, shot.cell])
        coverage[shot.start:shot.stop, shot.cell] += 1
        cuts[shot.start] += 1
    assert np.all(coverage == 1)
    assert cuts[211] == 64
    # An individual shot may end on the boundary; there must be no grid reset.
    assert cuts[150] < 10
    assert cuts[1:211].max() < 10


def test_clip_clock_does_not_wrap_or_depend_on_chunk_index():
    for e, first in zip(FLOW_EVENTS, offsets(FLOW_EVENTS)):
        for n in (8, e.count, 2*e.count, 2*e.count+1):
            shot = Shot(31, 147, 147+n, 0, np.zeros((n, 12, 16)))
            clock = study.archive_clock(shot, e, first, 900, max_hold=2)
            if n > 2*e.count:
                assert clock is None
                continue
            ids, hold = clock
            assert 1 <= hold <= 2
            assert first <= ids[0] <= ids[-1] < first+e.count
            assert np.all(np.isin(np.diff(ids), [0, 1]))
            assert np.bincount(ids).max() <= hold


def test_final_plan_is_reused_and_partial_file_is_not_a_final_plan(tmp_path):
    arrays = dict(poses=np.zeros((8, 64, 5)), scans=np.zeros((8, 64), int),
                  starts=np.zeros((8, 64), bool), holds=np.ones((8, 64)), budgets=np.zeros((8, 64)))
    study._save(tmp_path / "partial.npz", **arrays)
    assert not (tmp_path / "plan.npz").exists()
    arrays["scans"][:] = 11
    study._save(tmp_path / "plan.npz", **arrays)
    for got, expected in zip(study.plan_shots(None, None, tmp_path), arrays.values()):
        assert np.array_equal(got, expected)


def test_partial_plan_resume_restores_spatial_history(tmp_path, monkeypatch):
    # Two shots in each cell have exactly the same preferred cloud. A restart
    # between them must still exclude the first location for the second shot.
    target = np.zeros((16, 64, 12, 16), np.uint8)
    monkeypatch.setattr(study, "CHECKPOINT", 64)
    monkeypatch.setattr(study, "blocks", lambda source: target)
    monkeypatch.setattr(study, "joint_targets", lambda *a, **k: np.zeros((16, 64, 2, 30, 40), np.uint8))
    monkeypatch.setattr(study, "optimize_grid", lambda *a, **k: None)
    shots = [Shot(cell, i, i+8, 0, target[i:i+8, cell]) for i in (0, 8) for cell in range(64)]
    monkeypatch.setattr(study, "continuous_shots", lambda _: shots)

    def candidates(batch, *args, **kwargs):
        return {j: [(0, np.array([[x, 200+s.cell, .5, 0., 1.] for x in (100, 300)]), True)]
                for j, s in enumerate(batch)}

    def interrupt(luma, ids, views, shot, *args):
        if shot.start:
            raise RuntimeError("interrupted")
        return np.array([0., 1.])

    monkeypatch.setattr(study, "_candidates", candidates)
    monkeypatch.setattr(study, "_score", interrupt)
    images = np.zeros((1, 8, 8, 3), np.uint8)
    with pytest.raises(RuntimeError, match="interrupted"):
        study.plan_shots(target, images, tmp_path)
    monkeypatch.setattr(study, "_score", lambda *args: np.array([0., 1.]))
    plan = study.plan_shots(target, images, tmp_path)
    assert np.all(plan[0][:8, :, 0] == 100)
    assert np.all(plan[0][8:, :, 0] == 300)
    other = tmp_path / "uninterrupted"
    other.mkdir()
    for resumed, fresh in zip(plan, study.plan_shots(target, images, other)):
        assert np.array_equal(resumed, fresh)


def test_render_checkpoint_carries_the_previous_observation(tmp_path, monkeypatch):
    from badapple_china import weather_long_render as delivery

    calls = []
    monkeypatch.setattr(delivery, "CHUNK", 10)
    monkeypatch.setattr(delivery, "land", lambda _: [])
    monkeypatch.setattr(delivery.subprocess, "check_output", lambda *a, **k: json.dumps(
        {"frames": [{"best_effort_timestamp_time": str(i/30)} for i in range(1000)]}))
    monkeypatch.setattr(delivery, "_assemble", lambda *args: None)
    monkeypatch.setattr(delivery, "_check_video", lambda *args: None)
    monkeypatch.setattr(delivery, "_report", lambda *args: None)
    monkeypatch.setattr(delivery, "_review", lambda *args: None)
    monkeypatch.setattr(delivery, "comparison", lambda *args: None)

    def fake_render(obs, features, video, folder, *args, scene, carry, **kwargs):
        calls.append((scene.start, carry))
        for name in ("joint.mp4", "joint_clean.mp4", "joint.jsonl"):
            (folder / name).touch()
        return 2, 0

    monkeypatch.setattr(delivery, "render", fake_render)
    video = tmp_path / "test.mp4"
    video.write_bytes(b"test")
    (tmp_path / "plan.npz").write_bytes(b"plan")
    poses = np.ones((20, 64, 5))
    scans = np.arange(20*64).reshape(20, 64)
    args = (tmp_path, video, tmp_path, None, range(20), (poses, scans, scans, scans, scans), tmp_path)
    delivery.deliver(*args)
    assert calls[0] == (900, None)
    assert calls[1][0] == 910
    assert np.array_equal(calls[1][1][0], scans[9])
    assert np.array_equal(calls[1][1][1], poses[9])
    delivery.deliver(*args)
    assert len(calls) == 2
