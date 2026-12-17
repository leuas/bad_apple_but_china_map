import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

pytest.importorskip("cv2")

from badapple_china import cli, ocean_full
from badapple_china.ocean_full import digest, restore_carry, segments, valid_part
from badapple_china.ocean_match import Shot
from badapple_china.ocean_planner import handoff, shot_ranges


def test_production_modes_and_resume(monkeypatch):
    calls = []
    monkeypatch.setattr(ocean_full, "render_full", lambda *args, **kw: calls.append((args, kw)))
    for args in (["--full", "--resume"], ["--benchmark", "--backend", "metal", "--encoder", "x264"]):
        monkeypatch.setattr(cli.sys, "argv", ["badapple-china", "ocean-video", *args])
        cli.main()
    assert calls[0][0][1] == Path("output/ocean_full")
    assert calls[0][1]["resume"] and not calls[0][1]["benchmark"]
    assert calls[1][0][1] == Path("output/ocean_benchmark")
    assert calls[1][1] == dict(benchmark=True, resume=False, backend="metal", encoder="x264")
    with pytest.raises(SystemExit):
        cli.make_parser().parse_args(["ocean-video", "--full", "--continuity"])
    with pytest.raises(SystemExit):
        monkeypatch.setattr(cli.sys, "argv", ["badapple-china", "ocean-video", "--resume"])
        cli.main()


def test_encoder_probes_both_streams_and_never_silently_uses_software(monkeypatch):
    monkeypatch.setattr(ocean_full.sys, "platform", "darwin")
    calls = []

    def probe(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1, stderr=b"Cannot create compression session")

    monkeypatch.setattr(ocean_full.subprocess, "run", probe)
    assert ocean_full.resolve_encoder("x264") == "x264"
    assert not calls
    assert ocean_full.resolve_encoder("auto") == "x264"
    assert calls[0].count("h264_videotoolbox") == 2
    assert calls[0].count("-allow_sw") == 2
    with pytest.raises(RuntimeError, match="compression session"):
        ocean_full.resolve_encoder("videotoolbox")


@pytest.mark.parametrize("count", [3, 120, 121, 149, 150, 151, 270, 271, 450, 6573])
def test_chunking_covers_each_ordinal_exactly_once(count):
    spans = list(segments(count))
    assert [i for a, b in spans for i in range(a, b)] == list(range(count))
    assert all(3 <= b-a <= 150 for a, b in spans)
    assert all(b-a == 120 for a, b in spans[:-1])
    if count == 6573:
        assert len(spans) == 55 and spans[-1] == (6480, 6573)


def test_carry_preserves_age_positions_and_clock_after_restart():
    from dataclasses import asdict

    shot = Shot(2, 40, 0, 0, 128, 96, positions=tuple((t, 7) for t in range(150)))
    plan = [[(shot, t)]*64 for t in range(150)]
    plan[124][3] = (Shot(1, 20, 0, 0, 128, 96), 0)
    carry = handoff(plan, 120)
    assert carry[3][2] == 4
    assert len(set(n for _, _, n in carry)) >= 20
    encoded = json.dumps([(asdict(s), age, n) for s, age, n in carry])
    recovered = restore_carry(json.loads(encoded))
    assert recovered == carry
    for s, age, n in recovered:
        assert [s.at(age+j) for j in range(n)] == [shot.at(120+j) for j in range(n)]
    assert handoff(plan, len(plan)) == []


def test_stable_cells_hold_and_fast_events_never_make_single_frame_shots():
    ref = np.zeros((150, 24, 32), np.uint8)
    priority = np.ones_like(ref, np.float32)
    assert list(shot_ranges(ref, priority, 11, 0)) == [(11, 150)]
    ref[65:69, :, 5:12] = 255
    priority[65:69] = 3
    assert (65, 69) in list(shot_ranges(ref, priority, 11, 0))
    random = np.random.default_rng(32)
    for length in (3, 7, 31, 32, 63, 150):
        frames = random.integers(256, size=(length, 24, 32), dtype=np.uint8)
        for start in range(min(29, length-2)):
            spans = list(shot_ranges(frames, priority[:length], start, 3))
            assert all(3 <= b-a <= 45 for a, b in spans)
            assert [i for a, b in spans for i in range(a, b)] == list(range(start, length))


def test_incomplete_or_incompatible_parts_are_never_reused(tmp_path):
    files = ["tracks.json", "b1.mp4", "b1_main.mp4"]
    for name in files:
        (tmp_path/name).write_bytes(name.encode())
    state = dict(start=0, stop=120, parent="first", hashes={k: digest(tmp_path/k) for k in files},
                 match_s=1, replay_s=2, encode_s=3, carry=[], backend={"shapes": "cpu"})
    assert valid_part(tmp_path, 0, 120, "first") is None
    ocean_full.publish_json(tmp_path/"done.json", state)
    assert valid_part(tmp_path, 0, 120, "first") == state
    assert valid_part(tmp_path, 0, 121, "first") is None
    assert valid_part(tmp_path, 0, 120, "another") is None
    (tmp_path/"b1_main.mp4").write_bytes(b"truncated")
    assert valid_part(tmp_path, 0, 120, "first") is None


def test_interrupted_run_restores_only_completed_prefix(tmp_path, monkeypatch):
    data, out = tmp_path/"data", tmp_path/"out"
    data.mkdir()
    out.mkdir()
    source = tmp_path/"original.mp4"
    for file in (source, data/"library_v2.npz", data/ocean_full.INDEX):
        file.touch()
    monkeypatch.setattr(ocean_full, "timestamps", lambda _: [n/30 for n in range(271)])
    monkeypatch.setattr(ocean_full, "audit", lambda *_: [])
    monkeypatch.setattr(ocean_full, "Planner", lambda *_: object())
    monkeypatch.setattr(ocean_full, "read_video", lambda _: (
        np.full((3, 4, 3), i % 256, np.uint8) for i in range(271)))
    calls, finished = [], []
    def finish(output, parts, source, pts):
        finished.append(parts)
        for file in ["b1.mp4", "b1_main.mp4", "b1_tracks.json"]:
            (output/file).write_bytes(b"joined")

    monkeypatch.setattr(ocean_full, "finish", finish)

    def encode(folder, planner, records, data, frames, pts, start, stop, carry, number, codec, parent):
        calls.append(start)
        assert [f[0, 0, 0] for f in frames] == [i % 256 for i in range(start, min(start+150, 271))]
        if start:
            assert len(carry) == 64 and carry[0][0].first == start-120
        if len(calls) == 2:
            raise KeyboardInterrupt
        files = ["tracks.json", "b1.mp4", "b1_main.mp4"]
        for name in files:
            (folder/name).write_bytes(b"complete")
        state = dict(start=start, stop=stop, parent=parent, match_s=1, replay_s=2, encode_s=3,
                     backend={"contours": "cpu"}, hashes={k: digest(folder/k) for k in files},
                     carry=[(ocean_full.asdict(Shot(0, start, 0, 0, 160, 120)), 5, 6)]*64 if stop < 271 else [])
        ocean_full.publish_json(folder/"done.json", state)
        return state

    monkeypatch.setattr(ocean_full, "encode_part", encode)
    with pytest.raises(KeyboardInterrupt):
        ocean_full.render_full(data, out, source, encoder="x264")
    assert not finished
    with pytest.raises(FileExistsError):
        ocean_full.render_full(data, out, source, encoder="x264")
    ocean_full.render_full(data, out, source, encoder="x264", resume=True)
    assert calls == [0, 120, 120, 240] and finished == [3]
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Incompatible"):
        ocean_full.render_full(data, out, source, encoder="x264", resume=True)
