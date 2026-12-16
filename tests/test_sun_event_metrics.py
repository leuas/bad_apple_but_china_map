import io
import json
import shutil
import subprocess
from contextlib import contextmanager

import numpy as np
import pytest

from badapple_china import sun_event_metrics as metrics


def _write(folder, rows):
    (folder / "frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_evaluate_baseline_and_report_override(tmp_path, monkeypatch):
    folder = tmp_path / "d"
    folder.mkdir()
    out = tmp_path / "report"
    w, h = metrics.WIDTH, metrics.HEIGHT
    rows = [
        dict(frame=i, crops=[[0, 0, w, h, 640, 560, 160, i-943, 0]], light_iou=.8)
        for i in (943, 944)
    ]
    _write(folder, rows)

    @contextmanager
    def originals(path, start, end):
        assert (start, end) == (943, 945)
        yield io.BytesIO(bytes(640 * 480 * 3 * 2))

    @contextmanager
    def decoded(path):
        # Both frames above the decoded figure threshold. Limited-range
        # conversion yields a fractional delta without integer truncation.
        yield io.BytesIO(bytes([100]) * w*h + bytes([101]) * w*h)

    monkeypatch.setattr(metrics, "_target_pipe", originals)
    monkeypatch.setattr(metrics, "_decode", decoded)
    monkeypatch.setattr(metrics, "_validate_video", lambda path: None)
    monkeypatch.setattr(metrics, "_full_range", lambda path: False)
    result = metrics.evaluate(tmp_path / "input.mp4", tmp_path / "d.mp4", folder, report_dir=out)
    assert not (folder / "visual.json").exists()
    assert json.loads((out / "visual.json").read_text()) == result
    assert result["interval"] == [943, 945]
    assert result["frame_944"]["manifest"]["light_iou"] == .8
    assert result["decoded"]["figure_iou"] == 1
    assert result["decoded"]["mean_abs_gradient"] == 0
    assert result["frames"][0]["temporal"] is None
    assert result["temporal"]["mean_abs_y_change"] == pytest.approx(255/219, abs=1e-5)
    assert result["temporal"]["by_transition"]["continuation"]["change_share"] == 1
    assert result["temporal"]["area_weighted_runs"]["mean_frames"] == 2
    event = result["source_reuse"]["20240510"]
    assert event["x640_800_y560_640"]["event_area_share"] == 1
    assert result["tile_sizes"]["pure_figure_zoom_gt_1_25_share"] == 1
    assert (out / event["heatmap"]).is_file()


def test_temporal_intersects_gutters_and_uses_current_tile_class():
    # 12x8 canvas. The layout change removes the old horizontal seam on
    # the left and introduces a new one, while the right changes only event.
    stats = metrics._Metrics(pad=1, threshold=63)
    left, right = (0, 0, 6, 8), (6, 0, 12, 8)
    old_top, old_bottom = (0, 0, 6, 4), (0, 4, 6, 8)
    new_top, new_bottom = (0, 0, 6, 5), (0, 5, 6, 8)
    a = ("a", 1024, 0, 0, 4, 0, 0)
    b = ("b", 2048, 0, 0, 8, 0, 1)
    target = np.zeros((8, 12), dtype=bool)
    target[:5, :6] = True
    target[6, 1] = True
    current = {new_top: a, new_bottom: a, right: b}
    stats.step(942, {old_top: a, old_bottom: a, right: a}, np.zeros(target.shape), target)
    row = stats.step(943, current, np.full(target.shape, 70.), target)
    temporal = row["temporal"]
    assert temporal["by_transition"]["layout"]["pixels"] == 12
    assert temporal["by_transition"]["replacement"]["pixels"] == 24
    assert temporal["by_region"]["figure"]["pixels"] == 8
    assert temporal["by_region"]["mixed"]["pixels"] == 4
    assert temporal["by_region"]["background"]["abs_y_change"] == 24 * 70
    assert temporal["switch_rate"] == 1
    assert temporal["grid_change_rate"] == 1/3
    assert row["decoded"]["max_error_component_pixels"] == 24
    assert row["decoded"]["by_region"]["background"]["error_rate"] == 1

    stats.step(944, {box: (*clip[:-1], clip[-1]+1) for box, clip in current.items()},
               np.full(target.shape, 105.), target)
    report = stats.report()
    assert report["temporal"]["even_odd_motion_ratio"] == .5
    assert report["temporal"]["area_weighted_runs"]["mean_frames"] == pytest.approx(1 + 40/80)
    assert report["temporal"]["by_current_event"]["b"]["by_transition"]["replacement"]["pixels"] == 24


def test_source_cells_use_center_and_actual_disk_width():
    assert metrics._source_cell(("a", 1024, 600, 530, 80, 0, 0)) == (4, 7)
    assert metrics._source_cell(("b", 2048, 1200, 1060, 160, 0, 0)) == (4, 7)
    assert metrics._source_cell(("b", 2048, 1199, 1059, 160, 0, 0)) == (3, 6)


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="requires FFmpeg")
def test_evaluate_decodes_trimmed_source_and_hud(tmp_path):
    original, movie = tmp_path / "original.mp4", tmp_path / "hud.mp4"
    for path, (w, h), levels in [(original, (64, 48), (255, 0, 255)),
                                 (movie, (1920, 1080), (255, 0))]:
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}",
            "-r", "30", "-i", "-", "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", str(path),
        ], input=b"".join(bytes([y]) * (w*h) for y in levels), check=True)
    _write(tmp_path, [
        dict(frame=i, crops=[[0, 0, metrics.WIDTH, metrics.HEIGHT, 0, 0, 256, i, 0]],
             events=["first" if i == 1 else "second"], resolutions=[4096])
        for i in (1, 2)
    ])
    result = metrics.evaluate(original, movie, tmp_path)
    assert (tmp_path / "visual.json").is_file()
    assert result["interval"] == [1, 3]
    assert result["frame_944"] is None
    assert result["decoded"]["error_rate"] == 0
    assert result["decoded"]["brightness_contrast_y"] == pytest.approx(255)
    assert result["temporal"]["switch_rate"] == 1
    assert result["source_reuse"]["first"]["area_share"] == .5
    assert result["source_reuse"]["second"]["area_share"] == .5


@pytest.mark.parametrize(
    ("update", "message"),
    [(dict(frame=934), "contiguous"), (dict(events=[]), "parallel"),
     (dict(resolutions=[10]), "outside"), (dict(events=[None]), "event key")],
)
def test_invalid_manifest(tmp_path, update, message):
    crop = [0, 0, metrics.WIDTH, metrics.HEIGHT, 0, 0, 16, 1, 0]
    _write(tmp_path, [dict(frame=932, crops=[crop]), dict(dict(frame=933, crops=[crop]), **update)])
    with pytest.raises(ValueError, match=rf"frames.jsonl:2:.*{message}"):
        metrics._manifest(tmp_path)
