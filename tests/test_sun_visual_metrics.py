import json
import shutil
import subprocess
from collections import deque
from contextlib import nullcontext
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from badapple_china import sun_diagnostics as diag
from badapple_china import sun_visual_metrics as metrics


def test_decoded_error_classes_range_and_gutters():
    boxes = {(i, 0, i + 4, 4): None for i in (0, 4, 8)}
    target = np.zeros((4, 12), dtype=bool)
    target[:, :4] = True
    target[0, 8] = True  # Classify on the whole target tile, not just its interior.
    y = np.full(target.shape, 235, dtype=np.uint8)  # deliberately wrong seams
    y[1:3, 1:3] = [[70, 71], [71, 71]]  # limited-range codes straddle 63
    y[1:3, 5:7] = 16
    y[1:3, 9:11] = 71
    plain = metrics._error_report(*metrics._visual(y, target, boxes, 1, False, False, 63))
    assert plain["error_rate"] == 5 / 12
    assert plain["pure_bright_error_share"] == 1 / 5
    assert plain["by_original_tile_class"]["mixed"]["errors"] == 4
    assert plain["max_error_component_pixels"] == 4
    assert plain["mean_abs_gradient"] == pytest.approx(2 * 255 / 219 / 12, rel=1e-5)
    inverted = metrics._error_report(*metrics._visual(y, target, boxes, 1, True, False, 63))
    assert inverted["by_original_tile_class"]["pure_bright"]["errors"] == 3
    assert inverted["by_original_tile_class"]["pure_dark"]["errors"] == 4
    full = metrics._error_report(*metrics._visual(y, target, boxes, 1, False, True, 63))
    assert full["by_original_tile_class"]["pure_bright"]["errors"] == 0


def test_scanline_components_against_pixel_flood_fill():
    rng = np.random.default_rng(900)
    for density in (0, .1, .4, .5, .8, 1):
        mask = rng.random((25, 31)) < density
        remaining = set(zip(*mask.nonzero()))
        largest = 0
        while remaining:
            queue = deque([remaining.pop()])
            size = 0
            while queue:
                y, x = queue.popleft()
                size += 1
                for point in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if point in remaining:
                        remaining.remove(point)
                        queue.append(point)
            largest = max(largest, size)
        assert metrics._largest_component(mask) == largest
    assert metrics._largest_component(np.eye(5, dtype=bool)) == 1


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="requires FFmpeg")
def test_targets_trim_decoded_frame_numbers(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "START", 2)
    monkeypatch.setattr(metrics, "END", 4)
    monkeypatch.setattr(metrics, "WIDTH", 8)
    monkeypatch.setattr(metrics, "HEIGHT", 6)
    video = tmp_path / "original.mp4"
    # The selected pair is white then black. Either one-frame shift differs.
    rgb = b"".join(bytes([level]) * (16 * 12 * 3) for level in (0, 0, 255, 0, 255))
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "16x12",
        "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
    ], input=rgb, check=True)
    first, second = metrics._targets(video)
    assert (first == 255).all()
    assert (second == 0).all()


def test_run_intervals_drive_temporal_overlap_and_footprint(monkeypatch):
    monkeypatch.setattr(metrics, "SOURCE_SIZE", 16)
    a, b, c = (0, 0, 4, 4), (4, 0, 8, 4), (8, 0, 12, 4)
    frames = [
        {a: (0, 0, 4, 10, 0), b: (0, 0, 4, 11, 0), c: (8, 0, 4, 10, 0)},
        {a: (0, 0, 4, 11, 0), b: (0, 0, 4, 12, 0), c: (8, 0, 4, 11, 0)},
        {a: (0, 0, 4, 12, 0), b: (0, 0, 4, 13, 0), c: (8, 0, 4, 20, 0)},
        {a: (0, 0, 4, 13, 0), b: (0, 0, 4, 14, 0), c: (8, 0, 4, 21, 0)},
    ]
    reuse, footprint = metrics._source_reuse(frames)
    assert reuse["pair_frame_samples"] == 12
    assert reuse["spatial_iou_gt_0_5_pair_share"] == 1 / 3
    assert reuse["spatial_iou_gt_0_5_destination_area_share"] == 2 / 3
    # a/b share 3 of 5 indices; a/c's first runs share 2 of 4 (not strictly > .5);
    # b/c's first runs share only 1 of 5.
    assert reuse["temporal_overlap_pair_share"] == 8 / 12
    assert reuse["joint_spatial_temporal_iou_gt_0_5_pair_share"] == 4 / 12
    assert reuse["joint_spatial_temporal_iou_gt_0_5_destination_area_share"] == 2 / 3
    assert reuse["top_10_footprint_share"] == 1
    assert footprint[0, 0] == 8 and footprint[0, 8] == 4 and footprint[3, 0] == 0
    assert reuse["top_sites"][0] == dict(rect=[0, 0, 4, 3], tile_frames=8, footprint_share=2 / 3)


def test_evaluate_d_only(tmp_path, monkeypatch):
    out = tmp_path / "experiment"
    folder = out / "d"
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps(dict(gap=2, render_seconds=3)))
    rows = [dict(frame=i, crops=[[0, 0, 4, 4, 0, 0, 4, i, 0]],
                 dark_iou=.4, light_iou=.9, edge_error=.2) for i in (943, 944)]
    (folder / "frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    for mod in (diag, metrics):
        for key, value in dict(START=943, END=945, WIDTH=4, HEIGHT=4, PIXELS=16).items():
            monkeypatch.setattr(mod, key, value)
    monkeypatch.setattr(metrics, "SOURCE_SIZE", 16)
    monkeypatch.setattr(metrics, "_targets", lambda video: [np.full((4, 1), 240, dtype=np.uint8)] * 2)
    expected_video = out / "v3_d_golden_silhouette_900_1050.mp4"
    validated = []
    monkeypatch.setattr(metrics, "_validate_video", validated.append)
    monkeypatch.setattr(metrics, "_full_range", lambda path: False)
    monkeypatch.setattr(metrics, "_decode", lambda path: nullcontext(BytesIO(bytes([16] * 32))))

    report = metrics.evaluate(tmp_path / "original.mp4", out, modes=("d",))["d"]
    assert validated == [expected_video]
    assert report["frame_944"]["figure_iou"] == .9
    assert report["manifest_means"]["edge_error"] == .2
    assert report["temporal"]["runs"]["mean"] == 2
    assert report["decoded"]["error_rate"] == 0
    assert report["render_cost"]["render_seconds"] == 3
    assert json.loads((out / "d_metrics.json").read_text()) == report
    with Image.open(out / "d_heatmap.png") as heatmap:
        assert heatmap.format == "PNG"
    assert not (out / "a_metrics.json").exists()
    assert metrics.evaluate(None, out, modes=()) == {}
    with pytest.raises(ValueError, match="unknown .* modes"):
        metrics.evaluate(None, out, modes=("unknown",))


def test_default_input_paths_and_benchmark_fallback(tmp_path):
    assert metrics._inputs(tmp_path)["v2"][0].as_posix() == "output/sun_v2/sun_video_900_1050.mp4"
    assert metrics._inputs(tmp_path)["a"][1].as_posix() == "output/sun_v3/fixed_grid"
    assert metrics._inputs(tmp_path)["b"][1].as_posix() == "output/sun_v3/stable_adaptive"
    assert metrics._inputs(tmp_path)["c"][0] == tmp_path / "v3_c_quiet_background_900_1050.mp4"
    cost = metrics._render_cost({"render_seconds": 3}, {"render_seconds": 4, "python_peak_rss_bytes": 42})
    assert cost["render_seconds"] == 3 and cost["python_peak_rss_bytes"] == 42
