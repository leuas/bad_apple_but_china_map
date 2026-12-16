import json
import shutil
import subprocess

import pytest
from PIL import Image

from badapple_china import sun_flow_compare as review


def _rows():
    return [
        dict(frame=frame, crops=[[0, 0, 1280, 960, 7, 8, 128, frame, 0]],
             events=[], flow=[[1, 0, .5, -1, 0, .5]])
        for frame in range(review.START, review.END)
    ]


def _manifest(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_manifest_alignment_and_outgoing_transition(tmp_path):
    rows = _rows()
    path = tmp_path / "frames.jsonl"
    rows[1]["crops"][0][-2] += 3
    _manifest(path, rows)
    frames = review._load_manifest(path)
    box, (clip, _) = next(iter(frames[0][0].items()))
    assert review._transition(box, clip, frames[1][0]) == review.CUT
    assert review._transition(box, clip, {}) == review.GRID
    assert review._transition(box, clip, None) is None
    rows[1]["flow"] = []
    _manifest(path, rows)
    with pytest.raises(ValueError, match=r"frames.jsonl:2: .*one flow"):
        review._load_manifest(path)


def test_flow_thresholds_and_last_frame():
    assert review._unit(.05, 0, .1) == (1, 0)
    assert review._unit(.049, 0, 1) is None
    assert review._unit(4, 0, .09) is None
    panel = Image.new("RGB", review.PANEL, "black")
    box = (0, 0, 1280, 960)
    current = ({box: ((0, 0, 128, 0, 0), [1, 0, 1, -1, 0, 1])}, [])
    following = {box: ((0, 0, 128, 1, 0), [])}
    template, font = review._diagnostic_template(), review._font(24)
    forward = review._diagnostic_frame(template, 900, panel, panel, current, following, font)
    final = review._diagnostic_frame(template, 1049, panel, panel, current, None, font)
    assert forward.getpixel((610, 495)) == (109, 234, 255)  # original points right
    assert forward.getpixel((1310, 495)) == (255, 151, 201)  # solar points left
    assert final.getpixel((1310, 495)) == (0, 0, 0)


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                    reason="FFmpeg and ffprobe required")
def test_compare_exports(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = review.D_ROOT
    e, v = tmp_path / "e", tmp_path / "v"
    folders = d / "d", e / "e4", v / "c"
    for folder, color in zip(folders, ("red", "green", "blue")):
        folder.mkdir(parents=True)
        for frame in review.SAMPLES:
            Image.new("RGB", (1280, 960), color).save(folder / f"main_{frame:05d}.png")
    original = tmp_path / "original.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "color=red:s=64x36:r=30:d=30[a];color=white:s=64x36:r=30:d=5[b];[a][b]concat",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(original),
    ], check=True)
    c = v / "c.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "color=yellow:s=1920x1080:r=30:d=5,drawbox=x=34:y=60:w=1280:h=960:color=blue:t=fill",
        "-f", "lavfi", "-i", "sine=duration=5", "-c:v", "libx264", "-preset", "ultrafast",
        "-c:a", "aac", str(c),
    ], check=True)
    shutil.copyfile(c, e / "e4.mp4")
    shutil.copyfile(c, d / "v3_d_golden_silhouette_900_1050.mp4")
    _manifest(folders[2] / "frames.jsonl", _rows())
    review.compare(original, e, v)
    assert {p.name for p in v.glob("comparison_*.png")} == {
        f"comparison_{frame:05d}.png" for frame in review.SAMPLES
    }
    with Image.open(v / "comparison_00900.png") as still:
        assert still.size == review.CANVAS
        assert still.getpixel((310, 54)) == (255, 0, 0)
        assert max(still.getpixel((982, 582))) < 10  # original keeps its letterbox
        assert min(still.getpixel((982, 700))) > 245  # trim skips the red lead-in
    for path, size in ((e / "e4_main.mp4", (1280, 960)), (v / "c_main.mp4", (1280, 960)),
                       (v / "comparison.mp4", review.CANVAS),
                       (v / "flow_diagnostic.mp4", review.CANVAS)):
        review._check_video(path, size)
