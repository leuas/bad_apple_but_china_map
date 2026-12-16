"""Resume whole-shot plans at encoding checkpoints without resetting the montage."""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .render import FPS
from .weather import START, render
from .weather_data import land
from .weather_hud import BG, CYAN, RULE, WHITE, label
from .weather_match import GRID, H, MIN_HOLD, W, blocks, reversals
from .weather_pacific import trajectory_stats
from .weather_scenes import aggregate, measure

CHUNK = 150
SAMPLES = (900, 944, 1049, 1050, 1262, 1263, 1350, 1515, 1685, 1686, 1799)


@dataclass(frozen=True)
class Segment:
    start: int
    audio_start: float
    samples: tuple = SAMPLES
    continuous: bool = True
    label: str = "CONTINUOUS"
    version: str = "V5"


def _assemble(folder, parts, video, audio_start, count, name, out):
    """Copy H.264 frames and mux the original uninterrupted audio exactly once."""
    manifest = folder / f"{name}.ffconcat"
    manifest.write_text("ffconcat version 1.0\n" + "".join(
        f"file {part.name}/{name}.mp4\nduration {min(CHUNK, count-i*CHUNK)/FPS:.9f}\n"
        for i, part in enumerate(parts)))
    path = out / f"{name}.mp4"
    tmp = out / f"{name}.tmp.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", str(manifest),
                    "-ss", str(audio_start), "-t", str(count/FPS), "-i", str(video),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                    # The concat demuxer offsets frame zero by the discarded AAC priming packet.
                    "-bsf:v", "setts=pts=PTS-STARTPTS:dts=DTS-STARTPTS", "-c:a", "aac",
                    "-b:a", "192k", "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(path)
    return path


def _review(hud, clean, out):
    # Smaller copies for inline playback. Masters above are never re-encoded.
    for path, name in ((hud, "preview"), (clean, "clean")):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path),
                        "-c:v", "libx264", "-threads", "3", "-preset", "fast", "-crf", "21",
                        "-maxrate", "2220k", "-bufsize", "2220k", "-c:a", "copy",
                        "-movflags", "+faststart", str(out / f"{name}.mp4")], check=True)


def _portable(hud, out, count):
    """One complete smaller, syncable review file. Leave the masters at native size."""
    tmp = out / "preview.tmp.mp4"
    # Reserve space for stereo AAC, the container and the VBV buffer.
    rate = int(9_700_000*8*FPS/count/1000) - 80
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(hud),
                    "-vf", "scale=768:432:flags=lanczos", "-c:v", "libx264", "-threads", "3",
                    "-preset", "medium", "-crf", "23", "-maxrate", f"{rate}k", "-bufsize", f"{rate*2}k",
                    "-c:a", "aac", "-b:a", "80k", "-movflags", "+faststart", str(tmp)], check=True)
    _check_video(tmp, count, (768, 432))
    tmp.replace(out / "preview.mp4")


def comparison(source, clean, out):
    """Review decoded master against the original with a shared frame counter."""
    rows = json.loads((out / "encoded.json").read_text())
    base = Image.new("RGB", (1920, 1080), BG)
    label(base, 48, 55, "BAD APPLE!!   /   EARTH WEATHER", 34, WHITE)
    label(base, 48, 139, "ORIGINAL", 21, CYAN)
    label(base, 978, 139, "V5    /    CONTINUOUS", 21, CYAN)
    label(base, 1872, 139, "08 × 08", 21, WHITE, True)
    label(base, 48, 927, "JMA   /   NOAA     •     HIMAWARI-9    AHI     +     VISIBLE RGB", 19)
    ImageDraw.Draw(base).line((48, 994, 1872, 994), RULE, 3)
    tmp = out / "compare.tmp.mp4"
    stream = cv2.VideoCapture(str(clean))
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1920x1080", "-r", str(FPS), "-i", "-", "-i", str(clean),
           "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-c:v", "libx264", "-threads", "3",
           "-preset", "fast", "-crf", "21", "-maxrate", "2220k", "-bufsize", "2220k",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            for i, (rgb, row) in enumerate(zip(source, rows, strict=True)):
                ok, bgr = stream.read()
                if not ok or row["frame"] != START+i:
                    raise ValueError(f"Missing comparison frame {START+i}")
                canvas = base.copy()
                label(canvas, 1872, 62, f"FRAME    {START+i:04}", 25, WHITE, True)
                panels = (Image.fromarray(rgb), Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                for j, panel in enumerate(panels):
                    canvas.paste(panel.resize((892, 669), Image.Resampling.LANCZOS), (48+j*930, 192))
                label(canvas, 1872, 927, f"MATCH   {row['match']:.2f}%    /    MEAN IoU   {row['macro_iou']:.2f}%",
                      20, WHITE, True)
                ImageDraw.Draw(canvas).line((48, 994, 48+1824*(i+1)//len(source), 994), CYAN, 3)
                process.stdin.write(canvas.tobytes())
                if START+i in (944, 1263, 1304, 1686):
                    canvas.save(out / f"compare_{START+i:05}.png")
        if process.returncode:
            raise RuntimeError("Comparison encoding failed")
    finally:
        stream.release()
    _check_video(tmp, len(source), (1920, 1080))
    tmp.replace(out / "compare.mp4")


def _check_video(path, count, size):
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_name,start_time,duration,nb_frames,width,height,r_frame_rate", "-of", "json", str(path),
    ]))["streams"]
    video, audio = streams
    if (video["codec_name"] != "h264" or audio["codec_name"] != "aac"
            or int(video["nb_frames"]) != count or video["r_frame_rate"] != f"{FPS}/1"
            or (video["width"], video["height"]) != size
            or any(abs(float(s["start_time"])) > .001 or abs(float(s["duration"])-count/FPS) > .001
                   for s in streams)):
        raise ValueError(f"Incorrect output format or timing: {path}")


def _report(parts, out, obs, source, plan, clean, *, first=START):
    poses, scans, starts, holds, budgets = plan
    lengths = np.concatenate([np.diff(np.r_[np.flatnonzero(s), len(s)]) for s in starts.T])
    flips = reversals(blocks(source))
    if lengths.min() < MIN_HOLD or np.any(~starts[flips]):
        raise ValueError("Shot duration or reversal invariant violated")
    movements = []
    centers = []
    runs = np.zeros(GRID**2, int)
    used = [set() for _ in runs]
    repeats = 0
    count = 0
    with gzip.open(out / "trajectory.jsonl.gz", "wt", encoding="utf-8") as archive:
        for part in parts:
            with (part / "joint.jsonl").open() as records:
                for line in records:
                    row = json.loads(line)
                    cells = row["cells"]
                    if row["frame"] != first+count or len(cells) != GRID**2:
                        raise ValueError("Missing or repeated output frame")
                    centers.append(len({(c["lon"], c["lat"]) for c in cells}))
                    for cell, c in enumerate(cells):
                        j = scans[count, cell]
                        if (c["scan"] != j or c["utc"] != obs.scans[j]["utc"]
                                or c["start"] != starts[count, cell] or c["hold"] != holds[count, cell]):
                            raise ValueError("Incorrect scan metadata")
                        if starts[count, cell] or scans[count-1, cell] != j:
                            runs[cell] = 0
                            key = (int(j), c["x"], c["y"])
                            repeats += int(key in used[cell])
                            used[cell].add(key)
                        runs[cell] += 1
                        if runs[cell] > c["hold"]:
                            raise ValueError(f"Exceeded scan hold at {row['frame']} cell {cell}")
                        if not starts[count, cell]:
                            old = scans[count-1, cell]
                            if (j-old not in (0, 1) or obs.scans[old]["event"] != c["event"]
                                    or poses[count-1, cell, 4] != poses[count, cell, 4]
                                    or c["motion"][3] > budgets[count, cell]+1e-6):
                                raise ValueError(f"Bad trajectory at {row['frame']} cell {cell}")
                            movements.append(c["motion"])
                    archive.write(line)
                    count += 1
    if count != len(source):
        raise ValueError("Incomplete trajectory")
    rows = measure(clean, source, first)
    sections = [0, *flips, count]
    metrics = dict(
        **aggregate(rows), **trajectory_stats(poses, starts), start=first, stop=first+count,
        frames=count, grid=GRID, cell_size=[W, H], gap=2, fps=FPS, shots=len(lengths),
        hold_frames_min=int(lengths.min()), hold_frames_mean=float(lengths.mean()),
        hold_frames_max=int(lengths.max()), min_centers=min(centers),
        repeated_scan_centers=repeats,
        hold_counts=Counter(holds.ravel().tolist()),
        new_scan_pct=float(100*(np.diff(scans, axis=0)[~starts[1:]] == 1).mean()),
        weather_flow_px=float(np.mean(movements, axis=0)[2]),
        camera_motion_px=float(np.mean(movements, axis=0)[3]),
        cuts_per_frame=starts.sum(1).tolist(), synchronized_cuts=[first+i for i in flips],
        sections=[dict(start=first+a, stop=first+b, **aggregate(rows[a:b]))
                  for a, b in zip(sections, sections[1:])],
        observations_by_event=Counter(obs.scans[j]["event"] for j in scans.flat),
        source_bytes=obs.payload_bytes,
    )
    (out / "encoded.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    (out / "summary.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print("Final metrics:", {k: v for k, v in metrics.items() if isinstance(v, (int, float))}, flush=True)


def deliver(root, video, out, obs, source, plan, folder, *, full=False):
    poses, scans, starts, holds, budgets = plan
    first = 0 if full else START
    if full:
        pts = source.pts
        samples = (0, 285, 444, 944, 1263, 1685, 1686, 2580, 3420, 4905, 5285, len(source)-1)
    else:
        frames = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "frame=best_effort_timestamp_time", "-of", "json", str(video),
        ]))["frames"]
        pts = [float(f["best_effort_timestamp_time"]) for f in frames]
        samples = SAMPLES
    audio_start = float(pts[first])
    features = land(root)
    # Bind the encoding checkpoints to both the source audio/video and the final plan.
    signature = hashlib.sha256(video.read_bytes())
    signature.update((folder / "plan.npz").read_bytes())
    work = folder / signature.hexdigest()[:16]
    work.mkdir(exist_ok=True)
    if min(shutil.disk_usage(work).free, shutil.disk_usage(out).free) < 512 << 20:
        raise OSError("Less than 512 MiB available. The final plan is saved; free space and rerun.")
    parts = []
    carry = None
    for start in range(0, len(source), CHUNK):
        stop = min(start+CHUNK, len(source))
        sl = slice(start, stop)
        path = work / f"part_{start:04}"
        path.mkdir(exist_ok=True)
        marker = path / "complete.json"
        if marker.is_file() and all((path / f).is_file() for f in ("joint.mp4", "joint_clean.mp4", "joint.jsonl")):
            focus, remaining = json.loads(marker.read_text())
        else:
            if full:
                from .weather_full import check_space

                check_space(work, 768)
            print(f"Encoding [{first+start}, {first+stop})", flush=True)
            marker.unlink(missing_ok=True)
            scene = Segment(first+start, float(pts[first+start]), samples=samples,
                            label="FULL LENGTH" if full else "CONTINUOUS")
            # The scene renderer consumes the moving slot of a fixed/moving pair.
            # Broadcast only a view: this study has no separate fixed-camera output.
            pair = np.broadcast_to(poses[sl], (2, *poses[sl].shape))
            focus, remaining = render(
                obs, features, video, path, source[sl], pair, scans[sl], starts[sl],
                pacific=True, holds=holds[sl], budgets=budgets[sl], joint=True, scene=scene, carry=carry)
            tmp = marker.with_suffix(".tmp")
            tmp.write_text(json.dumps([focus, remaining]))
            tmp.replace(marker)
        last = stop-1
        carry = scans[last], poses[last], focus, remaining
        for png in path.glob("*.png"):
            shutil.copyfile(png, out / png.name)
        parts.append(path)
    if full:
        from .weather_full import check_space

        required = sum(p.stat().st_size for part in parts for p in part.glob("*.mp4"))
        check_space(out, 640 + (required >> 20))
    hud, clean = [_assemble(work, parts, video, audio_start, len(source), name, out)
                  for name in ("joint", "joint_clean")]
    _check_video(hud, len(source), (1920, 1080))
    _check_video(clean, len(source), (GRID*W, GRID*H))
    if full:
        _report(parts, out, obs, source, plan, clean, first=first)
        _portable(hud, out, len(source))
        return
    _report(parts, out, obs, source, plan, clean)
    _review(hud, clean, out)
    _check_video(out / "preview.mp4", len(source), (1920, 1080))
    _check_video(out / "clean.mp4", len(source), (GRID*W, GRID*H))
    comparison(source, clean, out)
