"""Resumable Ocean B1 production and the identical, time-limited benchmark."""

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
from itertools import islice
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

from .ocean import assemble, dashboard, focus_cells, metrics, mosaic, trace
from .ocean_match import Shot
from .ocean_planner import Planner, handoff
from .ocean_search import metal_available
from .ocean_shapes import INDEX
from .ocean_sources import COUNT, FPS, audit, read_video

STRIDE = COUNT - FPS  # one second of lookahead beyond each committed part
OUTPUTS = {"b1": (1920, 1080), "b1_main": (1280, 960)}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def publish_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def timestamps(source):
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                   "-show_entries", "frame=pts_time", "-of", "json", str(source)])
    pts = [float(row["pts_time"]) for row in json.loads(raw)["frames"]]
    if len(pts) < 3 or not np.allclose(np.subtract(pts, pts[0]), np.arange(len(pts))/FPS, atol=.002, rtol=0):
        raise ValueError("Ocean production needs a 30 fps source with at least three frames")
    return pts


def segments(count):
    """Commit the whole remaining window at EOF; never create a tiny tail."""
    start = 0
    while start < count:
        end = count if count-start <= COUNT else start+STRIDE
        yield start, end
        start = end


def codec_args(codec):
    if codec == "videotoolbox":
        return ["-c:v", "h264_videotoolbox", "-allow_sw", "0", "-b:v", "20M"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-threads", "4", "-crf", "16"]


def encode_command(codec, paths):
    # Render the HUD once. Its exact left-hand RGB rectangle is the clean
    # master; take it before either stream undergoes YUV conversion.
    args = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "1920x1080", "-r", str(FPS), "-i", "-",
            "-filter_complex", "[0:v]split[hud][left];[left]crop=1280:960:40:60[main]"]
    for stream, path in zip(("[hud]", "[main]"), paths, strict=True):
        args += ["-map", stream, *codec_args(codec), "-bf", "0", "-pix_fmt", "yuv420p", "-an"]
        args += ["-f", "null", "-"] if path is None else [str(path)]
    return args


def resolve_encoder(request):
    if request == "x264":
        return request
    if sys.platform == "darwin":
        result = subprocess.run(encode_command("videotoolbox", [None, None]), input=bytes(1920*1080*3),
                                capture_output=True)
        if not result.returncode:
            return "videotoolbox"
        reason = result.stderr.decode(errors="replace").splitlines()
        reason = reason[0] if reason else "probe failed"
    else:
        reason = "requires macOS"
    if request == "videotoolbox":
        raise RuntimeError(f"VideoToolbox unavailable: {reason}")
    print(f"VideoToolbox unavailable ({reason}); using x264.", flush=True)
    return "x264"


@contextmanager
def video_pair(codec, paths):
    with subprocess.Popen(encode_command(codec, paths), stdin=subprocess.PIPE) as process:
        try:
            yield process.stdin
            process.stdin.close()
        except BaseException:
            if process.poll() is None:
                process.terminate()
            raise
    if process.returncode:
        raise RuntimeError(f"{codec} failed; this segment was not committed")


def verify_video(path, size, count, audio=False):
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_name,width,height,nb_frames,avg_frame_rate,duration", "-of", "json", str(path)
    ]))["streams"]
    video = streams[0]
    if (video["codec_name"] != "h264" or (video["width"], video["height"]) != size
            or int(video["nb_frames"]) != count or video["avg_frame_rate"] != f"{FPS}/1"
            or abs(float(video["duration"])-count/FPS) > .002):
        raise ValueError(f"Invalid rendered video: {path}")
    if audio and (len(streams) != 2 or streams[1]["codec_name"] != "aac"
                  or abs(float(streams[1]["duration"])-count/FPS) > .03):
        raise ValueError(f"Invalid rendered audio: {path}")


def restore_carry(state):
    carry = []
    for record, age, length in state:
        shot = Shot(**{**record, "positions": tuple(map(tuple, record["positions"]))})
        carry.append((shot, age, length))
    return carry


def valid_part(folder, start, stop, parent):
    try:
        state = json.loads((folder/"done.json").read_text())
        if (state["start"], state["stop"], state["parent"]) != (start, stop, parent):
            return None
        for file in ("tracks.json", "b1.mp4", "b1_main.mp4"):
            if digest(folder/file) != state["hashes"][file]:
                return None
        if not all(isinstance(state[k], (float, int)) and state[k] >= 0
                   for k in ("match_s", "replay_s", "encode_s")):
            return None
        if len(state["carry"]) not in (0, 64) or not isinstance(state["backend"], dict):
            return None
        restore_carry(state["carry"])
        return state
    except (KeyError, OSError, ValueError, TypeError):
        return None


def encode_part(folder, planner, records, data, frames, pts, start, stop, carry, number, codec, parent):
    timer = time.monotonic()
    plan, target = planner.plan(frames, carry, number)
    n = stop-start
    next_carry = [(asdict(shot), age, length) for shot, age, length in handoff(plan, n)]
    plan = plan[:n]
    focus = focus_cells(plan, target[:n])
    trace(plan, focus, records, pts[start:stop], folder/"tracks.json", start=start)
    matched = time.monotonic()
    print(f"  Matched {n} frames in {matched-timer:.1f}s; replaying native crops…", flush=True)
    tiles, locator = assemble(data, records, {"b1": plan}, {"b1": focus})
    report = metrics(plan, tiles["b1"], target[:n], records)
    # The original preview does not count the first frame as a cut.
    if start:
        report["cuts"] += sum(age == 0 for _, age in plan[0])
    replayed = time.monotonic()
    paths = [folder/f"{name}.mp4" for name in OUTPUTS]
    with video_pair(codec, paths) as stream:
        for t, row in enumerate(plan):
            main = mosaic(tiles["b1"][t])
            cell = focus[t]
            image = dashboard(main, frames[t], "b1", start+t, row, cell,
                              tiles["b1"][t, cell], locator["b1"][t], records, pts[start+t],
                              start=0, count=len(pts))
            stream.write(image.tobytes())
    for path, size in zip(paths, OUTPUTS.values()):
        verify_video(path, size, n)
    state = dict(start=start, stop=stop, parent=parent, carry=next_carry, backend=planner.backends(),
                 encoder=codec, match_s=matched-timer, replay_s=replayed-matched,
                 encode_s=time.monotonic()-replayed, cuts=report["cuts"],
                 agreement=report["binary_agreement"], contour=report["contour_agreement"],
                 hashes={p.name: digest(p) for p in [*paths, folder/"tracks.json"]})
    publish_json(folder/"done.json", state)
    return state


def finish(output, parts, source, pts):
    """Join video losslessly; trim and encode the source audio only once."""
    for name, size in OUTPUTS.items():
        listing = output/f"{name}.ffconcat"
        listing.write_text("ffconcat version 1.0\n"+"".join(f"file parts/{i:04d}/{name}.mp4\n" for i in range(parts)))
        tmp = output/f"{name}.partial.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "1", "-i", str(listing),
                        "-ss", str(pts[0]), "-i", str(source), "-map", "0:v", "-map", "1:a:0",
                        "-c:v", "copy", "-af", f"apad,atrim=duration={len(pts)/FPS:.9f}",
                        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(tmp)], check=True)
        verify_video(tmp, size, len(pts), audio=True)
        tmp.replace(output/f"{name}.mp4")
    # Stream one segment at a time rather than loading 420k crop records.
    tmp = output/"tracks.tmp"
    with tmp.open("w") as f:
        f.write("[")
        for i in range(parts):
            if i:
                f.write(",")
            f.write((output/"parts"/f"{i:04d}"/"tracks.json").read_text()[1:-1])
        f.write("]\n")
    tmp.replace(output/"b1_tracks.json")


def render_full(data, output, source, *, benchmark=False, resume=False, backend="auto", encoder="auto"):
    started = time.monotonic()
    config_path = output/"run.json"
    if (config_path.exists() or (output/"parts").exists()) and not resume:
        raise FileExistsError("Use --resume for the existing render, or choose another --output-dir")
    if not source.is_file() or not all((data/name).is_file() for name in (INDEX, "library_v2.npz")):
        raise FileNotFoundError("Need the original, ocean-video --wall-only and ocean-shapes catalogues")
    if backend == "metal" and not metal_available():
        raise RuntimeError("No usable Metal device. Install .[ocean,ocean-metal] and run with GPU access.")
    codec = resolve_encoder(encoder)
    pts = timestamps(source)
    full_count = len(pts)
    if benchmark:
        pts = pts[:15*FPS]
    records = audit(data, output)
    config = dict(version=1, source=digest(source), frames=len(pts), benchmark=benchmark,
                  sources=[r["sha256"] for r in records], catalogues=[digest(data/p) for p in (INDEX, "library_v2.npz")],
                  backend=backend, encoder=codec, stride=STRIDE, window=COUNT)
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Incompatible source, catalogue, mode or encoder. Use a new --output-dir.")
    publish_json(config_path, config)
    parent = digest(config_path)
    parts = list(segments(len(pts)))
    planner, carry, states = None, [], []
    frames, stream = [], None
    init_s = 0.
    for i, (start, stop) in enumerate(parts):
        folder = output/"parts"/f"{i:04d}"
        state = valid_part(folder, start, stop, parent) if resume else None
        if state and bool(state["carry"]) != (stop < len(pts)):
            state = None
        if state is None:
            # Never splice an older suffix onto a newly planned trajectory.
            resume = False
            folder.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(output).free < 512*1024**2:
                raise OSError("Less than 512 MiB free. Free space and continue with --resume.")
            if planner is None:
                print(f"{len(pts)} frames, {len(parts)} parts, H.264: {codec}. Preparing search…", flush=True)
                planner = Planner(data, records, backend)
                stream = islice(read_video(source), start, len(pts))
                init_s = time.monotonic()-started
            frames.extend(cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in islice(stream, COUNT-len(frames)))
            if len(frames) != min(COUNT, len(pts)-start) or any(f.shape[0]*4 != f.shape[1]*3 for f in frames):
                raise ValueError("Expected all source frames in 4:3")
            print(f"Part {i+1}/{len(parts)}: [{start}, {stop})", flush=True)
            state = encode_part(folder, planner, records, data, frames, pts, start, stop, carry, i, codec, parent)
            frames = frames[stop-start:]
        else:
            print(f"Verified part {i+1}/{len(parts)}: [{start}, {stop})", flush=True)
        carry = restore_carry(state["carry"])
        parent = digest(folder/"done.json")
        states.append(state)
        seconds = sum(s[k] for s in states for k in ("match_s", "replay_s", "encode_s"))
        eta = seconds/stop*(len(pts)-stop)
        print(f"{stop}/{len(pts)} ({stop/len(pts):.1%})  elapsed {time.monotonic()-started:.0f}s  "
              f"ETA {eta/60:.1f} min  {state['backend']}", flush=True)
    del planner
    # Keep original timing evidence when re-verifying an already finished job.
    prior = {}
    if resume and (output/"report.json").exists():
        try:
            report = json.loads((output/"report.json").read_text())
            if report["frames"] == len(pts) and report["parts"] == len(parts):
                prior = report
            for name, size in OUTPUTS.items():
                verify_video(output/f"{name}.mp4", size, len(pts), audio=True)
            if all(digest(output/name) == report["hashes"][name] for name in ("b1.mp4", "b1_main.mp4", "b1_tracks.json")):
                print(f"Already complete: {output}", flush=True)
                return
        except (subprocess.CalledProcessError, ValueError, KeyError, OSError):
            pass
    finish(output, len(parts), source, pts)
    report = dict(frames=len(pts), original_frames=full_count, parts=len(parts), encoder=codec,
                  hashes={name: digest(output/name) for name in ("b1.mp4", "b1_main.mp4", "b1_tracks.json")},
                  wall_s=prior.get("wall_s", time.monotonic()-started),
                  initialization_s=prior.get("initialization_s", init_s), parts_s=seconds,
                  projected_full_parts_s=seconds*full_count/len(pts),
                  breakdown=[{k: v for k, v in s.items() if k not in ("carry", "hashes", "parent")} for s in states])
    publish_json(output/"report.json", report)
    print(f"Finished {output} in {report['wall_s']:.1f}s; projected full parts: "
          f"{report['projected_full_parts_s']/3600:.2f} hours", flush=True)
