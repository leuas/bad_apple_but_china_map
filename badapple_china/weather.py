"""V6-A Earth Weather: shared rendering, metrics and short previews."""
from __future__ import annotations

import hashlib
import json
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path

import cv2
import faiss
import numpy as np
from PIL import Image

from .render import FPS
from .weather_data import Observations, land, load
from .weather_hud import Dashboard, compare, pacific_compare
from .weather_match import GRID, H, THRESHOLD, W, crop, match, matrix

START, FRAMES = 900, 150
WALL = [(630, 300), (1280, 305), (1635, 690), (425, 960), (915, 1055),
        (1510, 1180), (400, 1490), (970, 1490), (1600, 1760)]


def originals(video: Path, start=START, count=FRAMES):
    # Select by decoded ordinal, not by seeking to 30 s: this MP4 has a nonzero video PTS.
    filters = f"trim=start_frame={start}:end_frame={start + count},scale=512:384"
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(video), "-vf", filters, "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    return np.frombuffer(raw, np.uint8).reshape(count, 384, 512, 3)


@contextmanager
def encode(path: Path, video: Path, size=(1920, 1080), *, gray=False, crf=16, audio_start=None, count=FRAMES):
    if video.resolve() == path.resolve():
        raise ValueError("Output would overwrite source")
    if audio_start is None:
        pts = float(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=start_time",
            "-of", "csv=p=0", str(video),
        ]))
        audio_start = pts + START / FPS
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-s", f"{size[0]}x{size[1]}",
           "-pix_fmt", "gray" if gray else "rgb24", "-r", str(FPS), "-i", "-",
           "-ss", str(audio_start), "-t", str(count / FPS), "-i", str(video),
           "-map", "0:v", "-map", "1:a:0", "-c:v", "libx264", "-crf", str(crf), "-preset", "fast",
           "-threads", "3", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
           "-movflags", "+faststart", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        try:
            yield process.stdin
        except BaseException:
            process.terminate()
            raise
    if process.returncode:
        raise RuntimeError(f"FFmpeg failed writing {path}")


def wall(image):
    tiles = np.stack([image[y-180:y+180, x-320:x+320] for x, y in WALL])
    tiles[:, [0, -1], :] = tiles[:, :, [0, -1]] = 0
    return tiles.reshape(3, 3, 360, 640).transpose(0, 2, 1, 3).reshape(1080, 1920)


def inspect_wall(obs: Observations):
    report = {"centers_xy": WALL, "size": [640, 360], "speeds": {}}
    # Compare equal real intervals at different playback speeds without interpolation.
    frames = [wall(image) for image in obs.images[:FRAMES]]
    report["luma_p05_p95"] = np.percentile(frames[0], [5, 95]).tolist()
    report["mean_luma_first_last"] = [float(f.mean()) for f in (frames[0], frames[-1])]
    for stride in (1, 2, 4):
        diff, cross, flow = [], [], []
        for i in range(0, len(frames) - stride, 4):
            a, b = frames[i], frames[i + stride]
            diff.append(cv2.absdiff(a, b).mean())
            cross.append(((a >= 128) != (b >= 128)).mean())
            v = cv2.calcOpticalFlowFarneback(a[360:720, 640:1280], b[360:720, 640:1280],
                                           None, .5, 3, 21, 3, 5, 1.2, 0)
            flow.append(np.linalg.norm(v, axis=-1).mean())
        report["speeds"][stride] = dict(
            mean_speed=float(np.diff(obs.seconds[:len(frames):stride]).mean() * FPS),
            mean_abs_change=float(np.mean(diff)), threshold_crossings=float(np.mean(cross)),
            center_flow_px=float(np.mean(flow)))
    return report


def render_walls(obs, video, out):
    report = inspect_wall(obs)
    report["movies"] = {}
    for hold in (1, 2):
        name = f"wall_{900 // hold}x.mp4"
        ids = np.arange(FRAMES) // hold
        with encode(out / name, video, gray=True, crf=21) as sink:
            for i in ids:
                sink.write(wall(obs.images[i]).tobytes())
        report["movies"][name] = dict(scan_indices=ids.tolist(),
                                      mean_speed=float(np.diff(obs.seconds[ids]).mean() * FPS))
    cv2.imwrite(str(out / "wall.png"), wall(obs.images[0]))
    (out / "wall.json").write_text(json.dumps(report, indent=2))


MODES = ("fixed", "moving")
SAMPLES = (900, 944, 974, 1010, 1049)
SIZE = (GRID*W, GRID*H)


def sheet(tiles):
    channels = tiles.shape[3:]
    return tiles.reshape(GRID, GRID, H, W, *channels).swapaxes(1, 2).reshape(*SIZE[::-1], *channels)


def luminance(tiles):
    if tiles.ndim == 3:
        return tiles
    return cv2.cvtColor(tiles.reshape(-1, W, 3), cv2.COLOR_RGB2GRAY).reshape(-1, H, W)


def evaluate(tiles, original):
    reference = cv2.resize(cv2.cvtColor(original, cv2.COLOR_RGB2GRAY), SIZE, interpolation=cv2.INTER_LINEAR)
    target = reference < 128
    actual = sheet(tiles) < THRESHOLD
    union = np.count_nonzero(target | actual)
    band = cv2.morphologyEx(target.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((13, 13), np.uint8)) > 0
    error = target != actual
    return dict(match_pct=100 * (1 - float(error.mean())),
                dark_iou_pct=100 * np.count_nonzero(target & actual) / union if union else 100.,
                edge_error_pct=100 * float(error[band].mean()) if band.any() else None)


def motion(images, scan, previous, current, old_pose, pose, *, advanced=None):
    """A(t-1,P0) → B(t,P0) → C(t,P1); measure natural and camera changes separately."""
    stationary = luminance(np.stack([crop(images[j], p) for j, p in zip(scan, old_pose)]))
    weather = np.abs(previous.astype(np.int16) - stationary).mean((1, 2))
    camera = np.abs(current.astype(np.int16) - stationary).mean((1, 2))
    # Estimate cloud displacement at a fixed viewpoint. Flow is never used for rendering.
    flow = []
    for i, (before, after) in enumerate(zip(previous, stationary)):
        if advanced is not None and not advanced[i]:
            flow.append(0.)
            continue
        v = cv2.calcOpticalFlowFarneback(before, after, None, .5, 3, 17, 3, 5, 1.2, 0)
        flow.append(cv2.magnitude(v[..., 0], v[..., 1]).mean())
    # Reproject a lattice through the old and new rigid cameras (including zoom and roll).
    points = np.indices((6, 8))[::-1].reshape(2, -1) * 20 + 9.5
    mat = matrix(pose)
    delta = (matrix(old_pose) - mat) @ np.vstack([points, np.ones(48)])
    displacement = np.linalg.norm(delta, axis=1).mean(1) / pose[:, 2]
    return np.column_stack([weather, camera, flow, displacement])


def render_pacific_wall(obs, video, out, *, flow=False):
    if flow:
        from .weather_flow import wall_frame

        report = dict(center=[448, 448], crop_size=[896, 504], indexing="row-major cells")
    else:
        from .weather_pacific import WALL_CENTERS, wall_frame

        report = dict(centers=WALL_CENTERS, crop_size=[416, 234], indexing="rows")

    indices = []
    with encode(out / "wall.mp4", video, crf=22) as sink:
        for i in range(FRAMES):
            frame, ids = wall_frame(obs, i, FRAMES)
            if i == 0:
                Image.fromarray(frame).save(out / "wall.png")
            indices.append(ids)
            sink.write(frame.tobytes())
    speeds = (obs.seconds[indices[-1]] - obs.seconds[indices[0]]) * FPS / (FRAMES-1)
    report["scans_by_cell" if flow else "scans_by_row"] = indices
    report["mean_speeds"] = speeds.tolist()
    (out / "wall.json").write_text(json.dumps(report))


def _summary(rows, movement, starts, phases):
    lengths = np.concatenate([np.diff(np.r_[np.flatnonzero(s), len(s)]) for s in starts.T])
    values = np.concatenate(movement)
    metrics = {}
    for key in rows[0]:
        present = [row[key] for row in rows if row[key] is not None]
        metrics[key] = float(np.mean(present)) if present else None
    return dict(**metrics, shots=len(lengths), cuts_max_per_frame=int(starts[1:].sum(1).max()),
                hold_frames_min=int(lengths.min()), hold_frames_median=float(np.median(lengths)),
                hold_frames_mean=float(lengths.mean()), hold_frames_max=int(lengths.max()),
                hold_seconds_mean=float(lengths.mean()/FPS), scan_phases=phases.tolist(),
                weather_mae=float(values[:, 0].mean()), camera_mae=float(values[:, 1].mean()),
                weather_flow_px=float(values[:, 2].mean()), camera_motion_px=float(values[:, 3].mean()),
                frames=rows)


def render(obs, features, video, out, source, plans, scans, starts, *, pacific=False, holds=None, budgets=None,
           joint=False, scene=None, carry=None):
    flow = holds is not None
    modes = MODES
    if pacific:
        from .weather_pacific import HOLD, MODES as pacific_modes, trajectory_stats

        modes = ("fixed", "joint" if joint else "flow") if flow else pacific_modes
    start, samples, audio_start = START, SAMPLES, None
    if scene is not None:
        start, samples, audio_start = scene.start, scene.samples, scene.audio_start
        # Scene studies only encode the moving plan.
        modes, plans = ("joint",), plans[1:]
    hud = Dashboard(features, pacific=pacific, flow=flow)
    summary = dict(source=video.name, source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                   start=start, stop=start+len(source), grid=GRID, cell_size=[W, H], gap=2, fps=FPS,
                   threshold=THRESHOLD, bytes=obs.payload_bytes if pacific else sum(s["bytes"] for s in obs.scans))
    metrics = [[] for _ in modes]
    movement = [[] for _ in modes]
    previous = [None] * len(modes)
    focus_until = 0
    if carry is not None:
        prev_scan, prev_pose, focus, focus_until = carry
        previous[0] = luminance(np.stack([crop(obs.images[j], p) for j, p in zip(prev_scan, prev_pose)]))
    if pacific:
        from collections import Counter

        summary["observations_by_event"] = Counter(obs.scans[j]["event"] for j in scans.flat)
        if flow:
            summary["cells_by_hold"] = Counter(holds.ravel().tolist())
            summary["new_scan_pct"] = 100 * float((np.diff(scans, axis=0)[~starts[1:]] == 1).mean())
        else:
            summary["hold_per_scan"] = HOLD
        lon, lat = obs.coordinates(plans[..., 0], plans[..., 1], np.broadcast_to(scans, plans.shape[:3]))
    else:
        lon, lat = obs.coordinates(plans[..., 0], plans[..., 1])
    coords = np.stack([lon, lat], axis=-1)
    timing = dict(audio_start=audio_start, count=len(source))
    with ExitStack() as stack:
        sinks = [stack.enter_context(encode(out / f"{m}.mp4", video, **timing)) for m in modes]
        clean = [stack.enter_context(encode(out / f"{m}_clean.mp4", video, SIZE, gray=not flow and m!="color", **timing))
                 for m in modes]
        if scene is None:
            comparison = stack.enter_context(encode(out / "compare.mp4", video, **timing))
        records = [stack.enter_context((out / f"{m}.jsonl").open("w")) for m in modes]
        for i, (rgb, scan) in enumerate(zip(source, scans)):
            frame = start+i
            original = Image.fromarray(rgb)
            panels = []
            for k, mode in enumerate(modes):
                pose = plans[k, i]
                if mode == "color":
                    # The color control is the very same crop used to compute smooth luma.
                    if modes[k-1] != "smooth" or not np.array_equal(pose, plans[k-1, i]):
                        raise ValueError("The two color controls must share a camera")
                    tiles = raw_tiles
                    metrics[k].append(metrics[k-1][-1])
                    movement[k] = movement[k-1]
                else:
                    raw_tiles = np.stack([crop(obs.images[j], p) for j, p in zip(scan, pose)])
                    tiles = luminance(raw_tiles)
                    metrics[k].append(evaluate(tiles, rgb))
                    delta = np.full((64, 4), np.nan)
                    if (i or carry is not None) and not starts[i].all():
                        valid = ~starts[i]
                        prior_pose = plans[k, i-1] if i else prev_pose
                        prior_scan = scans[i-1] if i else prev_scan
                        delta[valid] = motion(obs.images, scan[valid], previous[k][valid], tiles[valid],
                                              prior_pose[valid], pose[valid],
                                              advanced=scan[valid] != prior_scan[valid] if carry is not None else None)
                        movement[k].append(delta[valid])
                    previous[k] = tiles
                if flow:
                    tiles = raw_tiles
                # Keep a continuous close-up, but don't require a full second of uniform cloud.
                if k == 0 and i == focus_until:
                    remaining = 1 + (~starts[i+1:i+FPS]).cumprod(0).sum(0)
                    contrast = luminance(tiles).std((1, 2))
                    focus = int(np.argmax(contrast * np.minimum(remaining / 15, 1)))
                    focus_until = i + int(remaining[focus])
                cells = []
                for cell, (j, p, xy) in enumerate(zip(scan, pose, coords[k, i])):
                    if pacific:
                        # Nominal local rate over a full hold, never a time difference across events.
                        first = j == 0 or obs.scans[j-1]["event"] != obs.scans[j]["event"]
                        end = j+1 if first else j
                        hold = int(holds[i, cell]) if flow else HOLD
                        speed = FPS * (obs.seconds[end]-obs.seconds[end-1]) / hold
                    else:
                        speed = FPS * (obs.seconds[j]-obs.seconds[j-1] if i else obs.seconds[j+1]-obs.seconds[j])
                    cells.append(dict(scan=int(j), utc=obs.scans[j]["utc"], speed=round(float(speed), 2),
                                      start=bool(starts[i, cell]), x=p[0], y=p[1], scale=p[2],
                                      angle_deg=p[3], mirror=bool(p[4] < 0), lon=xy[0], lat=xy[1],
                                      motion=None if starts[i, cell] else delta[cell].tolist()))
                    if pacific:
                        cells[-1]["event"] = obs.scans[j]["event"]
                    if flow:
                        cells[-1].update(hold=hold, camera_budget=float(budgets[i, cell]) if mode != "fixed" else 0.)
                records[k].write(json.dumps(dict(frame=frame, focus=focus, cells=cells)) + "\n")
                sample = Image.fromarray(tiles[focus])
                displayed = tiles.copy()
                displayed[:, [0, -1], :] = displayed[:, :, [0, -1]] = 0
                panel = Image.fromarray(sheet(displayed))
                panels.append(panel)
                title = mode if scene is None else f"{scene.version}   /   {scene.label}"
                canvas = hud.compose(panel, original, frame, title, sample, coords[k, i], focus,
                                     cells[focus], cells[focus]["speed"])
                sinks[k].write(canvas.tobytes())
                clean[k].write(panel.tobytes())
                if frame in samples:
                    canvas.save(out / f"{mode}_{frame:05}.png")
                    panel.save(out / f"{mode}_clean_{frame:05}.png")
            if scene is not None:
                continue
            current = [rows[-1] for rows in metrics]
            if pacific and not flow:
                triptych = pacific_compare(original, panels, frame, current)
            else:
                triptych = compare(original, panels, frame, current, flow=flow, joint=joint)
            comparison.write(triptych.tobytes())
            if frame in samples:
                triptych.save(out / f"compare_{frame:05}.png")
    if scene is not None and getattr(scene, "continuous", False):
        return focus, focus_until - len(source)
    for k, mode in enumerate(modes):
        summary[mode] = _summary(metrics[k], movement[k], starts, scans[0])
        if pacific:
            summary[mode].update(trajectory_stats(plans[k], starts))
        print(mode, {key: v for key, v in summary[mode].items() if not isinstance(v, list)})
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


def compare_versions(video, source, baseline, out, *, joint=False):
    """Compare existing RGB previews without regenerating earlier versions."""
    modes = ("flow", "joint") if joint else ("color", "flow")
    name = "v3_vs_v4" if joint else "v2_vs_v3"
    paths = [folder / f"{mode}_clean.mp4" for folder, mode in zip((baseline, out), modes)]
    reports = [json.loads((p.parent / "summary.json").read_text()) for p in paths]
    if reports[0]["source_sha256"] != reports[1]["source_sha256"]:
        raise ValueError("Weather previews do not use the same source")
    with ExitStack() as stack:
        streams = [cv2.VideoCapture(str(p)) for p in paths]
        for stream in streams:
            stack.callback(stream.release)
        sink = stack.enter_context(encode(out / f"{name}.mp4", video))
        diagnostics = []
        for i, rgb in enumerate(source):
            panels = []
            for path, stream in zip(paths, streams):
                ok, bgr = stream.read()
                if not ok:
                    raise ValueError(f"Cannot decode frame {i} in {path}")
                panels.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            metrics = [report[m]["frames"][i] for report, m in zip(reports, modes)]
            if joint:
                from .weather_joint import diagnostics_frame

                diagnostics.append(diagnostics_frame(rgb, panels))
            canvas = compare(Image.fromarray(rgb), panels, START+i, metrics, flow=True, versions=True, joint=joint)
            if START+i == 944:
                canvas.save(out / f"{name}_00944.png")
            sink.write(canvas.tobytes())
    if joint:
        from .weather_joint import summarize_diagnostics

        (out / "diagnostics.json").write_text(json.dumps(summarize_diagnostics(diagnostics), indent=2,
                                                         allow_nan=False))


def weather_video(root: Path, video: Path, out: Path, *, wall_only=False, pacific=False, flow=False, joint=False):
    if not video.is_file():
        raise FileNotFoundError(f"Provide the original local 30 fps MP4 with --source-video: {video}")
    out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(2)
    faiss.omp_set_num_threads(3)
    flow = flow or joint
    pacific = pacific or flow
    if pacific:
        from .weather_ahi import EVENTS, FLOW_EVENTS, load_pacific
        from .weather_pacific import compare_encoded, match_pacific

        obs = load_pacific(root, FLOW_EVENTS if flow else EVENTS)
    else:
        obs = load(root)
    obs.write_manifest(out)
    if pacific:
        print("Rendering Himawari-9 wall", flush=True)
        render_pacific_wall(obs, video, out, flow=flow)
    else:
        print("Rendering 3×3 GOES-16 walls", flush=True)
        render_walls(obs, video, out)
    if wall_only:
        return
    source = originals(video)
    print("Searching continuous weather shots", flush=True)
    holds = budgets = None
    if flow:
        from .weather_flow import match_flow

        plans, scans, starts, holds, budgets = match_flow(source, obs.images, joint=joint)
    else:
        matcher = match_pacific if pacific else match
        plans, scans, starts = matcher(source, obs.images)
    print("Rendering 8×8 previews", flush=True)
    render(obs, land(root), video, out, source, plans, scans, starts,
           pacific=pacific, holds=holds, budgets=budgets, joint=joint)
    if pacific:
        if flow:
            compare_encoded(out, source, ("fixed", "joint" if joint else "flow"))
            baseline = out.parent / ("weather_v3" if joint else "weather_v2")
            previous = "flow_clean.mp4" if joint else "color_clean.mp4"
            if (baseline / previous).exists() and (baseline / "summary.json").exists():
                compare_versions(video, source, baseline, out, joint=joint)
        else:
            compare_encoded(out, source)
