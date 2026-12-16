"""Versioned Earth Weather studies with fixed intervals and one shared AHI atlas."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import faiss
import numpy as np
from PIL import Image, ImageDraw

from .render import FPS
from .weather import SIZE, encode, originals, render
from .weather_ahi import FLOW_EVENTS, load_pacific
from .weather_data import land
from .weather_flow import match_flow
from .weather_hud import BG, CYAN, RULE, WHITE, label
from .weather_joint import diagnostics_frame
from .weather_match import GRID, H, THRESHOLD, W, blocks, reversals

COUNT = 3 * FPS
SCENES = (
    ("white", "WHITE BACKGROUND", 240),
    ("black", "BLACK BACKGROUND", 2535),
    ("motion", "FAST MOTION", 5240),
    ("inversion", "POLARITY FLIP", 1641),
    ("group", "THREE FIGURES", 3375),
    ("detail", "HAIR AND CHAIN", 4860),
)


@dataclass(frozen=True)
class Scene:
    key: str
    label: str
    start: int
    audio_start: float
    version: str = "V4"

    @property
    def samples(self):
        return (self.start, self.start+COUNT//2-1, self.start+COUNT//2, self.start+COUNT-1)


def scenes(video, *, adaptive=False):
    # Absolute frame ordinals matter for the one-frame polarity reversal. Do
    # not approximate audio offsets using timestamps rounded to whole seconds.
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp_time", "-of", "json", str(video),
    ])
    frames = json.loads(probe)["frames"]
    if len(frames) < max(start for _, _, start in SCENES) + COUNT:
        raise ValueError("The six-scene test requires the complete original 30 fps video")
    return [Scene(key, label, start, float(frames[start]["best_effort_timestamp_time"]), "V5" if adaptive else "V4")
            for key, label, start in SCENES]


def overlap(target, actual):
    """IoU of both polarities, excluding an absent class from the macro average."""
    def iou(a, b):
        union = np.count_nonzero(a | b)
        return 100 * np.count_nonzero(a & b) / union if union else None

    dark, light = iou(target, actual), iou(~target, ~actual)
    return dict(dark_iou=dark, light_iou=light,
                macro_iou=float(np.mean([v for v in (dark, light) if v is not None])))


def measure(clean, source, start):
    """Evaluate the encoded clean panels without treating the gutters as weather."""
    visible = np.ones(SIZE[::-1], bool)
    visible[::H] = visible[H-1::H] = False
    visible[:, ::W] = visible[:, W-1::W] = False
    rows = []
    stream = cv2.VideoCapture(str(clean))
    try:
        for i, rgb in enumerate(source):
            ok, bgr = stream.read()
            if not ok or bgr.shape[:2] != visible.shape:
                raise ValueError(f"Missing or malformed frame {i} in {clean}")
            luma = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            target = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), SIZE) < THRESHOLD
            band = cv2.morphologyEx(target.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((13, 13), np.uint8))
            edge = visible & (band != 0)
            dark = luma < THRESHOLD
            wrong = target != dark
            diag, = diagnostics_frame(rgb, [Image.fromarray(luma)])
            row = dict(frame=start+i, **overlap(target[visible], dark[visible]), **diag,
                       match=100*(1-float(wrong[visible].mean())),
                       edge_error=100*float(wrong[edge].mean()) if edge.any() else None)
            if i:
                row["target_change"] = 100*float((target != prev_target)[visible].mean())
                row["output_change"] = 100*float((dark != prev_dark)[visible].mean())
            prev_target, prev_dark = target, dark
            rows.append(row)
        if stream.read()[0]:
            raise ValueError(f"Too many frames in {clean}")
    finally:
        stream.release()
    return rows


def aggregate(rows):
    stats = {}
    for key in ("dark_iou", "light_iou", "macro_iou", "match", "edge_error"):
        values = [r[key] for r in rows if r[key] is not None]
        stats[key] = float(np.mean(values)) if values else None
    for key in ("details", "breaks", "contour_breaks"):
        errors, count = np.sum([row[key] for row in rows], axis=0)
        stats[key] = float(100*errors/count) if count else None
    for name, window in (("white_first", rows[:15]), ("white_last", rows[-15:])):
        white = [r["white"] for r in window if r["white"] is not None]
        stats[name] = float(np.mean(white)) if white else None
    worst = min(rows, key=lambda row: row["macro_iou"])
    stats.update(worst_frame=worst["frame"], worst_macro_iou=worst["macro_iou"])
    return stats


def audit(folder, scene, scans):
    """Check the exported paths, not just internal plans, for every rendered cut."""
    records = [json.loads(line) for line in (folder / "joint.jsonl").read_text().splitlines()]
    if len(records) != COUNT:
        raise ValueError(f"Incomplete record for {scene.key}")
    previous = {}
    cursor = {}
    run = {}
    cuts = []
    for i, record in enumerate(records):
        cells = record["cells"]
        if record["frame"] != scene.start+i or len(cells) != GRID**2:
            raise ValueError(f"Bad frame or grid at {scene.key}:{i}")
        cuts.append(sum(c["start"] for c in cells))
        for cell, c in enumerate(cells):
            if not 0 <= c["scan"] < len(scans) or c["hold"] not in (1, 2, 3):
                raise ValueError(f"Invalid observation at {record['frame']} cell {cell}")
            scan = scans[c["scan"]]
            if scan["utc"] != c["utc"] or scan["event"] != c["event"]:
                raise ValueError("Source manifest and trajectory disagree")
            if c["start"]:
                if c["scan"] <= cursor.get((cell, c["event"]), -1):
                    raise ValueError(f"Replayed weather at {record['frame']} cell {cell}")
                run[cell] = 1
            else:
                if cell not in previous:
                    raise ValueError("Missing initial shot boundary")
                old = previous[cell]
                step = c["scan"] - old["scan"]
                run[cell] = 1 if step else run[cell]+1
                if (step not in (0, 1) or c["event"] != old["event"] or c["mirror"] != old["mirror"]
                        or c["hold"] != old["hold"]
                        or run[cell] > c["hold"] or c["motion"][3] > c["camera_budget"] + 1e-6):
                    raise ValueError(f"Invalid continuity at {record['frame']} cell {cell}")
            previous[cell] = c
            cursor[cell, c["event"]] = c["scan"]
    return dict(min_centers=min(len({(c["lon"], c["lat"]) for c in row["cells"]}) for row in records),
                peak_cuts=max(cuts[1:]), peak_cut_frame=scene.start+1+int(np.argmax(cuts[1:])))


def results(folder, scene, scans):
    path = folder / scene.key
    rows = json.loads((path / "encoded.json").read_text())
    if [r["frame"] for r in rows] != list(range(scene.start, scene.start+COUNT)):
        raise ValueError(f"Unexpected metrics interval for {scene.key}")
    transition = max(rows[1:], key=lambda r: r["target_change"])
    summary = json.loads((path / "summary.json").read_text())
    return dict(**vars(scene), stop=scene.start+COUNT, **aggregate(rows), **audit(path, scene, scans),
                peak_change_frame=transition["frame"], target_change=transition["target_change"],
                output_change=transition["output_change"], new_scan_pct=summary["new_scan_pct"],
                weather_flow_px=summary["joint"]["weather_flow_px"],
                camera_motion_px=summary["joint"]["camera_motion_px"])


def reel(out, scenes, name):
    """Concatenate decoded clips with exact audio trimming at the six hard cuts."""
    cmd = ["ffmpeg", "-v", "error", "-y"]
    filters, inputs = [], []
    for i, scene in enumerate(scenes):
        cmd.extend(["-i", str(out / scene.key / f"{name}.mp4")])
        filters.append(f"[{i}:a]atrim=duration={COUNT/FPS},asetpts=PTS-STARTPTS[a{i}]")
        inputs.append(f"[{i}:v][a{i}]")
    filters.append("".join(inputs) + f"concat=n={len(scenes)}:v=1:a=1[v][a]")
    subprocess.run(cmd + ["-filter_complex", ";".join(filters), "-map", "[v]", "-map", "[a]",
                          "-c:v", "libx264", "-crf", "23", "-threads", "3", "-pix_fmt", "yuv420p",
                          "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out / f"{name}.mp4")],
                   check=True)


def comparison(out, clips, video):
    """Show each original and its decoded RGB mosaic at identical scale."""
    sheet = Image.new("RGB", (1500, 1060), BG)
    label(sheet, 32, 22, f"EARTH WEATHER    /    {clips[0].version}     +     SIX SCENES", 25, WHITE)
    label(sheet, 1468, 27, "SOURCE     /     HIMAWARI-9    8 × 8", 16, CYAN, True)
    with encode(out / "compare.mp4", out / "joint_clean.mp4", crf=22, audio_start=0,
                count=COUNT*len(clips)) as sink:
        for j, scene in enumerate(clips):
            folder = out / scene.key
            rows = json.loads((folder / "encoded.json").read_text())
            stream = cv2.VideoCapture(str(folder / "joint_clean.mp4"))
            base = Image.new("RGB", (1920, 1080), BG)
            label(base, 48, 51, f"0{j+1}    /    {scene.label}", 32, WHITE)
            label(base, 48, 145, "ORIGINAL", 20, CYAN)
            label(base, 978, 145, f"EARTH WEATHER    /    {scene.version}", 20, CYAN)
            label(base, 1872, 145, "08 × 08", 20, WHITE, True)
            label(base, 48, 915, "JMA   /   NOAA      +      HIMAWARI-9   AHI      •      VISIBLE RGB", 18)
            ImageDraw.Draw(base).line((48, 982, 1872, 982), RULE, 3)
            try:
                for i, rgb in enumerate(originals(video, scene.start, COUNT)):
                    ok, bgr = stream.read()
                    if not ok:
                        raise ValueError(f"Missing frame in {scene.key}")
                    canvas = base.copy()
                    label(canvas, 1872, 59, f"FRAME   {scene.start+i:04}", 24, WHITE, True)
                    panels = (Image.fromarray(rgb), Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                    for side, panel in enumerate(panels):
                        canvas.paste(panel.resize((892, 669), Image.Resampling.LANCZOS), (48+930*side, 192))
                    scores = rows[i]
                    label(canvas, 1872, 915, f"MATCH   {scores['match']:.1f}%     /     "
                          f"MEAN IoU   {scores['macro_iou']:.1f}%", 20, WHITE, True)
                    ImageDraw.Draw(canvas).line((48, 982, 48+1824*(i+1)//COUNT, 982), CYAN, 3)
                    sink.write(canvas.tobytes())
                    if i == COUNT//2:
                        x, y = 32+(j%2)*736, 92+(j//2)*322
                        label(sheet, x, y, f"0{j+1}    {scene.label}", 18, WHITE)
                        label(sheet, x+696, y, f"F {scene.start+i:04}", 16, CYAN, True)
                        for side, panel in enumerate(panels):
                            sheet.paste(panel.resize((344, 258), Image.Resampling.LANCZOS), (x+352*side, y+32))
            finally:
                stream.release()
    sheet.save(out / "scenes.png")


def small_regions(target, actual):
    """Equal vote per small source component. Ignore gutters and sub-0.1% specks."""
    visible = np.ones_like(target, bool)
    visible[::H] = visible[H-1::H] = False
    visible[:, ::W] = visible[:, W-1::W] = False
    coverage = []
    for polarity in (True, False):
        _, labels, stats, _ = cv2.connectedComponentsWithStats((target == polarity).astype(np.uint8))
        for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if not .001 <= area/target.size <= .12:
                continue
            box = np.s_[y:y+h, x:x+w]
            component = (labels[box] == i) & visible[box]
            if component.any():
                coverage.append([float((panel[box][component] == polarity).mean()) for panel in actual])
    return coverage


def compare_studies(out, clips, video, baseline):
    """Read the independently encoded V4 and V5 clips, never substitute different cuts."""
    if json.loads((baseline / "sources.json").read_text()) != json.loads((out / "sources.json").read_text()):
        raise ValueError("V4 and V5 do not use the same observation atlas")
    report = {}
    with encode(out / "v4_vs_v5.mp4", out / "joint_clean.mp4", crf=22, audio_start=0,
                count=COUNT*len(clips)) as sink:
        for index, scene in enumerate(clips):
            folders = [root / scene.key for root in (baseline, out)]
            summaries = [json.loads((f / "summary.json").read_text()) for f in folders]
            if (summaries[0]["source_sha256"] != summaries[1]["source_sha256"]
                    or any((s["start"], s["stop"]) != (scene.start, scene.start+COUNT) for s in summaries)):
                raise ValueError(f"Different source intervals for {scene.key}")
            metrics = [json.loads((f / "encoded.json").read_text()) for f in folders]
            streams = [cv2.VideoCapture(str(f / "joint_clean.mp4")) for f in folders]
            base = Image.new("RGB", (1920, 1080), BG)
            label(base, 36, 89, "EARTH WEATHER    /    V4 + V5", 24, CYAN)
            label(base, 36, 145, f"0{index+1}    {scene.label}", 40, WHITE)
            for j, title in enumerate(("SOURCE", "V4    /    JOINT", "V5    /    MOTION AWARE")):
                label(base, 36+624*j, 259, title, 22, CYAN)
            label(base, 36, 929, "JMA   /   NOAA    +    HIMAWARI-9   AHI     •     8 × 8    VISIBLE RGB", 18)
            label(base, 1884, 929, "MEAN IoU    /    DARK + LIGHT", 18, right=True)
            coverage = []
            try:
                for i, rgb in enumerate(originals(video, scene.start, COUNT)):
                    canvas = base.copy()
                    frame = scene.start+i
                    label(canvas, 1884, 151, f"FRAME   {frame:04}", 30, WHITE, True)
                    canvas.paste(Image.fromarray(rgb).resize((600, 450), Image.Resampling.LANCZOS), (36, 307))
                    masks = []
                    for j, stream in enumerate(streams):
                        ok, bgr = stream.read()
                        row = metrics[j][i]
                        if not ok or row["frame"] != frame:
                            raise ValueError(f"Unaligned preview: {scene.key} frame {frame}")
                        masks.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < THRESHOLD)
                        panel = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                        x = 660 + j*624
                        canvas.paste(panel.resize((600, 450), Image.Resampling.LANCZOS), (x, 307))
                        label(canvas, x, 800, f"MATCH   {row['match']:.2f}%     /     MEAN IoU   {row['macro_iou']:.2f}%",
                              21, WHITE)
                    target = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), SIZE) < THRESHOLD
                    coverage.extend(small_regions(target, masks))
                    sink.write(canvas.tobytes())
                    if frame in scene.samples:
                        canvas.save(out / scene.key / f"v4_vs_v5_{frame:05}.png")
            finally:
                for stream in streams:
                    stream.release()
            report[scene.key] = {}
            for j, name in enumerate(("v4", "v5")):
                hits = np.array([pair[j] for pair in coverage])
                transition = max(metrics[j][1:], key=lambda row: row["target_change"])
                report[scene.key][name] = dict(
                    **aggregate(metrics[j]), components=len(hits),
                    component_recall_pct=100*float(hits.mean()) if hits.size else None,
                    below_half=int(np.count_nonzero(hits < .5)),
                    peak_change_frame=transition["frame"], target_change=transition["target_change"],
                    output_change=transition["output_change"],
                )
    (out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False))


def finish_study(out, clips, video):
    """Rebuild the study reels from the individual, independently measured clips."""
    for name in ("joint", "joint_clean"):
        reel(out, clips, name)
    comparison(out, clips, video)
    baseline = out.parent / "weather_scenes"
    if clips[0].version == "V5" and (baseline / "results.json").is_file():
        compare_studies(out, clips, video, baseline)


def generalization(root: Path, video: Path, out: Path, *, adaptive=False):
    baseline = out.parent / "weather_scenes"
    if adaptive and baseline.resolve() == out.resolve():
        raise ValueError("Use a separate V5 output directory to preserve the V4 baseline")
    clips = scenes(video, adaptive=adaptive)
    cv2.setNumThreads(2)
    faiss.omp_set_num_threads(3)
    out.mkdir(parents=True, exist_ok=True)
    obs = load_pacific(root, FLOW_EVENTS)
    obs.write_manifest(out)
    features = land(root)
    report = {}
    for scene in clips:
        path = out / scene.key
        path.mkdir(exist_ok=True)
        print(f"{scene.label}: [{scene.start}, {scene.start+COUNT})", flush=True)
        source = originals(video, scene.start, COUNT)
        plans, scans, starts, holds, budgets = match_flow(source, obs.images, joint=True, adaptive=adaptive)
        render(obs, features, video, path, source, plans, scans, starts,
               pacific=True, holds=holds, budgets=budgets, joint=True, scene=scene)
        rows = measure(path / "joint_clean.mp4", source, scene.start)
        (path / "encoded.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
        report[scene.key] = results(out, scene, obs.scans)
        if adaptive:
            report[scene.key]["synchronized_cuts"] = [scene.start+i for i in reversals(blocks(source))]
        (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    finish_study(out, clips, video)
