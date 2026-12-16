"""V3 five-second video wall experiments. Never write into the V2 baseline."""

import json
import resource
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from .mars_quadtree import GAP, ORIGIN, SIZE, draw_sheet
from .render import video_pipes
from .sun import GOLD, WHITE, audio_offset, choose_focus, dashboard, font, measure
from .sun_diagnostics import END, START, analyze
from .sun_motion import load_motion, prepare
from .sun_tracks import FRAMES, LOOK, VideoWall, targets

def render(video, data, out, mode):
    folder = out / mode
    path = out / f"{mode}_{START}_{END}.mp4"
    if path.exists() or folder.exists():
        raise FileExistsError(f"Choose a fresh output directory for {mode}")
    offset = audio_offset(video, START, END)
    rgb, rows = load_motion(data, out)
    folder.mkdir()
    start = time.perf_counter()
    wall = VideoWall(rgb, mode == "stable_adaptive")
    ready = time.perf_counter()
    stats = []
    previous, last, focus = {}, None, None
    with (video_pipes(video, path, START, FRAMES, frame_pts=offset) as (stream, sink),
          (folder / "frames.jsonl").open("w") as manifest):
        # Bounded 5 s experiment. Decode once; use the same frames for HUD and scoring.
        originals = list(stream)
        goals = targets([source.convert("L") for source in originals])
        for number, (leaves, current) in enumerate(wall.plan(goals), START):
            source = originals[number - START]
            target = source.convert("L").resize(SIZE, Image.Resampling.LANCZOS)
            panel = Image.new("RGB", SIZE)
            crops = []
            for (x, y, r, b), c in current.items():
                panel.paste(c.image(rgb).resize((r-x, b-y), Image.Resampling.LANCZOS), (x, y))
                crops.append([x, y, r, b, c.x, c.y, c.width, c.index, c.turn])
            sheet = draw_sheet(panel, leaves, "black")
            focus = choose_focus(current, focus)
            canvas, _ = dashboard(source, sheet, number, focus, len(leaves), rgb, rows)
            sink.write(canvas.tobytes())
            if number in (900, 944, 974, 1010, 1049):
                canvas.save(folder / f"frame_{number:05d}.png")
            metrics, last = measure(target, panel, current, previous, last)
            stats.append(metrics)
            manifest.write(json.dumps(dict(frame=number, focus=focus[0], crops=crops, **metrics)) + "\n")
            previous = current
    seconds = time.perf_counter() - ready
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = dict(frames=len(stats), start_frame=START, end_exclusive=END, origin=ORIGIN, gap=GAP,
                   mode=mode, max_grid=32 if wall.adaptive else 16, catalog="../motion.json",
                   audio_start_seconds=offset, lookahead=LOOK.tolist(), index_seconds=ready-start,
                   render_seconds=seconds, fps=len(stats)/seconds, inherited=wall.inherited, restored=wall.restored,
                   python_peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
                   static_luma_mad=sum(r["static_abs_sum"] for r in stats) / sum(r["static_pixels"] for r in stats),
                   duplicate_views=sum(r["duplicate_views"] for r in stats))
    for key in ("tiles", "binary_match", "dark_iou", "light_iou", "edge_error"):
        summary[key + "_mean"] = float(np.mean([r[key] for r in stats if r[key] is not None]))
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(path, summary)


def compare(out, baseline):
    # Match the diagnostic panel order; crop just the mosaics, not their HUDs.
    paths = [baseline / "sun_video_900_1050.mp4", out / "fixed_grid_900_1050.mp4",
             out / "stable_adaptive_900_1050.mp4"]
    filters = [f"[{i}:v]crop=1280:960:34:60,scale=632:474:flags=lanczos[v{i}]" for i in range(3)]
    filters.append("[v0][v1][v2]hstack=3,pad=1920:1080:12:166:black[panels]")
    title = Image.new("RGB", (1920, 166), "#090808")
    draw = ImageDraw.Draw(title)
    draw.text((48, 28), "BAD APPLE!!   /   SUN", font=font(42, True), fill=WHITE)
    draw.text((1860, 45), "NASA / SDO / AIA 171 Å    /    900 – 1049", anchor="rt", font=font(24, True), fill=GOLD)
    for i, text in enumerate(("V2    /    BASELINE", "V3-A    /    FIXED 16 × 16", "V3-B    /    STABLE ADAPTIVE")):
        draw.text((328+i*632, 116), text, anchor="mt", font=font(26, True), fill=GOLD)
    title.save(out / "comparison_header.png")
    filters.append("[panels][3:v]overlay=0:0[strip]")
    filters.append("[1:v]crop=336:252:1455:154:exact=1,scale=512:384[original]")
    filters.append("[strip][original]overlay=704:660[video]")
    subprocess.run(["ffmpeg", "-v", "error", "-n", *[v for p in paths for v in ("-i", str(p))],
                    "-i", str(out / "comparison_header.png"), "-filter_complex", ";".join(filters),
                    "-map", "[video]", "-map", "1:a", "-c:a", "copy", "-c:v", "libx264", "-crf", "16",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / "comparison.mp4")], check=True)
    analyze(out, baseline)


def run(args):
    out = args.output_dir
    if args.stage == "motion":
        prepare(args.data_dir, out)
    elif args.stage == "compare":
        compare(out, args.baseline)
    else:
        if not args.source_video:
            raise ValueError("Set --source-video to the original local file")
        render(args.source_video, args.data_dir, out, args.stage)
