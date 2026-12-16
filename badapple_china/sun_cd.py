"""Five-second 171 Å composition experiments. V3-A/B are read-only inputs."""

import hashlib
import json
import resource
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np
from PIL import Image, ImageOps

from .mars_quadtree import GAP, ORIGIN, SIZE, draw_sheet
from .render import video_pipes
from .sun import audio_offset, dashboard, measure
from .sun_compare import B_ROOT, compare
from .sun_composition import Composition, shapes
from .sun_diagnostics import START, END
from .sun_motion import load_motion
from .sun_regions import LOOK, Regions
from .sun_visual_metrics import evaluate

NAMES = {"c": "v3_c_quiet_background", "d": "v3_d_golden_silhouette"}
STILLS = (900, 944, 974, 1010, 1049)


def observations(data):
    rgb, rows = load_motion(data, B_ROOT)
    if len(rows) < END-START or any(not 0 < b["epoch"]-a["epoch"] <= 312 for a, b in zip(rows, rows[1:])):
        raise ValueError("Missing or unordered V3 observations")
    for frame, row in zip(rgb, rows, strict=True):
        if hashlib.sha256(frame).hexdigest() != row["rgb_sha256"]:
            raise ValueError(f"RGB cache mismatch at {row['utc']}")
    return rgb, rows


def focus_tile(current, previous, gray):
    """Keep a bright detail on the HUD without modifying assignments in the mosaic."""
    if previous:
        box, clip = previous
        if current.get(box) == clip.advance():
            return box, current[box]

    def score(item):
        (l, _, r, _), clip = item
        x, y, right, bottom = clip.box
        pixels = gray[clip.index, y//2:bottom//2, x//2:right//2]
        return (pixels.mean() > 85, min(r-l, clip.width), pixels.std())

    return max(current.items(), key=score)


def render(video, data, out, mode):
    name = f"{NAMES[mode]}_{START}_{END}.mp4"
    if (out / name).exists() or (out / mode).exists():
        raise FileExistsError(f"Choose a fresh output directory for {mode}")
    out.mkdir(parents=True, exist_ok=True)
    golden = mode == "d"
    offset = audio_offset(video, START, END)
    rgb, rows = observations(data)
    faiss.omp_set_num_threads(2)
    started = time.perf_counter()
    regions = Regions(rgb, golden)
    wall = Composition(regions)
    ready = time.perf_counter()
    stats = []
    previous, last, focus = {}, None, None
    with TemporaryDirectory(dir=out) as temp:
        staging = Path(temp)
        folder = staging / mode
        folder.mkdir()
        catalog = dict(source="NASA / SDO / AIA 171 Å via Helioviewer", observations=rows,
                       display="Published false colour; crop, fixed D4 and Lanczos only",
                       coverage="12 px border excluded; reject any pixel with zero luma in all observations. "
                                "JPEG is not a calibrated validity mask.")
        (folder / "catalog.json").write_text(json.dumps(catalog, indent=2))
        with (video_pipes(video, staging / name, START, END-START, frame_pts=offset) as (stream, sink),
              (folder / "frames.jsonl").open("w") as manifest):
            originals = list(stream)
            gray = [f.convert("L") for f in originals]
            goals = shapes(gray, golden)
            for i, (leaves, current) in enumerate(wall.plan(goals)):
                number = START+i
                panel = Image.new("RGB", SIZE)
                crops = []
                for (x, y, r, b), clip in current.items():
                    tile = clip.image(rgb).resize((r-x, b-y), Image.Resampling.LANCZOS)
                    panel.paste(tile, (x, y))
                    crops.append([x, y, r, b, clip.x, clip.y, clip.width, clip.index, clip.turn])
                sheet = draw_sheet(panel, leaves, "black")
                focus = focus_tile(current, focus, regions.gray)
                canvas, _ = dashboard(originals[i], sheet, number, focus, len(leaves), rgb, rows)
                sink.write(canvas.tobytes())
                if number in STILLS:
                    canvas.save(folder / f"frame_{number:05d}.png")
                    sheet.save(folder / f"main_{number:05d}.png")
                target = gray[i].resize(SIZE, Image.Resampling.LANCZOS)
                metrics, last = measure(ImageOps.invert(target) if golden else target, panel, current, previous, last)
                stats.append(metrics)
                manifest.write(json.dumps(dict(frame=number, focus=focus[0], crops=crops, **metrics)) + "\n")
                previous = current
                if len(stats) % 30 == 0:
                    print(f"{mode}: {len(stats)} frames", flush=True)
        elapsed = time.perf_counter()-ready
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        summary = dict(mode=mode, frames=len(stats), start_frame=START, end_exclusive=END, origin=ORIGIN,
                       gap=GAP, target_inverted=golden, catalog="catalog.json", max_grid=64,
                       audio_start_seconds=offset, lookahead=LOOK.tolist(), inherited=wall.inherited,
                       restored=wall.restored, index_seconds=ready-started, render_seconds=elapsed,
                       fps=len(stats)/elapsed, python_peak_rss_bytes=rss if sys.platform == "darwin" else rss*1024,
                       duplicate_views=sum(r["duplicate_views"] for r in stats),
                       static_luma_mad=sum(r["static_abs_sum"] for r in stats) / sum(r["static_pixels"] for r in stats))
        for key in ("tiles", "binary_match", "dark_iou", "light_iou", "edge_error"):
            summary[key+"_mean"] = float(np.mean([r[key] for r in stats if r[key] is not None]))
        (folder / "summary.json").write_text(json.dumps(summary, indent=2))
        folder.rename(out / mode)
        (staging / name).rename(out / name)
    print(out / name, summary)


def run(args):
    if args.stage == "compare":
        compare(args.source_video, args.output_dir)
    elif args.stage == "metrics":
        evaluate(args.source_video, args.output_dir)
    else:
        render(args.source_video, args.data_dir, args.output_dir, args.stage)
