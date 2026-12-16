"""Five-second solar video mosaic, source preview and per-frame provenance."""

from __future__ import annotations

import json
import subprocess
import time
from collections import Counter, deque
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .mars_quadtree import GAP, ORIGIN, SIZE, draw_sheet
from .render import FPS, HEIGHT, WIDTH, _font, video_pipes
from .sun_catalog import acquire, sequence
from .sun_matcher import LOOK, THRESHOLD, WINDOW, Library, SunMatcher

GOLD = "#ffbf45"
ORANGE = "#ff7139"
WHITE = "#fff5e3"
LABEL = "#bcb4a7"
font = lru_cache(maxsize=16)(_font)


def audio_offset(video: Path, start, end):
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp_time:format=start_time", "-of", "json", str(video)])
    info = json.loads(raw)
    times = [float(f["best_effort_timestamp_time"]) for f in info["frames"][start:end]]
    if len(times) != end - start or np.max(abs(np.arange(len(times)) / FPS - (np.array(times) - times[0]))) > .01:
        raise ValueError("Expected a continuous 30 fps source interval with audio")
    return times[0] - float(info["format"]["start_time"])


@contextmanager
def silent_video(path, size):
    process = subprocess.Popen([
        "ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
        "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)
    ], stdin=subprocess.PIPE)
    with process, process.stdin:
        yield process.stdin
    if process.returncode:
        raise RuntimeError(f"Encoding failed: {path}")


def preview(rgb, rows, directory):
    history = deque(maxlen=4)
    changes = {s: [] for s in (1, 2, 4)}
    histogram = np.zeros(256, np.int64)
    with silent_video(directory / "observations.mp4", rgb.shape[1:3]) as sink:
        for frame in rgb:
            sink.write(frame.tobytes())
            gray = Image.fromarray(frame).convert("L")
            histogram += gray.histogram()
            pixels = np.asarray(gray, dtype=np.int16)
            for stride, values in changes.items():
                if len(history) >= stride:
                    diff = abs(pixels - history[-stride])
                    values.append([diff.mean(), diff[550:700, 660:825].mean()])
            history.append(pixels)
    intervals = np.diff([r["epoch"] for r in rows])
    return dict(observations=len(rows), first=rows[0]["utc"], last=rows[-1]["utc"],
                cadence_seconds=dict(Counter(intervals.tolist())),
                luma_p05_p50_p95_p99=np.searchsorted(histogram.cumsum(), histogram.sum()
                                                     * np.array([.05, .5, .95, .99])).tolist(),
                mean_abs_delta_disk_and_active={s: np.mean(v, axis=0).tolist() for s, v in changes.items()})


def lookahead(frames):
    """Keep only the following five source frames; clamp scoring at the cut."""
    future = deque()
    for frame in frames:
        future.append((frame, frame.convert("L").resize(SIZE, Image.Resampling.LANCZOS)))
        if len(future) > max(LOOK):
            yield future[0][0], [future[i][1] for i in LOOK]
            future.popleft()
    while future:
        yield future[0][0], [future[min(i, len(future) - 1)][1] for i in LOOK]
        future.popleft()


def choose_focus(current, previous):
    if previous:
        box, clip = previous
        if current.get(box) == clip.advance():
            return box, current[box]
    # Observe a large already-selected tile; never influence the assignment.
    return max(current.items(), key=lambda pair: (pair[0][2] - pair[0][0], pair[1].width))


def dashboard(source, sheet, frame, focus, total, rgb, rows, *, footprint=None, detail=None):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#090808")
    canvas.paste(sheet, ORIGIN)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((1360, 53, 1885, 1026), fill="#191615")

    def label(x, y, text, size=14, color=LABEL, align="lt"):
        draw.text((x, y), text, font=font(size, True), fill=color, anchor=align)

    draw.rectangle((1384, 78, 1390, 104), fill=ORANGE)
    label(1404, 80, "BAD APPLE!!   /   SUN", 28, WHITE)
    label(1384, 130, "SOURCE    /    4:3")
    label(1862, 130, f"FRAME   {frame:05d}", 14, WHITE, "rt")
    draw.rectangle((1384, 154, 1861, 405), fill="black")
    canvas.paste(source.resize((336, 252), Image.Resampling.LANCZOS), (1455, 154))
    label(1384, 431, "FULL DISK    /    DETAIL LOCATION")
    label(1862, 431, f"{total} CLIPS", 14, GOLD, "rt")
    box, clip = focus
    i = clip.index
    side = 270
    canvas.paste(Image.fromarray(rgb[i]).resize((side, side), Image.Resampling.LANCZOS), (1384, 462))
    x, y, r, b = clip.box
    scale = side / rgb.shape[1]
    marker = (1384 + x * scale, 462 + y * scale, 1384 + r * scale, 462 + b * scale)
    if footprint is None:
        draw.rectangle(marker, outline="black", width=4)
        draw.rectangle(marker, outline=WHITE, width=2)
    else:
        points = [(1384+u*scale,462+v*scale) for u,v in footprint]
        draw.polygon(points, outline="black", width=4)
        draw.polygon(points, outline=WHITE, width=2)
    label(1680, 483, "PASSBAND")
    label(1680, 511, "AIA 171 Å", 25, GOLD)
    label(1680, 550, "EUV   /   FALSE COLOR", 13)
    label(1680, 607, "DETAIL SPEED")
    a = max(0, i - 1)
    speed = (rows[a+1]["epoch"] - rows[a]["epoch"]) * FPS
    label(1680, 635, f"{speed:,}×", 29, WHITE)
    label(1680, 684, "30 FPS", 14)
    closeup = clip.image(rgb) if detail is None else detail
    canvas.paste(closeup.resize((272, 204), Image.Resampling.LANCZOS), (1384, 752))
    label(1680, 764, "DETAIL    /    UTC", 15, GOLD)
    label(1680, 802, rows[i]["utc"][:10], 19, WHITE)
    label(1680, 834, rows[i]["utc"][11:19], 27, WHITE)
    label(1680, 895, "MOSAIC    /    X, Y")
    label(1680, 923, f"{box[0]:04d}   {box[1]:04d}", 18, WHITE)
    draw.line((1384, 978, 1862, 978), fill=ORANGE, width=2)
    label(1384, 994, "NASA / SDO / AIA     •     VIA HELIOVIEWER", 13)
    return canvas, closeup


def comparison(sheet, closeup, box):
    image = Image.new("RGB", (1280, 480))
    image.paste(closeup.resize((640, 480), Image.Resampling.LANCZOS))
    image.paste(sheet.resize((640, 480), Image.Resampling.LANCZOS), (640, 0))
    x, y, r, b = box
    # Only the standalone audit video has a box on the mosaic.
    ImageDraw.Draw(image).rectangle((640+x//2, y//2, 640+r//2-1, b//2-1), outline=ORANGE, width=2)
    return image


def measure(goal, panel, current, previous, last):
    pixels = np.asarray(panel.convert("L"))
    light = pixels >= THRESHOLD
    target = np.asarray(goal) >= 128
    wrong = target != light
    mask = Image.fromarray(target.astype(np.uint8))
    edge = np.asarray(mask.filter(ImageFilter.MaxFilter(7))) != np.asarray(mask.filter(ImageFilter.MinFilter(7)))

    def iou(a, b):
        union = np.count_nonzero(a | b)
        return np.count_nonzero(a & b) / union if union else 1.

    retained = replaced = mass = samples = 0
    for box, clip in current.items():
        if box not in previous:
            continue
        if clip != previous[box].advance():
            replaced += 1
            continue
        retained += 1
        x, y, r, b = box
        area = np.s_[y+1:b-1, x+1:r-1]
        if np.array_equal(target[area], last[0][area]):
            delta = abs(pixels[area].astype(np.int16) - last[1][area])
            mass += int(delta.sum())
            samples += delta.size
    metrics = dict(tiles=len(current), retained=retained, replaced=replaced,
                   duplicate_views=len(current) - len({(c.box, c.index) for c in current.values()}),
                   binary_match=float(1 - wrong.mean()), dark_iou=iou(~target, ~light), light_iou=iou(target, light),
                   edge_error=float(wrong[edge].mean()) if edge.any() else None,
                   static_abs_sum=mass, static_pixels=samples)
    return metrics, (target, pixels)


def render_sun(video: Path, directory: Path, data: Path, grid=32, start=900, end=1050):
    if not 0 <= start < end <= start + 150 or (end - start) % 2:
        raise ValueError("Choose an even preview length of 2–150 frames")
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Choose a new --output-dir; {directory} is not empty")
    offset = audio_offset(video, start, end)
    cache, rows = acquire(data)
    rgb = sequence(cache, rows)
    directory.mkdir(parents=True, exist_ok=True)
    observation_stats = preview(rgb, rows, directory)
    (directory / "catalog.json").write_bytes((cache / "catalog.json").read_bytes())
    started = time.perf_counter()
    faiss.omp_set_num_threads(2)
    library = Library(rgb, end - start)
    matcher = SunMatcher(library, grid)
    ready = time.perf_counter()
    previous, last, focus = {}, None, None
    stats = []
    output = directory / f"sun_video_{start}_{end}.mp4"
    with (video_pipes(video, output, start, end - start, frame_pts=offset) as (frames, sink),
          silent_video(directory / "comparison.mp4", (1280, 480)) as audit,
          (directory / "frames.jsonl").open("w") as manifest):
        for number, (source, photos) in enumerate(lookahead(frames), start):
            leaves, current = matcher.match(photos)
            panel = Image.new("RGB", SIZE)
            for (x, y, r, b), clip in current.items():
                tile = clip.image(rgb).resize((r-x, b-y), Image.Resampling.LANCZOS)
                panel.paste(tile, (x, y))
            sheet = draw_sheet(panel, leaves, "black")
            focus = choose_focus(current, focus)
            canvas, zoom = dashboard(source, sheet, number, focus, len(current), rgb, rows)
            audit.write(comparison(sheet, zoom, focus[0]).tobytes())
            sink.write(canvas.tobytes())
            if number in (start, 944, 974, 1010, end - 1):
                canvas.save(directory / f"frame_{number:05d}.png")
            metrics, last = measure(photos[0], panel, current, previous, last)
            stats.append(metrics)
            tiles = [[*box, c.x, c.y, c.width, c.index, c.turn] for box, c in current.items()]
            manifest.write(json.dumps(dict(frame=number, focus=focus[0], crops=tiles, **metrics)) + "\n")
            previous = current
            if len(stats) % 30 == 0:
                print(f"Rendered {len(stats)} frames", flush=True)
    totals = Counter()
    for row in stats:
        totals.update({k: v for k, v in row.items() if v is not None})
    seconds = time.perf_counter() - ready
    summary = dict(observation_stats, frames=len(stats), start_frame=start, end_exclusive=end,
                   audio_start_seconds=offset, grid=grid, origin=ORIGIN, gap=GAP, threshold=THRESHOLD,
                   candidates=library.index.ntotal, window=WINDOW, index_seconds=ready-started,
                   render_seconds=seconds, fps=len(stats)/seconds, inherited=matcher.inherited,
                   tiles_min=min(r["tiles"] for r in stats), tiles_max=max(r["tiles"] for r in stats),
                   mean_run_frames=totals["tiles"] / (totals["tiles"] - totals["retained"]),
                   replacement_rate=totals["replaced"] / max(1, totals["replaced"] + totals["retained"]),
                   static_luma_mad=totals["static_abs_sum"] / max(1, totals["static_pixels"]),
                   duplicate_views=totals["duplicate_views"])
    for key in ("tiles", "binary_match", "dark_iou", "light_iou", "edge_error"):
        valid = [r[key] for r in stats if r[key] is not None]
        summary[key + "_mean"] = float(np.mean(valid)) if valid else None
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    print(output, summary)
    return output
