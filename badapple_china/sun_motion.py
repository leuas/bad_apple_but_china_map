"""Cadence experiments on the 2024-05-10 AIA 171 Å observing run."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .render import FPS
from .sun import GOLD, LABEL, WHITE, font, silent_video
from .sun_catalog import Download, endpoint, fetch_observations, read_rgb, sequence


def sample_times(available, start, step, count):
    """Nearest published exposure on a fixed UTC clock, never fill a missing step."""
    grid = start + step * np.arange(count)
    available = np.asarray(available)
    if np.any(np.diff(available) <= 0):
        raise ValueError("Non-monotone observation list")
    selected = available[np.abs(grid[:, None] - available).argmin(axis=1)]
    if np.max(np.abs(grid - selected)) > 18 or np.any(np.diff(selected) <= 0):
        raise ValueError("Missing or repeated AIA sample on the requested UTC clock")
    return selected.tolist()


def acquire_motion(root: Path):
    directory = root / "aia171_20240510_v3"
    directory.mkdir(parents=True, exist_ok=True)
    download = Download()
    urls, timeline = [], []
    # Longer requests silently decimate the list at Helioviewer's 1000-frame cap.
    for start, end in (("04", "12"), ("12", "20")):
        url = endpoint("getJPX", startTime=f"2024-05-10T{start}:00:00Z",
                       endTime=f"2024-05-10T{end}:00:00Z", sourceId=10, linked="true", verbose="true")
        urls.append(url)
        listing = download.get(url, directory / f"times_{start}.json", lambda p: json.loads(p.read_text()))
        if listing["message"]:
            raise ValueError(listing["message"])
        timeline.extend(listing["frames"])
    # Include the rise and decay of AR 13664's 06:54 UTC flare in the speed test.
    start = timeline[0]
    clocks = {step: sample_times(timeline, start + 30 * 288, step, 90) for step in (36, 72, 144, 288)}
    main = sample_times(timeline, start, 288, 200)
    times = sorted(set(main).union(*clocks.values()))
    _, rows = fetch_observations(directory, times, download, urls)
    by_time = {r["epoch"]: r for r in rows}
    return directory, [by_time[t] for t in main], {s: [by_time[t] for t in ts] for s, ts in clocks.items()}


# x, y, width (4:3). Fixed in detector coordinates throughout each video.
REGIONS = [
    ("east limb", 40, 270, 224), ("loops", 235, 255, 224), ("west limb", 735, 180, 224),
    ("low corona", 35, 460, 224), ("dark network", 316, 443, 224), ("AR 13664", 640, 531, 224),
    ("faint arcs", 110, 562, 224), ("quiet disk", 393, 655, 224), ("loop fan", 561, 454, 224),
]


def structure(a, b):
    """Gain/offset-insensitive spatial change on reduced luma, not rendered pixels."""
    axes = (-2, -1)
    a, b = a.astype(np.float32), b.astype(np.float32)
    a -= a.mean(axes, keepdims=True)
    b -= b.mean(axes, keepdims=True)
    gain = (a * b).sum(axes, keepdims=True) / np.maximum(1, (a * a).sum(axes, keepdims=True))
    residual = b - gain * a
    gradient = (abs(np.diff(residual, axis=-1)).mean(axes) + abs(np.diff(residual, axis=-2)).mean(axes)) / 2
    return abs(residual).mean(axes) + .35 * gradient


def _wall(rgb, rows, out):
    with silent_video(out / "solar_motion_preview.mp4", (1920, 1080)) as sink:
        for i, row in enumerate(rows):
            disk = Image.fromarray(rgb[i])
            canvas = Image.new("RGB", (1920, 1080), "#090808")
            draw = ImageDraw.Draw(canvas)
            canvas.paste(disk.resize((456, 456), Image.Resampling.LANCZOS), (1452, 225))
            for n, (_, x, y, w) in enumerate(REGIONS):
                tile = disk.crop((x, y, x+w, y+w*3//4)).resize((480, 360), Image.Resampling.LANCZOS)
                canvas.paste(tile.crop((1, 1, 479, 359)), (n % 3 * 480+1, n // 3 * 360+1))
                draw.rectangle((1452+x*456/1024, 225+y*456/1024, 1452+(x+w)*456/1024,
                                225+(y+w*3//4)*456/1024), outline=GOLD, width=2)
            step = max(1, i)
            speed = FPS * (rows[step]["epoch"] - rows[step-1]["epoch"])
            for y, text, size, color in [
                (96, "SOLAR MOTION   /   09", 34, WHITE), (160, "AIA 171 Å    •    EUV FALSE COLOR", 18, GOLD),
                (711, "FIXED WINDOWS    /    UTC", 18, LABEL), (754, row["utc"][:-1].replace("T", "   "), 26, WHITE),
                (815, f"{speed:,}×    /    30 FPS", 27, GOLD), (965, "NASA / SDO / AIA    •    HELIOVIEWER", 16, LABEL),
            ]:
                draw.text((1482, y), text, font=font(size, True), fill=color)
            sink.write(canvas.tobytes())


def prepare(data, out):
    directory, rows, clocks = acquire_motion(data)
    rgb = sequence(directory, rows)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    history = {}
    with silent_video(out / "speed_comparison.mp4", (1440, 1080)) as sink:
        for i in range(len(clocks[36])):
            screen = Image.new("RGB", (1440, 1080))
            for n, (step, group) in enumerate(clocks.items()):
                row = group[i]
                disk = read_rgb(directory / row["file"])
                values = np.asarray(disk.convert("L").reduce(4))
                patches = np.stack([values[y//4:y//4+42, x//4:x//4+56] for _, x, y, _ in REGIONS])
                if i:
                    stats.setdefault(step, []).append(structure(history[step], patches))
                history[step] = patches
                _, x, y, w = REGIONS[5]
                crop = disk.crop((x, y, x+w, y+w*3//4)).resize((720, 540), Image.Resampling.LANCZOS)
                left, top = n % 2 * 720, n // 2 * 540
                screen.paste(crop.crop((1, 1, 719, 539)), (left+1, top+1))
                k = max(1, i)
                speed = (group[k]["epoch"] - group[k-1]["epoch"]) * FPS
                draw = ImageDraw.Draw(screen)
                draw.text((left+20, top+18), f"{speed:,}×    /    {row['utc'][11:19]} UTC", fill=WHITE,
                          font=font(23, True), stroke_fill="black", stroke_width=2)
            sink.write(screen.tobytes())
    _wall(rgb, rows, out)
    report = dict(regions=REGIONS, comparison_region=5, clocks=clocks, observations=rows,
                  source="NASA / SDO / AIA 171 Å via Helioviewer",
                  median_structure={step: np.median(scores, axis=0).tolist() for step, scores in stats.items()})
    (out / "motion.json").write_text(json.dumps(report, indent=2))
    print("Median structural change by cadence and crop:", report["median_structure"])


def load_motion(data, out):
    rows = json.loads((out / "motion.json").read_text())["observations"]
    return sequence(data / "aia171_20240510_v3", rows), rows
