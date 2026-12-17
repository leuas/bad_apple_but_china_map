"""V6-B Ocean: five seconds of traceable native-frame surf crops."""

import json
import subprocess
from collections import Counter, defaultdict
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import cv2
import faiss
import numpy as np
from PIL import Image, ImageDraw

from .ocean_match import THRESHOLD, build_library, match, retrieve
from .ocean_sources import COUNT, FPS, RATE, START, audit, proxies, read_video, wall
from .render import WHITE, _font

INK, PANEL, CYAN, MUTED = "#031320", "#092335", "#49eddb", "#91b5c9"
SAMPLES = (900, 944, 974, 1033, 1037, 1041, 1046, 1049)
TITLES = {"b1": "V6-B1   /   WHITE SURF", "b2": "V6-B2   /   DARK WATER"}


def original(source):
    # Select by decoded ordinal, not by seeking to 30s: the supplied video
    # starts one tick after its audio. Use the actual first selected PTS.
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                     "-show_entries", "frame=pts_time", "-of", "json", str(source)])
    pts = [float(f["pts_time"]) for f in json.loads(probe)["frames"][START:START+COUNT]]
    if len(pts) != COUNT or not np.allclose(np.subtract(pts, pts[0]), np.arange(COUNT)/FPS, atol=.002):
        raise ValueError("Ocean requires original frames 900–1049 at 30 fps")
    frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in islice(read_video(source), START, START+COUNT)]
    if len(frames) != COUNT or any(f.shape[0]*4 != f.shape[1]*3 for f in frames):
        raise ValueError("Expected a 4:3 source with at least 1050 decodable frames")
    return frames, target_cells(frames), pts


def target_cells(frames):
    gray = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (256, 192),
                                interpolation=cv2.INTER_AREA) for f in frames])
    return gray.reshape(-1, 8, 24, 8, 32).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 24, 32)


def timeline(plan):
    return list(zip(*[[(segment.shot, age) for segment in path for age in range(segment.length)]
                      for path in plan], strict=True))


def focus_cells(plan, target):
    """Hold the loupe on a cell for a second, preferring long shots on contours."""
    result = []
    for start in range(0, len(plan), FPS):
        detail = target[start:start+FPS].std((2, 3)).mean(0)
        cuts = np.sum([[age == 0 for _, age in row] for row in plan[start+1:start+FPS]], axis=0)
        result.extend([int(np.argmax(detail - 25*cuts))] * min(FPS, len(plan)-start))
    return result


def trace(plan, focus, records, pts, path, start=START):
    rows = []
    for t, entries in enumerate(plan):
        cells = []
        for shot, age in entries:
            frame, x, y = shot.at(age)
            cells.append(dict(id=records[shot.source]["id"], frame=frame, seconds=round(frame/RATE, 6),
                              rect=[x, y, shot.width, shot.height], ccw=90*shot.turn, mirror=shot.mirror,
                              age=age, velocity=shot.velocity(age)))
        rows.append(dict(original=start+t, pts=pts[t], focus=focus[t], cells=cells))
    path.write_text(json.dumps(rows, separators=(",", ":")))


def assemble(data, records, plans, focus):
    """Decode each source sequentially once. This function never receives a silhouette."""
    requests = defaultdict(lambda: defaultdict(list))
    tiles = {}
    locator = {}
    for name, plan in plans.items():
        tiles[name] = np.empty((len(plan), 64, 120, 160, 3), np.uint8)
        locator[name] = [None] * len(plan)
        for t, entries in enumerate(plan):
            for cell, (shot, age) in enumerate(entries):
                requests[shot.source][shot.at(age)[0]].append((name, t, cell, shot, age))
    for s, lookup in requests.items():
        cap = cv2.VideoCapture(str(data / records[s]["file"]))
        try:
            for n in range(max(lookup)+1):
                if not cap.grab():
                    break
                if n not in lookup:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    break
                for name, t, cell, shot, age in lookup.pop(n):
                    tiles[name][t, cell] = shot.extract(frame, age)[:, :, ::-1]
                    if name in TITLES and cell == focus[name][t]:
                        size = (480, 270) if frame.shape[1] > frame.shape[0] else (152, 270)
                        locator[name][t] = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)[:, :, ::-1]
        finally:
            cap.release()
        if lookup:
            raise ValueError(f"Missing frames in {records[s]['file']}")
    return tiles, locator


def mosaic(tiles):
    rgb = tiles.reshape(8, 8, 120, 160, 3).transpose(0, 2, 1, 3, 4).reshape(960, 1280, 3).copy()
    for i in range(1, 8):
        rgb[i*120-1:i*120+1] = 0
        rgb[:, i*160-1:i*160+1] = 0
    return Image.fromarray(rgb)


def metrics(plan, tiles, target, records):
    counts, durations, speeds, changes = Counter(), [], [], []
    matches, edges, ious, unique = [], [], [], []
    previous = None
    for row, frame, ref in zip(plan, tiles, target, strict=True):
        ids = [records[s.source]["id"] for s, _ in row]
        unique.append(len(set(ids)))
        counts.update(ids)
        speeds.extend(np.hypot(*s.velocity(age)) for s, age in row)
        gray = np.stack([cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY) for tile in frame])
        if previous is not None:
            kept = [age > 0 for _, age in row]
            if any(kept):
                changes.append(float(np.abs(gray[kept].astype(np.int16) - previous[kept]).mean()))
        previous = gray
        truth = np.repeat(np.repeat(ref >= 128, 5, 1), 5, 2)
        bright = gray >= THRESHOLD
        agreement = (bright == truth).mean((1, 2))
        matches.append(float(agreement.mean()))
        edges.extend(agreement[ref.std((1, 2)) > 20])
        ious.append(float((bright & truth).sum() / max(1, (bright | truth).sum())))
    for track in zip(*plan):
        durations.extend(age+1 for (_, age), (_, following) in zip(track, track[1:]) if following == 0)
        durations.append(track[-1][1]+1)
    cuts = [sum(age == 0 for _, age in row) for row in plan[1:]]
    return dict(binary_agreement=float(np.mean(matches)), contour_agreement=float(np.mean(edges)) if edges else None,
                bright_iou=float(np.mean(ious)), per_frame_agreement=matches,
                cuts=sum(cuts), max_simultaneous_cuts=max(cuts), shot_frames_histogram=dict(Counter(durations)),
                mean_shot_frames=float(np.mean(durations)), median_shot_frames=float(np.median(durations)),
                short_shots_10_or_less=sum(n <= 10 for n in durations),
                panning_cell_frames=int(np.count_nonzero(speeds)), max_camera_px_per_frame=float(max(speeds)),
                continuous_luma_mad=float(np.mean(changes)), distinct_sources_per_frame=unique,
                cell_frames_by_source=dict(counts))


@contextmanager
def encoder(path, source, start, size=(1920, 1080)):
    args = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-",
            "-ss", str(start), "-t", str(COUNT/FPS), "-i", str(source),
            "-map", "0:v", "-map", "1:a:0", "-c:v", "libx264", "-threads", "4",
            "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
        try:
            yield lambda image: process.stdin.write(image.tobytes())
        finally:
            process.stdin.close()
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, args)


def label(draw, x, y, text, size=16, color=MUTED, anchor="lt"):
    draw.text((x, y), text, font=_font(size, True), fill=color, anchor=anchor)


def dashboard(main, original_frame, name, t, row, cell, tile, overview, records, pts, *, start=START, count=COUNT):
    image = Image.new("RGB", (1920, 1080), INK)
    image.paste(main, (40, 60))
    draw = ImageDraw.Draw(image)
    draw.rectangle((1360, 60, 1879, 1019), PANEL)
    label(draw, 1380, 86, "BAD APPLE!!  /  OCEAN", 36, WHITE)
    label(draw, 1380, 140, TITLES[name], 18, CYAN)
    label(draw, 1860, 140, f"F  {start+t:04d}", 18, WHITE, "rt")
    draw.line((1380, 182, 1860, 182), MUTED)
    label(draw, 1380, 209, "01    ORIGINAL", color=CYAN)
    label(draw, 1636, 209, f"02    CELL  {cell+1:02d} / 64", color=CYAN)
    image.paste(Image.fromarray(original_frame).resize((224, 168)), (1380, 240))
    image.paste(Image.fromarray(tile).resize((224, 168)), (1636, 240))
    label(draw, 1380, 424, f"{pts:.3f}  S", color=WHITE)
    shot, age = row[cell]
    f, x, y = shot.at(age)
    record = records[shot.source]
    label(draw, 1636, 424, f"{shot.width} x {shot.height}  PX", color=WHITE)
    label(draw, 1380, 487, "03    SOURCE FRAME", color=CYAN)
    label(draw, 1860, 487, f"{f/RATE:.3f}  S", color=WHITE, anchor="rt")
    h, w = overview.shape[:2]
    left = 1620 - w//2
    draw.rectangle((1380, 520, 1859, 789), INK)
    image.paste(Image.fromarray(overview), (left, 520))
    sx, sy = w/record["width"], h/record["height"]
    box = (left+x*sx, 520+y*sy, left+(x+shot.width)*sx-1, 519+(y+shot.height)*sy)
    draw.rectangle(box, outline=INK, width=4)
    draw.rectangle(box, outline=CYAN, width=2)
    label(draw, 1380, 811, f"MIXKIT  /  {record['id']}     {record['author']}", 19, WHITE)
    draw.line((1380, 858, 1860, 858), MUTED)
    for i in range(64):
        u, v = 1380+i%8*14, 884+i//8*14
        draw.rectangle((u, v, u+10, v+10), CYAN if i == cell else "#285166")
    label(draw, 1520, 892, "LIVE CROPS")
    label(draw, 1694, 892, "UNIQUE CLIPS")
    label(draw, 1520, 934, "64", 44, WHITE)
    label(draw, 1694, 934, f"{len({s.source for s, _ in row}):02d}", 44, CYAN)
    draw.line((40, 1048, 1320, 1048), PANEL, width=3)
    draw.line((40, 1048, 40+1280*(t+1)/count, 1048), CYAN, width=3)
    return image


def comparison(items, t):
    image = Image.new("RGB", (1920, 1080), INK)
    draw = ImageDraw.Draw(image)
    label(draw, 48, 65, "BAD APPLE!!   /   OCEAN", 36, WHITE)
    label(draw, 1872, 73, f"FRAME   {START+t:04d}     /     30 FPS", 20, CYAN, "rt")
    w = 888 if len(items) == 2 else 584
    h = w*3//4
    for i, (title, item) in enumerate(items):
        x = 48+i*((1824-w)//(len(items)-1))
        y = (1080-h)//2
        image.paste(item.resize((w, h), Image.Resampling.LANCZOS), (x, y))
        label(draw, x, y+h+24, title, 24, CYAN)
    return image


def export(output, source, records, plans, tiles, locator, focus, frames, pts):
    for name in plans:
        print(f"Encoding {name}", flush=True)
        with encoder(output / f"{name}_main.mp4", source, pts[0], (1280, 960)) as write:
            for t in range(COUNT):
                main = mosaic(tiles[name][t])
                write(main)
                if START+t in SAMPLES:
                    main.save(output / f"{name}_main_{START+t}.png")
        if name in TITLES:
            with encoder(output / f"{name}.mp4", source, pts[0]) as write:
                for t, row in enumerate(plans[name]):
                    cell = focus[name][t]
                    image = dashboard(mosaic(tiles[name][t]), frames[t], name, t, row, cell,
                                      tiles[name][t, cell], locator[name][t], records, pts[t])
                    write(image)
                    if START+t in SAMPLES:
                        image.save(output / f"{name}_{START+t}.png")
    if "b1_fixed" not in plans:
        return
    for filename, labels in [("camera", [("b1_fixed", "V6-B1   /   FIXED"), ("b1", "V6-B1   /   MOVING")]),
                             ("sync", [("original", "ORIGINAL"), *TITLES.items()])]:
        with encoder(output / f"{filename}.mp4", source, pts[0]) as write:
            for t in range(COUNT):
                items = [(title, Image.fromarray(frames[t]) if key == "original" else mosaic(tiles[key][t]))
                         for key, title in labels]
                image = comparison(items, t)
                write(image)
                if START+t == 944:
                    image.save(output / f"{filename}_944.png")


def render_ocean(data: Path, output: Path, source: Path, wall_only=False):
    if not wall_only and not source.is_file():
        raise FileNotFoundError("Supply the original 4:3 video via --source-video or data/bad_apple_source.mp4")
    records = audit(data, output)
    wall(data, output, records)
    print("Ocean wall ready. Building native-time library…", flush=True)
    cv2.setNumThreads(1)
    faiss.omp_set_num_threads(4)
    gray, colour = proxies(data, records)
    index, meta, pool, stats = build_library(gray, colour, data, records)
    (output / "footage.json").write_text(json.dumps(stats, indent=2))
    if wall_only:
        return
    frames, cells, pts = original(source)
    targets = [255-cells, cells]
    hits = retrieve(index, meta, targets)
    del index
    print(f"{len(meta)} contour anchors. Matching B1 and fixed baseline…", flush=True)
    white = match(targets[0], 0, gray, colour, pool, hits, records, baseline=True)
    print("Matching B2…", flush=True)
    dark = match(targets[1], 1, gray, colour, pool, hits, records)
    del gray, colour
    plans = {"b1": timeline(white["moving"]), "b2": timeline(dark["moving"]),
             "b1_fixed": timeline(white["fixed"])}
    focus = {k: focus_cells(v, cells) for k, v in plans.items()}
    for name, plan in plans.items():
        trace(plan, focus[name], records, pts, output / f"{name}_tracks.json")
    print("Replaying crops at native resolution…", flush=True)
    tiles, locator = assemble(data, records, plans, focus)
    report = {k: metrics(v, tiles[k], targets[int(k == "b2")], records) for k, v in plans.items()}
    (output / "report.json").write_text(json.dumps(report, indent=2))
    export(output, source, records, plans, tiles, locator, focus, frames, pts)
