"""Render bounded E/V4 experiments from native Helioviewer RGB; no synthesized pixels."""

import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np
from PIL import Image, ImageOps

from .mars_quadtree import GAP, ORIGIN, SIZE, Leaf, draw_sheet
from .render import video_pipes
from .sun import audio_offset, dashboard, measure
from .sun_cd import STILLS, focus_tile
from .sun_composition import Composition, shapes
from .sun_event_bank import Disks, EventBank, control, timelines
from .sun_event_metrics import evaluate
from .sun_events import E, ROOT, SEED, V
from .sun_regions import LOOK


def _control_plans(plans):
    for current, _ in plans:
        yield [Leaf(x//20, y//15, (r-x)//20, 0) for x, y, r, _ in current], current


def _verify_sheet(folder, record, rows, width):
    expected = Image.new("RGB", SIZE)
    loaded = {}
    for event, (l, t, r, b, x, y, w, i, turn) in zip(record["events"], record["crops"], strict=True):
        path = ROOT / rows[event][i]["file"]
        if path not in loaded:
            with Image.open(path) as source:
                loaded[path] = source.convert("RGB").resize((width, width), Image.Resampling.LANCZOS)
        tile = loaded[path].crop((x, y, x+w, y+3*w//4))
        if turn >= 4:
            tile = ImageOps.mirror(tile)
        if turn % 4:
            tile = tile.rotate(turn % 4 * 90, expand=True)
        tile = tile.resize((r-l, b-t), Image.Resampling.LANCZOS)
        expected.paste(tile.crop((1, 1, r-l-1, b-t-1)), (l+1, t+1))
    name = f"{record['frame']:05d}.png"
    hud = Image.open(folder / f"frame_{name}")
    x, y = ORIGIN
    if not (expected.tobytes() == hud.crop((x,y,x+SIZE[0],y+SIZE[1])).tobytes()
            == Image.open(folder/f"main_{name}").tobytes()):
        raise ValueError(f"Raw JPEG mismatch in {name}")


def verify(video, movie, folder, rows, width, offset):
    records = list(map(json.loads, (folder/"frames.jsonl").read_text().splitlines()))
    tiles = verified = 0
    previous = {}
    for record in records:
        fresh = {}
        for event, obs, crop in zip(record["events"], record["ids"], record["crops"], strict=True):
            l, t, r, b, x, y, w, i, turn = crop
            if not (0 <= i < len(rows[event]) and rows[event][i]["id"] == obs
                    and 0 <= x <= width-w and 0 <= y <= width-3*w//4 and turn in (0, 2, 4, 6)):
                raise ValueError("Invalid source geometry or observation")
            key = (l,t,r,b,event,x,y,w,turn)
            if key in previous and previous[key]+1 != i:
                raise ValueError(f"Broken clock at {record['frame']}: {key}")
            fresh[key] = i
            tiles += 1
        previous = fresh
        if (folder/f"main_{record['frame']:05d}.png").exists():
            _verify_sheet(folder, record, rows, width)
            verified += len(fresh)
    verify_mux(video, movie, folder, len(records), offset, tiles, verified)


def verify_mux(video, movie, folder, count, offset, tiles, verified):
    streams = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,nb_frames,duration,start_time", "-of", "json", str(movie)]))["streams"]
    if [s["codec_name"] for s in streams] != ["h264","aac"] or int(streams[0]["nb_frames"]) != count:
        raise ValueError("Unexpected mux")

    def wave(path, start):
        return np.frombuffer(subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-ss", str(start),
            "-t", f"{count/30:.6f}", "-vn", "-ac", "1", "-ar", "44100", "-f", "f32le", "-"]), dtype="f")
    a, b = wave(video, offset), wave(movie, 0)
    n = min(len(a),len(b))
    corr = np.fft.irfft(np.fft.rfft(a[:n])*np.conj(np.fft.rfft(b[:n])), n=n)
    lag = int(corr.argmax())
    report = dict(tiles=tiles, verified_png_tiles=verified, streams=streams, audio_lag_samples=lag if lag<n/2 else lag-n,
                  correlation=float(corr.max()/np.linalg.norm(a[:n])/np.linalg.norm(b[:n])),
                  mp4_sha256=hashlib.sha256(movie.read_bytes()).hexdigest())
    (folder/"verification.json").write_text(json.dumps(report, indent=2))


def render(video: Path, mode: str):
    root = E if mode.startswith("e") else V
    if mode == "eight":
        from .sun_eight import CUT_COST, MIN_SHOT, ROOT as root, EightBank
    elif mode == "specialists":
        from .sun_library import OUT as root, front_bank
    root.mkdir(exist_ok=True, parents=True)
    movie = root / f"{mode}.mp4"
    if movie.exists() or (root/mode).exists():
        raise FileExistsError(f"Already rendered: {mode}")
    start, end = (900, 1050) if mode in ("e4", "c", "fronts", "specialists", "eight") else (932, 956)
    width = 1024 if mode in ("e2", "e3") else 2048
    offset = audio_offset(video, start, end)
    faiss.omp_set_num_threads(2)
    began = time.perf_counter()
    plans = None
    if mode in ("specialists", "eight"):
        from .sun_library import LIBRARY
        groups = json.loads((LIBRARY/"catalog.json").read_text())
    elif mode == "e1":
        groups, plans = control()
    else:
        groups = timelines(mode)
    disks = Disks(groups, width)
    if mode == "eight":
        bank = EightBank(disks)
    else:
        bank = None if plans or mode in ("fronts", "specialists") else EventBank(disks, end-start)
    print(mode, "ready", disks.shape, flush=True)
    with TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp)
        folder = staging/mode
        folder.mkdir()
        path = staging/movie.name
        (folder/"catalog.json").write_text(json.dumps(dict(source="NASA/SDO/AIA 171 Å via Helioviewer",
            display_width=width, native_jpeg_width=2048, events=groups), indent=2))
        previous, last, focus = {}, None, None
        records = []
        ready = time.perf_counter()
        with video_pipes(video, path, start, end-start, frame_pts=offset) as (stream, sink):
            originals = list(stream)
            gray = [im.convert("L") for im in originals]
            if mode in ("fronts", "specialists"):
                from .sun_fronts import build
                plans = (build(disks, gray, folder, baseline="fronts", library=front_bank(disks))
                         if mode == "specialists" else build(disks, gray, folder))
            if plans:
                pipeline = _control_plans(plans)
            elif mode == "eight":
                pipeline = bank.plan(gray, folder)
            else:
                goals = shapes(gray, True)
                wall = Composition(bank)
                policy = None
                if mode in ("a", "b", "c"):
                    from .sun_joint import MotionPolicy
                    policy = MotionPolicy(mode, disks, gray)
                pipeline = wall.plan(goals, end=len(gray), policy=policy)
            for i, (leaves, current) in enumerate(pipeline):
                number = start+i
                panel = Image.new("RGB", SIZE)
                crops, events, ids = [], [], []
                for box, clip in current.items():
                    l, t, r, b = box
                    native = disks.native(clip)
                    tile = native.image(disks).resize((r-l, b-t), Image.Resampling.LANCZOS)
                    panel.paste(tile, (l, t))
                    event = disks.keys[clip.index]
                    local = disks.local[clip.index]
                    events.append(event)
                    crops.append([*box, native.x, native.y, native.width, local, native.turn])
                    ids.append(disks.rows[clip.index]["id"])
                sheet = draw_sheet(panel, leaves, "black")
                if plans:
                    box = plans[i][1]
                    focus = box, current[box]
                else:
                    focus = focus_tile(current, focus, disks.gray)
                box, c = focus
                # Use event-local indices in the HUD, including the first speed sample.
                event = disks.keys[c.index]
                series = groups[event]
                clock = disks.local[c.index]
                elapsed = series[max(1,clock)]["epoch"] - series[max(1,clock)-1]["epoch"]
                display_rows = list(disks.rows)
                if clock == 0 and c.index:
                    display_rows[c.index-1] = dict(epoch=series[0]["epoch"]-elapsed)
                canvas, _ = dashboard(originals[i], sheet, number, (box, disks.native(c)),
                                      len(current), disks, display_rows)
                sink.write(canvas.tobytes())
                if number in STILLS or number in (start, end-1):
                    canvas.save(folder/f"frame_{number:05d}.png")
                    sheet.save(folder/f"main_{number:05d}.png")
                target = ImageOps.invert(gray[i].resize(SIZE, Image.Resampling.LANCZOS))
                metrics, last = measure(target, panel, current, previous, last)
                records.append(dict(frame=number, crops=crops, focus=box, events=events, ids=ids,
                                    resolutions=[width]*len(crops), **metrics))
                previous = current
                if len(records) % 30 == 0:
                    print(mode, len(records), flush=True)
        finished = time.perf_counter()
        from .sun_joint import score_playback
        flow = score_playback(records, disks, gray)
        with (folder/"frames.jsonl").open("w") as manifest:
            for record in records:
                manifest.write(json.dumps(record, allow_nan=False)+"\n")
        elapsed = finished-ready
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        summary = dict(mode=mode, start_frame=start, end_exclusive=end, frames=len(records), origin=ORIGIN,
                       gap=GAP, index_seconds=ready-began, render_seconds=elapsed, fps=len(records)/elapsed,
                       python_peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024,
                       seed=SEED, lookahead=LOOK.tolist(), candidates=bank.count if bank else 0,
                       event_counts={k:len(v) for k,v in groups.items()}, audio_start_seconds=offset,
                       flow=flow, target_inverted=True, resolution=width)
        if mode == "eight":
            summary.update(grid=8, adaptive=False, cut_cost=CUT_COST, min_shot=MIN_SHOT,
                           lookahead="offline, entire preview")
        elif not plans:
            summary.update(inherited=wall.inherited, restored=wall.restored)
            if policy:
                summary.update(policy=policy.report())
        elif mode in ("fronts","specialists"):
            fronts = json.loads((folder/"fronts.json").read_text())
            summary.update(candidates=fronts["windows"], removed_cuts=fronts["removed_cuts"],
                           baseline="fronts" if mode=="specialists" else "c", lookahead=list(range(12)))
        for key in ("tiles","binary_match","dark_iou","light_iou","edge_error"):
            summary[key+"_mean"] = float(np.mean([r[key] for r in records if r[key] is not None]))
        (folder/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
        disks.load.cache_clear()
        verify(video, path, folder, groups, width, offset)
        visual = evaluate(video, path, folder)
        print(mode, "IoU", summary["light_iou_mean"], "zoom", visual["tile_sizes"]["pure_figure_zoom_gt_1_25_share"],
              "flow", flow, flush=True)
        folder.rename(root/mode)
        path.rename(movie)
