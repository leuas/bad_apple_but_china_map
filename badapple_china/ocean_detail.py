"""V3: refine V2's white surf shots without changing the 8x8 sampling grid."""

from dataclasses import replace
import json
from pathlib import Path

import cv2
import faiss
import numpy as np
from PIL import Image, ImageDraw

from .ocean import (CYAN, INK, WHITE, assemble, encoder, export, focus_cells, label, metrics,
                    original, timeline, trace)
from .ocean_match import (MIN_SHOT, THRESHOLD, TICK, Segment, Shot, best_path, descriptor, footprint)
from .ocean_sources import COUNT, DIV, FPS, START, audit, proxies, read_video


def detail_weights(frames):
    """Find slender projections AND the gaps between them before splitting into cells."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    weights = []
    for rgb in frames:
        gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (512, 384), interpolation=cv2.INTER_AREA)
        figure = (gray < 128).astype(np.uint8)
        thin = cv2.morphologyEx(figure, cv2.MORPH_TOPHAT, kernel)
        gap = cv2.morphologyEx(figure, cv2.MORPH_BLACKHAT, kernel)
        # Give the water immediately around a fingertip some weight too: a
        # solid patch of foam that fills the gaps is not a good match.
        surround = cv2.dilate(thin | gap, np.ones((17, 17), np.uint8))
        priority = thin * 2.5 + gap * 2.5 + 2.5 * surround
        weights.append(cv2.resize(priority.astype(np.float32), (256, 192), interpolation=cv2.INTER_AREA))
    return 1 + np.stack(weights).reshape(-1, 8, 24, 8, 32).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 24, 32)


def candidate_shots(library, targets, keys, *, index=None, limit=56):
    """Look up the critical pose, not necessarily frame five of the shot."""
    if not keys:
        return {}
    meta = library["anchor"]
    if index is None:
        previews = library["gray"]
        index = faiss.IndexFlatL2(384)
        for start in range(0, len(meta), 8192):
            index.add(descriptor(previews[start:start+8192]))
    queries = np.stack([cv2.resize(targets[t, cell], (16, 12), interpolation=cv2.INTER_AREA)
                        for cell, t in keys])
    transforms = [queries, queries[:, :, ::-1], queries[:, ::-1, ::-1], queries[:, ::-1]]
    distance, ids = index.search(descriptor(np.concatenate(transforms)), min(64, len(meta)))
    ids = ids.reshape(4, len(keys), -1)
    distance = distance.reshape(ids.shape)
    candidates = {}
    for j, key in enumerate(keys):
        shots = []
        for pos in distance[:, j].ravel().argsort():
            flip, rank = divmod(int(pos), ids.shape[-1])
            s, frame, x, y, w, h, turn = meta[ids[flip, j, rank]].tolist()
            # Avoid spending the whole budget on near-identical rotations.
            if any(old.source == s and abs(old.first-frame) < 20 and
                   abs(old.x-x) < w/3 and abs(old.y-y) < h/3 for old in shots):
                continue
            shots.append(Shot(s, frame, x, y, w, h, turn + 2*(flip//2), bool(flip % 2)))
            if len(shots) >= limit:
                break
        candidates[key] = shots
    return candidates


def camera_path(costs, step):
    """Shortest path in a bounded xy lattice, then smooth the *camera*, never the video."""
    cumulative = costs.copy()
    for i in range(1, len(costs)):
        # A square neighbourhood bounds both velocity components. A small
        # per-step charge favours the motion already present in the footage.
        prev = cumulative[i-1]
        for _ in range(step):
            prev = np.minimum(prev, cv2.erode(prev, None) + .006)
        cumulative[i] += prev
    y, x = np.unravel_index(cumulative[-1].argmin(), costs.shape[1:])
    path = [(x, y)]
    yy, xx = np.mgrid[-step:step+1, -step:step+1]
    penalty = .006 * np.maximum(np.abs(xx), np.abs(yy))
    for layer in cumulative[-2::-1]:
        a, b = max(0, y-step), max(0, x-step)
        region = layer[a:y+step+1, b:x+step+1]
        scores = region + penalty[a-y+step:a-y+step+region.shape[0], b-x+step:b-x+step+region.shape[1]]
        j, i = np.unravel_index(scores.argmin(), scores.shape)
        x, y = b+i, a+j
        path.append((x, y))
    xy = np.array(path[::-1], np.float32)
    # Convex averaging preserves the velocity bound and the sensor bounds.
    # Damp only the bends exceeding the acceleration budget. Blurring the
    # entire track on every iteration would erase quick direction changes.
    for _ in range(32):
        bend = np.diff(xy, n=2, axis=0)
        if np.abs(bend).max(initial=0) <= step/3:
            break
        xy[1:-1] += .25 * (bend - np.clip(bend, -step/4, step/4))
    else:
        # Always feasible: a straight line between the same endpoints.
        xy = np.linspace(xy[0], xy[-1], len(xy))
    return xy


def cost_volume(shot, frames, top, target, weight, radius, pivot):
    """Measure whole-crop errors for a lattice of native sensor positions."""
    n = len(target)
    if shot.first < 0 or shot.first + TICK[n-1] >= len(frames):
        return None
    w, h = (18, 24) if shot.turn % 2 else (24, 18)
    unit = shot.width / w
    limit = np.array([frames.shape[2]*DIV-shot.width, frames.shape[1]*DIV-shot.height])
    span = np.minimum(np.floor((limit-[0, top])/unit).astype(int), 2*radius)
    origin = np.clip(np.array([shot.x, shot.y]) - radius*unit, [0, top], limit-span*unit)
    # Sample an expanded source window, keeping the final crop exactly 4:3.
    x, y = np.rint(origin/DIV).astype(int)
    right, bottom = np.rint((origin+span*unit+[shot.width, shot.height])/DIV).astype(int)
    costs = np.empty((n, span[1]+1, span[0]+1), np.float32)
    for age in range(n):
        patch = frames[shot.first+TICK[age], y:bottom, x:right]
        view = cv2.resize(patch, (w+span[0], h+span[1]), interpolation=cv2.INTER_AREA).astype(np.float32)
        # Invert the rigid transform on descriptors, not on the source pixels.
        query, priority = target[age], weight[age]
        if shot.mirror:
            query, priority = query[:, ::-1], priority[:, ::-1]
        q = cv2.resize(np.rot90(query, -shot.turn), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)/255
        p = cv2.resize(np.rot90(priority, -shot.turn), (w, h), interpolation=cv2.INTER_AREA)
        # Weighted SSD via two cross-correlations, including the position-
        # dependent source energy. Only the scores use this soft threshold.
        feature = np.clip((view-35)/176, 0, 1)*.6 + .4*(view >= THRESHOLD).astype(np.float32)
        costs[age] = (cv2.matchTemplate(feature**2, p, cv2.TM_CCORR)
                      - 2*cv2.matchTemplate(feature, q*p, cv2.TM_CCORR)) / (w*h)
    if pivot is not None:
        # A shape hit describes a specific piece of foam, not just its film.
        # Permit registration error, but don't search an unrelated nearby wave.
        centre = (np.array([shot.x, shot.y])-origin)/unit
        yy, xx = np.indices(costs.shape[1:])
        costs[pivot] += .02*((xx-centre[0])**2 + (yy-centre[1])**2)
    return costs, origin, unit


def follow(shot, frames, top, target, weight, fast, *, pivot=None):
    """Measure every possible rigid crop in a neighbourhood around a retrieved anchor."""
    volume = cost_volume(shot, frames, top, target, weight, 26 if fast else 14, pivot)
    if volume is None:
        return None
    costs, origin, unit = volume
    rapid = fast and np.abs(np.diff(target.astype(np.float32), axis=0)).mean((1, 2)).max() > 75
    xy = origin + unit*camera_path(costs, 5 if rapid else 3 if fast else 2)
    points = tuple(map(tuple, np.rint(xy).astype(int).tolist()))
    return replace(shot, x=points[0][0], y=points[0][1], dx=0, dy=0, positions=points)


def score(shot, frames, colour, ref, weights):
    """Final evaluation uses all 32x24 samples, penalizing warm sand, never grading it."""
    pixels = np.stack([shot.extract(frames[shot.first+TICK[a]], a, DIV, (32, 24)) for a in range(len(ref))])
    error = ((pixels.astype(np.float32)-35)/176 - ref/255.)**2
    mismatch = (pixels >= THRESHOLD) != (ref >= 128)
    colours = []
    for age in range(0, len(ref), 4):
        f, x, y = shot.at(age)
        colours.append(colour[f, y//12:(y+shot.height)//12, x//12:(x+shot.width)//12].mean((0, 1)))
    red, _, blue = np.mean(colours, axis=0)
    warm = max(0, red-blue+3)/255
    cost = ((error+.65*mismatch)*weights).mean()
    # Compensate for small foreground occupancy: adjacent white spray can
    # otherwise win by covering the tip and much of the water around it.
    if weights.mean() > 1.22 and ref.mean() < 95:
        truth, bright = ref >= 128, pixels >= THRESHOLD
        cost += .55 * (1 - (bright & truth).sum()/max(1, (bright | truth).sum()))
    return float(cost + .45*warm)


def intervals(rows, cell, strength):
    """Keep every original option and offer shorter paths around sustained detail."""
    cuts = [i for i, row in enumerate(rows) if row["cells"][cell]["age"] == 0] + [COUNT]
    for a, b in zip(cuts, cuts[1:]):
        yield a, b
        active = np.flatnonzero(strength[a:b] > .42) + a
        if len(active) < 3 or b-a < 2*MIN_SHOT:
            continue
        original_start = a
        mid = (active[0]+active[-1])//2
        if b-a >= 40 and active[-1]-active[0] < 24:
            start = max(a, mid-9)
            stop = min(b, mid+10)
            if start-a >= MIN_SHOT:
                yield a, int(start)
                a = int(start)
            if b-stop >= MIN_SHOT:
                yield a, int(stop)
                a = int(stop)
        elif len(active) >= 5:
            split = int(np.clip(mid, a+MIN_SHOT, b-MIN_SHOT))
            yield a, split
            a = split
        if a != original_start:
            yield a, b


def refine(rows, target, weights, records, gray, colour, library):
    ids = {r["id"]: i for i, r in enumerate(records)}
    strengths = weights.mean((2, 3))-1
    regions = [[] for _ in range(64)]
    keys = []
    for cell in range(64):
        for a, b in intervals(rows, cell, strengths[:, cell]):
            strength = strengths[a:b, cell]
            contrast = target[a:b, cell].std((1, 2))/128
            poses = []
            rapid = (strength > .85).sum() >= 2 and np.abs(
                np.diff(target[a:b, cell].astype(np.float32), axis=0)
            ).mean((1, 2)).max() > 75
            if contrast.max() > .2 and b-a <= 45:
                for group in np.array_split(np.arange(a, b), 4 if rapid else 2):
                    importance = (strength + .35*contrast)[group-a]
                    if importance.max() > .08:
                        poses.append((cell, int(group[importance.argmax()])))
            keys.extend(poses)
            regions[cell].append((a, b, poses, rapid))
    hits = candidate_shots(library, target, keys) if keys else {}
    occupied = [set() for _ in range(COUNT)]
    plans = []
    for cell, windows in enumerate(regions):
        options = {}
        for a, b, poses, rapid in windows:
            first = rows[a]["cells"][cell]
            base = Shot(ids[first["id"]], first["frame"], *first["rect"], first["ccw"]//90, first["mirror"],
                        positions=tuple(tuple(row["cells"][cell]["rect"][:2]) for row in rows[a:b]))
            ref, priority = target[a:b, cell], weights[a:b, cell]
            fast = (strengths[a:b, cell] > .28).sum() >= 2
            seeds = [base] if poses else []
            for key in poses:
                for seed in hits[key][:56 if rapid else 24 if fast else 7]:
                    seeds.append(replace(seed, first=seed.first-int(TICK[key[1]-a])))
            choices = options.setdefault(a, [])
            candidates = [base] if base.first + TICK[b-a-1] < len(gray[base.source]) else []
            for seed in seeds:
                s = seed.source
                candidate = follow(seed, gray[s], records[s]["top"], ref, priority, fast)
                if candidate is not None:
                    candidates.append(candidate)
            for shot in candidates:
                if any(footprint(shot, j) in occupied[a+j] for j in range(b-a)):
                    continue
                cost = score(shot, gray[shot.source], colour[shot.source], ref, priority)
                choices.append(Segment(shot, b-a, cost*(b-a), np.empty(0)))
        path = best_path(options)
        plans.append(path)
        t = 0
        for segment in path:
            for j in range(segment.length):
                occupied[t].add(footprint(segment.shot, j))
                t += 1
        if cell % 8 == 7:
            print(f"Refined {cell+1}/64 trajectories", flush=True)
    return timeline(plans)


def compare_detail(output, baseline, source, frames, pts, *, versions=("v2", "v3")):
    """Review only: these fixed loupe positions are never provided to the matcher."""
    videos = [read_video(p / "b1_main.mp4") for p in (baseline, output)]
    # Each view is the same region of the original and both decoded mosaics.
    centres = [(616, 145), (514, 419), (384, 472), (411, 505), (495, 470)]
    counts = np.zeros((2, 3), dtype=np.int64)
    if versions[-1] in ("v5", "v6", "v7"):
        from .ocean_motion import HandReview

        review = HandReview(versions)
    else:
        review = None
    with encoder(output / "detail.mp4", source, pts[0]) as write:
        for t, frame in enumerate(frames):
            images = [Image.fromarray(frame).resize((1280, 960))]
            images.extend(Image.fromarray(cv2.cvtColor(next(video), cv2.COLOR_BGR2RGB)) for video in videos)
            x, y = centres[t//FPS]
            box = (x-192, y-144, x+192, y+144)
            canvas = Image.new("RGB", (1920, 1080), INK)
            draw = ImageDraw.Draw(canvas)
            label(draw, 48, 35, "BAD APPLE!!  /  OCEAN    +    DETAIL STUDY", 30, WHITE)
            label(draw, 1872, 40, f"FRAME   {START+t:04d}", 22, CYAN, "rt")
            titles = {"v2": "V2   /   CONTINUITY", "v3": "V3   /   DETAIL", "v4": "V4   /   FOAM SHAPES",
                      "v5": "V5   /   MOTION", "v6": "V6   /   ADAPTIVE TIME", "v7": "V7   /   CONTINUITY"}
            for i, (image, title) in enumerate(zip(images, ("ORIGINAL", *(titles[v] for v in versions)))):
                left = 48 + i*620
                label(draw, left, 102, title, 21, CYAN)
                canvas.paste(image.resize((584, 438)), (left, 145))
                canvas.paste(image.crop(box).resize((584, 438)), (left, 607))
            write(canvas)
            if t+START in (944, 960, 1033, 1037, 1041, 1046, 1049):
                canvas.save(output / f"detail_{START+t}.png")
            if START+t >= 1026:
                if review:
                    review.add(START+t, images)
                # Cells 26 and 27 cover the finger above the knuckles. Exclude
                # the black gutters from both the reference and the observations.
                rois = [np.asarray(im.convert("L"))[361:479, 321:639] for im in images]
                truth = rois[0] < 128
                keep = np.ones_like(truth)
                keep[:, 158:160] = False
                for i, roi in enumerate(rois[1:]):
                    foam = roi >= THRESHOLD
                    counts[i] += [(truth & foam & keep).sum(), (truth & keep).sum(), (foam & keep).sum()]
    scores = {}
    for name, (hit, expected, found) in zip(versions, counts.tolist()):
        scores[name] = dict(recall=hit/max(1, expected), precision=hit/max(1, found),
                            iou=hit/max(1, expected+found-hit))
    (output / "finger.json").write_text(json.dumps(dict(frames=[1026, 1049], cells=[26, 27], **scores), indent=2))
    if review:
        review.save(output)


def render_detail(data: Path, output: Path, source: Path, baseline: Path):
    if output.resolve() == baseline.resolve():
        raise ValueError("Keep the V3 output separate from the V2 baseline")
    paths = [baseline / "b1_tracks.json", baseline / "b1_main.mp4", data / "library_v2.npz"]
    if not all(p.is_file() for p in paths):
        raise FileNotFoundError("First run ocean-video without --detail to generate the V2 timeline and library")
    rows = json.loads(paths[0].read_text())
    frames, cells, pts = original(source)
    if [row["pts"] for row in rows] != pts:
        raise ValueError("The V2 timeline and supplied original are not aligned")
    records = audit(data, output)
    cv2.setNumThreads(1)
    faiss.omp_set_num_threads(4)
    target = 255-cells
    weights = detail_weights(frames)
    print("V3: decoding the reviewed clips…", flush=True)
    with np.load(paths[2]) as library:
        if library["source_ids"].tolist() != [r["id"] for r in records]:
            raise ValueError("Regenerate the V2 library with the current catalogue")
        gray, colour = proxies(data, records)
        plan = refine(rows, target, weights, records, gray, colour, library)
        del gray, colour
    export_detail(data, output, source, baseline, records, frames, cells, pts, plan, ("v2", "v3"))


def export_detail(data, output, source, baseline, records, frames, cells, pts, plan, versions):
    focus = focus_cells(plan, cells)
    trace(plan, focus, records, pts, output / "b1_tracks.json")
    print("Replaying the selected shots at full resolution…", flush=True)
    tiles, locator = assemble(data, records, {"b1": plan}, {"b1": focus})
    report = metrics(plan, tiles["b1"], 255-cells, records)
    (output / "report.json").write_text(json.dumps({"b1": report}, indent=2))
    export(output, source, records, {"b1": plan}, tiles, locator, {"b1": focus}, frames, pts)
    compare_detail(output, baseline, source, frames, pts, versions=versions)
