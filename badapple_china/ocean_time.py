"""V6: compete short takes against V5 only near moving, narrow silhouettes."""

from collections import defaultdict
from dataclasses import dataclass, replace
import json

import cv2
import faiss
import numpy as np

from .ocean import original
from .ocean_detail import detail_weights, export_detail
from .ocean_match import THRESHOLD, TICK, Shot, footprint
from .ocean_motion import previews, track
from .ocean_shapes import INDEX, load, shape_search
from .ocean_sources import COUNT, DIV, START, audit, proxies


@dataclass(frozen=True)
class Take:
    start: int
    stop: int
    shot: Shot
    kind: str
    cost: float = 0.


def events(target, weights):
    """Detect crossings before considering the baseline edit points."""
    fill = target.mean((1, 2))/255
    strength = weights.mean((1, 2))-1
    change = np.abs(np.diff(target.astype(np.float32), axis=0)).mean((1, 2))
    speed = np.maximum(np.r_[0, change], np.r_[change, 0])
    active = (strength > .5) & (fill > .035) & (fill < .5)
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    for a, b in edges.reshape(-1, 2).tolist():
        peak = speed[a:b].max()
        if b-a < 2 or peak < 20:
            continue
        fast = peak >= 50
        minimum = 3 if fast else 6
        if b-a < minimum:
            a = max(0, a-(minimum-(b-a))//2)
            b = min(len(target), a+minimum)
            a = b-minimum
        if b-a <= 12:
            yield a, b, fast


def intervals(a, b, crossings):
    """Legal subintervals of a V5 take. Never fragment a plain background."""
    points = {a, b}
    for start, stop, fast in crossings:
        if min(b, stop)-max(a, start) < 2:
            continue
        points.update(t for t in (start, stop) if a+3 <= t <= b-3)
        if fast and stop-start >= 6:
            mid = (start+stop)//2
            if a+3 <= mid <= b-3:
                points.add(mid)
    for u in sorted(points):
        for v in sorted(points):
            if v-u < 3 or (u, v) == (a, b):
                continue
            overlaps = [(min(v, y)-max(u, x), fast) for x, y, fast in crossings]
            if any(n >= 2 and fast for n, fast in overlaps) and v-u <= 9:
                yield u, v, "fast"
            elif any(n >= 3 for n, _ in overlaps) and 6 <= v-u <= 12:
                yield u, v, "fine"
            elif u == a or v == b or any(x == v or y == u for x, y, _ in crossings):
                # A short gap can be exposed *between* two crossings. Only
                # the existing take can fill it, not a new unrelated source.
                yield u, v, "hold"


def subshot(rows, cell, a, b, ids):
    entry = rows[a]["cells"][cell]
    return Shot(ids[entry["id"]], entry["frame"], *entry["rect"], entry["ccw"]//90, entry["mirror"],
                positions=tuple(tuple(row["cells"][cell]["rect"][:2]) for row in rows[a:b]))


def take_cost(pixels, ref, weights):
    """Additive over frames so a cut never improves a score just by resetting an average."""
    truth, bright = ref >= 128, pixels >= THRESHOLD
    mismatch = (truth != bright)
    diff = (pixels.astype(np.float32)-35)/176 - ref/255.
    spatial = ((diff**2 + .65*mismatch)*weights).mean((1, 2))
    union = (truth | bright).sum((1, 2))
    spill = mismatch.sum((1, 2))/np.maximum(64, union)
    return float((spatial + .45*spill).sum())


def select(options, end):
    """Cheapest edit with a cost per cut; adjacent shots cannot jump within a film."""
    suffix = {end: [(0., [])]}
    for start in sorted(options, reverse=True):
        best = {}
        for take in options[start]:
            s = take.shot.source
            for score, tail in suffix.get(take.stop, ()):
                if tail and tail[0].shot.source == s:
                    continue
                total = score + take.cost + (.58 if tail else 0)
                if s not in best or total < best[s][0]:
                    best[s] = (total, [take, *tail])
                break
        suffix[start] = sorted(best.values(), key=lambda pair: pair[0])[:2]
    return suffix[0][0][1]


def stable_takes(rows, cell, fill, cuts, records, ids):
    """Offer a single uninterrupted camera across edits inside a stable run.

    Extend a locked-off neighbour only. Trim the other shot at the edge of
    the uniform interval, leaving at least six frames at either transition.
    """
    for mask, minimum in ((fill < .025, 60), (fill > .975, 30)):
        for u, v in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).tolist():
            if v-u < minimum:
                continue
            for a, k, b in zip(cuts, cuts[1:], cuts[2:]):
                if not a <= u < k < v <= b:
                    continue
                for left, right in ((a, k), (k, b)):
                    original_take = subshot(rows, cell, left, right, ids)
                    if len(set(original_take.positions)) != 1:
                        continue
                    start = a if u-a < 6 or left == a else u
                    stop = b if b-v < 6 or right == b else v
                    first = original_take.first-int(TICK[left-start])
                    if first < 0 or first+TICK[stop-start-1] >= records[original_take.source]["frames"]:
                        continue
                    shot = replace(original_take, first=first, positions=())
                    yield Take(start, stop, shot, "stable")
                    if start > a:
                        yield Take(a, start, subshot(rows, cell, a, start, ids), "hold")
                    if stop < b:
                        yield Take(stop, b, subshot(rows, cell, stop, b, ids), "hold")


def moving_foam(shot, stream, age):
    """Measure motion in a fixed source rectangle, not movement due to the pan."""
    frame, _, _ = shot.at(age)
    if frame < 4 or frame+4 >= len(stream):
        return False
    before, centre, after = [shot.extract(stream[frame+offset], age, DIV, (32, 24)).astype(np.int16)
                             for offset in (-4, 0, 4)]
    delta = np.maximum(np.abs(centre-before), np.abs(centre-after))
    bright = centre >= THRESHOLD
    return delta.mean() >= 8 and bright.any() and np.mean(delta[bright] < 12) < .75


def sustained_motion(shot, stream, ref):
    """A moving edge at the anchor alone can hide a static rock later in the pan."""
    visible = np.flatnonzero(ref.mean((1, 2)) > .035*255)
    return sum(moving_foam(shot, stream, t) for t in visible) > len(visible)/2


def plan_windows(rows, target, weights, records):
    ids = {r["id"]: i for i, r in enumerate(records)}
    holds, queries, jobs = [], {}, []
    for cell in range(64):
        crossings = list(events(target[:, cell], weights[:, cell]))
        cuts = [t for t, row in enumerate(rows) if row["cells"][cell]["age"] == 0]+[COUNT]
        fill = target[:, cell].mean((1, 2))/255
        holds.extend((cell, take) for take in stable_takes(rows, cell, fill, cuts, records, ids))
        for a, b in zip(cuts, cuts[1:]):
            base = subshot(rows, cell, a, b, ids)
            holds.append((cell, Take(a, b, base, "baseline")))
            for u, v, kind in intervals(a, b, crossings):
                shot = subshot(rows, cell, u, v, ids)
                if shot.first+TICK[v-u-1] < records[shot.source]["frames"]:
                    holds.append((cell, Take(u, v, shot, "hold")))
                if kind == "hold":
                    continue
                # Separate queries on either side of a change of direction.
                for group in np.array_split(np.arange(u, v), 2):
                    pivot = int(group[weights[group, cell].mean((1, 2)).argmax()])
                    key = (cell, pivot)
                    queries[key] = target[pivot, cell]
                    jobs.append((u, v, kind, key))
    return holds, queries, jobs


def edit(rows, target, weights, records, data):
    holds, queries, jobs = plan_windows(rows, target, weights, records)
    hits = shape_search(load(data, records), queries, limit=56)
    print(f"Testing {len(queries)} poses at detail crossings", flush=True)
    # Decode one film at a time. Keep only costs and native rectangles, not
    # the entire catalogue of decoded videos in memory.
    work = defaultdict(list)
    for cell, take in holds:
        work[take.shot.source].append((cell, take, None))
    for a, b, kind, key in jobs:
        cell, t = key
        for _, seed in hits.get(key, [])[:56 if kind == "fast" else 12]:
            shot = replace(seed, first=seed.first-int(TICK[t-a]))
            work[shot.source].append((cell, Take(a, b, shot, kind), t-a))
    choices = [defaultdict(list) for _ in range(64)]
    for s, tasks in sorted(work.items()):
        gray, _ = proxies(data, [records[s]])
        stream = gray[0]
        for cell, take, pivot in tasks:
            a, b, shot = take.start, take.stop, take.shot
            ref, priority = target[a:b, cell], weights[a:b, cell]
            if pivot is not None:
                if shot.first < 0 or shot.first+TICK[b-a-1] >= len(stream):
                    continue
                shot = track(shot, stream, records[s]["top"], ref, priority, pivot, take.kind == "fast")
                if shot is None or not sustained_motion(shot, stream, ref):
                    continue
            if shot.first+TICK[b-a-1] >= len(stream):
                continue
            price = take_cost(previews(shot, stream, range(b-a)), ref, priority)
            if take.kind == "stable":
                # Prefer a long hold when an extra early cut only gives
                # marginally better agreement on uniform water.
                price -= .15
            choices[cell][a].append(replace(take, shot=shot, cost=price))
        del stream, gray
        print(f"Scored {len(tasks)} takes from {records[s]['id']}", flush=True)

    ids = {r["id"]: i for i, r in enumerate(records)}
    occupied = [{(ids[c["id"]], c["frame"], *c["rect"]) for c in r["cells"]} for r in rows]
    plan = [[None]*64 for _ in range(COUNT)]
    cuts = np.array([sum(c["age"] == 0 for c in r["cells"]) for r in rows])
    report = []
    for cell, available in enumerate(choices):
        for t, row in enumerate(rows):
            c = row["cells"][cell]
            occupied[t].remove((ids[c["id"]], c["frame"], *c["rect"]))
        legal = {}
        for start, takes in available.items():
            if cuts[start] >= 5 and rows[start]["cells"][cell]["age"] != 0:
                continue
            legal[start] = [take for take in takes if not any(
                footprint(take.shot, t-start) in occupied[t] for t in range(start, take.stop))]
        for take in select(legal, COUNT):
            a, b = take.start, take.stop
            if rows[a]["cells"][cell]["age"] != 0:
                cuts[a] += 1
            for j in range(b-a):
                occupied[a+j].add(footprint(take.shot, j))
                plan[a+j][cell] = (take.shot, j)
            report.append(dict(cell=cell, start=START+a, stop=START+b, kind=take.kind,
                               id=records[take.shot.source]["id"], cost=take.cost))
    return plan, report


def render_adaptive(data, output, source, baseline):
    if output.resolve() == baseline.resolve():
        raise ValueError("Keep the timing experiment separate from V5")
    if not all(p.is_file() for p in (data/INDEX, baseline/"b1_tracks.json", baseline/"b1_main.mp4")):
        raise FileNotFoundError("Run ocean-shapes and ocean-video --motion first")
    rows = json.loads((baseline/"b1_tracks.json").read_text())
    frames, cells, pts = original(source)
    if [row["pts"] for row in rows] != pts:
        raise ValueError("The baseline timeline and supplied original are not aligned")
    cv2.setNumThreads(1)
    faiss.omp_set_num_threads(4)
    records = audit(data, output)
    plan, report = edit(rows, 255-cells, detail_weights(frames), records, data)
    (output/"timing.json").write_text(json.dumps(report, indent=2))
    export_detail(data, output, source, baseline, records, frames, cells, pts, plan, ("v5", "v6"))
