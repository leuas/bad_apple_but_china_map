"""V7: choose whole V6-length shots jointly across the four adjoining edges."""

from collections import defaultdict
from dataclasses import dataclass, replace
import json

import cv2
import faiss
import numpy as np

from .ocean import original
from .ocean_detail import candidate_shots, detail_weights, export_detail, follow
from .ocean_match import HORIZON, THRESHOLD, TICK, Shot, footprint
from .ocean_motion import previews, refine_pan, trajectory
from .ocean_sources import COUNT, START, audit, proxies, read_video
from .ocean_time import subshot, take_cost


def neighbours(cell):
    """(neighbour, local side); sides are top, right, bottom, left."""
    row, col = divmod(cell, 8)
    if row:
        yield cell-8, 0
    if col < 7:
        yield cell+1, 1
    if row < 7:
        yield cell+8, 2
    if col:
        yield cell-1, 3


def borders(images):
    """Keep sample order consistent on either side of a gutter."""
    return (images[:, 0], images[:, :, -1], images[:, -1], images[:, :, 0])


def warm(rgb):
    red, _, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
    return (red > 50) & (red-blue > 15)


def chroma(rgb):
    red, green, blue = np.moveaxis(rgb.astype(np.float32), -1, 0)
    return np.stack((green-red, blue-red), axis=-1)


def palette(rgb, bright):
    """Compare natural colours to cool water and near-neutral foam; never alter RGB."""
    desired = np.where(bright[..., None], [4, 7], [18, 31])
    deviation = np.abs(chroma(rgb)-desired).mean(-1)
    return float(.004*deviation.mean() + .65*warm(rgb).mean())


def join_cost(a, b, wanted_a, wanted_b):
    """A dark gap in a continuous stroke and a false bridge are both errors.

    Where the original changes polarity right at the seam, matching the two
    colours to each other would erase that edge, so don't charge for it.
    """
    same = wanted_a == wanted_b
    connected = wanted_a & wanted_b
    wrong = (a[..., 0] >= THRESHOLD) != wanted_a
    broken = connected & ((a[..., 0] < THRESHOLD) | (b[..., 0] < THRESHOLD))
    colour_jump = np.abs(a[..., 1:]-b[..., 1:]).mean(-1)
    luma_jump = np.abs(a[..., 0]-b[..., 0])
    return float((.24*wrong + .48*broken + same*(.001*colour_jump + .00045*luma_jump)).mean())


def seam_weights(target, weights):
    """Emphasize intended crossings on both sides, including narrow gaps."""
    result = weights.copy()
    for cell in range(64):
        sides = borders(target[:, cell])
        for other, side in neighbours(cell):
            across = borders(target[:, other])[(side+2) % 4]
            crossing = (sides[side] >= 128) & (across >= 128)
            # Apply to the first two descriptor samples in from each edge.
            for inset in range(2):
                views = borders(result[:, cell, inset:24-inset, inset:32-inset])
                n = crossing.shape[1]
                views[side][:] += (2 + 8*crossing[:, inset:n-inset]) / (1+inset)
    return result


def motion_deviation(foam, truth):
    """Compare position and displacement, penalizing disappearing small features."""
    def centres(mask):
        count = mask.sum((1, 2))
        y, x = np.indices(mask.shape[1:])
        points = np.column_stack([(mask*axis).sum((1, 2)) for axis in (x, y)])
        return points / np.maximum(count[:, None], 1), count > 8

    observed, found = centres(foam)
    expected, present = centres(truth)
    delta = observed-expected
    valid = present & found
    position = np.where(valid, np.linalg.norm(delta, axis=1), 24*(present != found))
    pairs = valid[1:] & valid[:-1]
    speed = np.linalg.norm(np.diff(delta, axis=0), axis=1)
    return float(position.mean() + np.mean(speed*pairs))


@dataclass
class Option:
    shot: Shot
    kind: str
    error: float
    mismatch: float
    overlap: float
    warmth: float
    colour: float
    movement: float
    edges: tuple
    age: int = 0


def measure(shot, kind, gray, colour, ref, weights, *, start_age=0):
    ages = range(start_age, start_age+len(ref))
    pixels = previews(shot, gray, ages)
    rgb = []
    for age in ages:
        t, x, y = shot.at(age)
        patch = colour[t, y//12:(y+shot.height)//12, x//12:(x+shot.width)//12]
        tile = np.rot90(patch, shot.turn)
        if shot.mirror:
            tile = tile[:, ::-1]
        rgb.append(cv2.resize(tile, (32, 24), interpolation=cv2.INTER_LINEAR))
    rgb = np.stack(rgb)
    truth = ref >= 128
    foam = pixels >= THRESHOLD
    overlap = (foam & truth).sum()/max(1, (foam | truth).sum())
    # Copy just the edges; a slice would keep the whole video window alive.
    edges = tuple(edge.copy() for edge in borders(np.concatenate((pixels[..., None], chroma(rgb)), axis=-1)))
    return Option(shot, kind, take_cost(pixels, ref, weights)/len(ref),
                  float((foam != truth).mean()), float(overlap), float(warm(rgb).mean()),
                  palette(rgb, truth), motion_deviation(foam, truth) if len(ref) > 1 else 0., edges, start_age)


def windows(rows, target, weights, records):
    ids = {r["id"]: i for i, r in enumerate(records)}
    for cell in range(64):
        cuts = [t for t, row in enumerate(rows) if not row["cells"][cell]["age"]]+[COUNT]
        for start, end in zip(cuts, cuts[1:]):
            shot = subshot(rows, cell, start, end, ids)
            ref = target[start:end, cell]
            strength = weights[start:end, cell].mean((1, 2))-1
            # For each half, prefer a pose where the silhouette meets a neighbour.
            poses = []
            if end-start <= HORIZON:
                contrast = ref.std((1, 2))/128
                for group in np.array_split(np.arange(len(ref)), 2):
                    if contrast[group].max() > .25:
                        j = group[(contrast[group] + .2*strength[group]).argmax()]
                        poses.append((cell, start+int(j)))
            yield cell, start, end, shot, poses


def candidates(rows, target, weights, data, records):
    """Retrieve cool alternatives, then score source by source to limit peak RAM."""
    shots = list(windows(rows, target, weights, records))
    priority = seam_weights(target, weights)
    keys = [key for *_, poses in shots for key in poses]
    with np.load(data/"library_v2.npz") as index:
        if index["source_ids"].tolist() != [r["id"] for r in records]:
            raise ValueError("Regenerate the V2 library for this source list")
        red, green, blue = index["centre_rgb"].astype(np.int16).T
        cool = (blue >= red+6) & (green <= blue+5)
        library = {k: index[k][cool] for k in ("gray", "anchor")}
    hits = candidate_shots(library, target, keys) if keys else {}
    del library
    work = defaultdict(list)
    # Long, stable V6 shots form a small pool of real interiors. Vary the
    # start time, rather than repeating an identical space-time rectangle.
    solids = [[], []]
    for cell, start, end, shot, poses in shots:
        if end-start >= 30 and len(set(shot.positions)) == 1:
            fill = target[start:end, cell].mean()/255
            if fill < .025 or fill > .975:
                solids[int(fill > .5)].append((shot, end-start))
    for cell, start, end, base, poses in shots:
        key = cell, start, end
        work[base.source].append((key, base, "baseline", None))
        for pose in poses:
            pivot = pose[1]-start
            for seed in hits[pose][:12]:
                shot = replace(seed, first=seed.first-int(TICK[pivot]))
                work[shot.source].append((key, shot, "cool", pivot))
        if not poses:
            fill = target[start:end, cell].mean()/255
            for shot, length in solids[int(fill > .5)]:
                if length >= end-start:
                    shift = (cell*11+start) % (length-(end-start)+1)
                    alt = replace(shot, first=shot.first+int(TICK[shift]), positions=())
                    work[shot.source].append((key, alt, "interior", None))

    options = defaultdict(list)
    for s, jobs in sorted(work.items()):
        streams, colours = proxies(data, [records[s]])
        gray, rgb = streams[0], colours[0]
        for key, shot, kind, pivot in jobs:
            cell, start, end = key
            ref = target[start:end, cell]
            detail = weights[start:end, cell]
            edge_weight = priority[start:end, cell]
            if shot.first < 0 or shot.first + TICK[len(ref)-1] >= len(gray):
                continue
            if pivot is not None:
                shot = follow(shot, gray, records[s]["top"], ref, edge_weight, True, pivot=pivot)
                if shot is None:
                    continue
            options[key].append(measure(shot, kind, gray, rgb, ref, detail))
            if kind != "baseline" or not np.any(ref.std((1, 2)) > 20):
                continue
            if len(ref) <= HORIZON:
                # Re-track the actual V6 wave at the same time and scale.
                # Preserve the original speed/acceleration limits.
                pan = refine_pan(shot, gray, records[s]["top"], ref, edge_weight, trajectory(ref, 128), 3)
                if pan is not None:
                    options[key].append(measure(pan, "retrack", gray, rgb, ref, detail))
                for age in (len(ref)//3, 2*len(ref)//3):
                    x, y = shot.positions[age]
                    alt = follow(replace(shot, x=x, y=y), gray, records[s]["top"], ref, edge_weight, True)
                    if alt is not None:
                        options[key].append(measure(alt, "pan", gray, rgb, ref, detail))
            # A constant offset preserves all native timestamps, velocities,
            # accelerations and orientations of the previous track.
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                step = max(4, round(max(shot.width, shot.height)/48))
                points = tuple((x+dx*step, y+dy*step) for x, y in shot.positions)
                if all(0 <= x <= records[s]["width"]-shot.width and
                       records[s]["top"] <= y <= records[s]["height"]-shot.height for x, y in points):
                    alt = replace(shot, x=points[0][0], y=points[0][1], positions=points)
                    options[key].append(measure(alt, "offset", gray, rgb, ref, detail))
        del streams, colours, gray, rgb
        print(f"Evaluated {len(jobs)} tracks from {records[s]['id']}", flush=True)
    return options


def acceptable(option, base):
    """Bound losses on the entire shot, including thin, sparse foreground."""
    return (option.error <= base.error+.055 and option.mismatch <= base.mismatch+.009
            and option.overlap >= base.overlap-.025 and option.warmth <= base.warmth+.005)


def optimize(options, target):
    """Alternate checkerboard colours; each move respects every adjacent shot."""
    selected = {key: next(o for o in choices if o.kind == "baseline") for key, choices in options.items()}
    original_options = selected.copy()
    count = len(target)
    occupied = [set() for _ in range(count)]
    plan = [[None]*64 for _ in range(count)]
    edges = [np.empty((count, 64, length, 3), np.float32) for length in (32, 24, 32, 24)]
    wanted = tuple(borders((target >= 128).reshape(-1, 24, 32)))
    wanted = [side.reshape(count, 64, -1) for side in wanted]

    def place(key, choice):
        cell, start, end = key
        selected[key] = choice
        for t in range(start, end):
            age = choice.age+t-start
            occupied[t].add(footprint(choice.shot, age))
            plan[t][cell] = choice.shot, age
        for side in range(4):
            edges[side][start:end, cell] = choice.edges[side]

    for key, base in selected.items():
        place(key, base)
        cell, start, end = key
        ref = target[start:end, cell]
        rapid = len(ref) > 1 and ref.mean() < 90 and np.abs(np.diff(ref.astype(np.float32), axis=0)).mean((1, 2)).max() > 65
        options[key] = [o for o in options[key] if acceptable(o, base)
                        and (not rapid or o.movement <= base.movement)]
    for _ in range(4):
        changed = 0
        for key in sorted(options, key=lambda k: (sum(divmod(k[0], 8)) % 2, k)):
            if len(options[key]) == 1:
                continue
            cell, start, end = key
            current = selected[key]
            for t in range(start, end):
                occupied[t].remove(footprint(current.shot, current.age+t-start))
            blocked = {plan[t][cell][0].source for t in (start-1, end) if 0 <= t < count}

            def cost(o):
                if o.shot.source in blocked or any(footprint(o.shot, o.age+t-start) in occupied[t] for t in range(start, end)):
                    return np.inf
                price = o.error + o.colour
                for other, side in neighbours(cell):
                    opposite = (side+2) % 4
                    price += join_cost(o.edges[side], edges[opposite][start:end, other],
                                       wanted[side][start:end, cell], wanted[opposite][start:end, other])
                return price

            choice = min([current, *options[key]], key=cost)
            place(key, choice)
            changed += choice is not current
        if not changed:
            break
    edits = [dict(cell=cell, start=START+a, stop=START+b, kind=o.kind,
                  before_warm=original_options[cell, a, b].warmth, after_warm=o.warmth)
             for (cell, a, b), o in selected.items() if o.kind != "baseline"]
    return plan, edits


def paired_edges(image):
    """All 112 internal boundaries; compare three visible pixels on either side.

    The outermost pixel on each adjoining side belongs to the black gutter.
    Skip the two corners to exclude crossing gutters.
    """
    grid = image.reshape(8, 120, 8, 160, -1).transpose(0, 2, 1, 3, 4)
    vertical = (grid[:, :-1, 1:-1, -4:-1], grid[:, 1:, 1:-1, 1:4])
    horizontal = (grid[:-1, :, -4:-1, 1:-1], grid[1:, :, 1:4, 1:-1])
    for axis, (a, b) in ((3, vertical), (2, horizontal)):
        yield a.mean(axis, dtype=np.float32), b.mean(axis, dtype=np.float32)


def crossings(truth_a, truth_b, a, b):
    """Count support on both sides, false positives, and same-tone colour differences."""
    luma = np.float32([.299, .587, .114])
    foam_a = (a @ luma).ravel() >= THRESHOLD
    foam_b = (b @ luma).ravel() >= THRESHOLD
    bright_a, bright_b = truth_a.ravel() >= 128, truth_b.ravel() >= 128
    expected, found = bright_a & bright_b, foam_a & foam_b
    same = bright_a == bright_b
    jump = np.abs(chroma(a)-chroma(b)).reshape(-1, 2).mean(1)
    return np.array([(expected & found).sum(), expected.sum(), found.sum(), jump[same].sum(), same.sum()])


def review(path, frames):
    """Independent metrics from decoded RGB, not the quarter-size search proxies."""
    totals = defaultdict(lambda: np.zeros(5))
    warm_pixels = samples = 0
    for t, (frame, bgr) in enumerate(zip(frames, read_video(path), strict=True)):
        truth = 255-cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (1280, 960))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        sample = rgb[2::5, 2::5]
        warm_pixels += int(warm(sample).sum())
        samples += sample.shape[0]*sample.shape[1]
        for axis, ((ta, tb), (a, b)) in enumerate(zip(paired_edges(truth), paired_edges(rgb))):
            totals["all"] += crossings(ta, tb, a, b)
            # Only for review: upper head, and the hand joint across the
            # horizontal seam between zero-based cells 26/27 and 34/35.
            if axis == 1 and START+t >= 1026:
                totals["hand"] += crossings(*(x[3, 2:4] for x in (ta, tb, a, b)))
            if t < 90:
                totals["upper"] += crossings(*(x[:2] for x in (ta, tb, a, b)))
    result = dict(warm_fraction=warm_pixels/samples)
    for region, (hit, expected, found, jump, same) in totals.items():
        result[region] = dict(crossing_recall=hit/max(1, expected), crossing_precision=hit/max(1, found),
                              crossing_iou=hit/max(1, expected+found-hit), chroma_mae=jump/max(1, same),
                              expected=int(expected), found=int(found), hit=int(hit))
    return result


def compare_seams(output, baseline, frames):
    results = {version: review(folder/"b1_main.mp4", frames)
               for version, folder in (("v6", baseline), ("v7", output))}
    (output/"seams.json").write_text(json.dumps(results, indent=2))


def render_continuity(data, output, source, baseline):
    if output.resolve() == baseline.resolve():
        raise ValueError("Keep V7 separate from its V6 input")
    if not all(p.is_file() for p in (data/"library_v2.npz", baseline/"b1_tracks.json", baseline/"b1_main.mp4")):
        raise FileNotFoundError("Generate the V2 catalogue and V6 --adaptive-time preview first")
    rows = json.loads((baseline/"b1_tracks.json").read_text())
    frames, cells, pts = original(source)
    if [row["pts"] for row in rows] != pts:
        raise ValueError("V6 and the original must cover the same frames")
    cv2.setNumThreads(1)
    faiss.omp_set_num_threads(4)
    records = audit(data, output)
    target = 255-cells
    options = candidates(rows, target, detail_weights(frames), data, records)
    plan, edits = optimize(options, target)
    del options
    (output/"continuity_edits.json").write_text(json.dumps(edits, indent=2))
    print(f"Selected {len(edits)} alternatives at unchanged cut times", flush=True)
    export_detail(data, output, source, baseline, records, frames, cells, pts, plan, ("v6", "v7"))
    compare_seams(output, baseline, frames)
