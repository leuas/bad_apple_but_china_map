"""Multi-event matching and bounded piecewise-quadratic cameras for the AHI experiment."""
from __future__ import annotations

import json
from collections import defaultdict

import cv2
import numpy as np

from .weather_ahi import EVENTS, SIDE, offsets
from .weather_match import GRID, H, LEVELS, THRESHOLD, W, Shot, blocks, inside, loss, previews, recall, refine, schedule

HOLD = 3
MODES = ("fixed", "linear", "smooth", "color")
WALL_CENTERS = (
    ((448, 448), (220, 205), (688, 252), (441, 712)),
    ((448, 448), (214, 289), (480, 158), (565, 688)),
    ((638, 340), (263, 396), (490, 603), (210, 639)),
    ((590, 192), (299, 338), (564, 506), (281, 621)),
)


def wall_frame(obs, i, count):
    rows, indices = [], []
    for event, start, centers in zip(EVENTS, offsets(), WALL_CENTERS):
        idx = start + i * event.count // count
        indices.append(idx)
        tiles = []
        for x, y in centers:
            view = obs.images[idx, y-117:y+117, x-208:x+208]
            tile = cv2.resize(view, (480, 270), interpolation=cv2.INTER_LINEAR)
            tile[[0, -1]] = tile[:, [0, -1]] = 0
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    return np.vstack(rows), indices


def camera_limits(path):
    """Maximum speed and acceleration in display px, relative scale and degrees per frame."""
    def peak(delta, scales):
        return np.array([np.max(np.linalg.norm(delta[:, :2], axis=1)/scales),
                         np.max(abs(delta[:, 2])/scales), np.max(abs(delta[:, 3]))])
    return np.stack([peak(np.diff(path, n=k, axis=0), path[:-k, 2]) for k in (1, 2)])


LIMITS = np.array([[1.55, .0021, .29], [.26, .0005, .06]])


def trajectory_stats(plan, starts):
    peaks = []
    for cell in range(64):
        cuts = np.r_[np.flatnonzero(starts[:, cell]), len(plan)]
        for a, b in zip(cuts, cuts[1:]):
            peaks.append(camera_limits(plan[a:b, cell]))
    speed, acceleration = np.max(peaks, axis=0)
    return dict(max_speed=speed.tolist(), max_acceleration=acceleration.tolist(),
                curved_shots=int((np.max(peaks, axis=2)[:, 1] > 1e-8).sum()))


def compare_encoded(out, source, modes=MODES):
    """Measure the delivered videos, not the common pre-encode luma used for search."""
    report = {}
    y, x = np.indices((GRID*H, GRID*W))
    interior = (x % W > 0) & (x % W < W-1) & (y % H > 0) & (y % H < H-1)
    for mode in modes:
        stream = cv2.VideoCapture(str(out / f"{mode}_clean.mp4"))
        rows = []
        try:
            for original in source:
                ok, bgr = stream.read()
                if not ok or bgr.shape != (*interior.shape, 3):
                    raise ValueError(f"Invalid encoded {mode} preview")
                target = cv2.resize(cv2.cvtColor(original, cv2.COLOR_RGB2GRAY), (GRID*W, GRID*H)) < 128
                luma = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                dark = luma < THRESHOLD
                union = np.count_nonzero((target | dark) & interior)
                intersection = np.count_nonzero(target & dark & interior)
                band = cv2.morphologyEx(target.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((13, 13), np.uint8))
                mismatch = dark != target
                edge = interior & (band > 0)
                sky = cv2.mean(bgr, mask=(interior & ~target).astype(np.uint8))[:3]
                figure = cv2.mean(bgr, mask=(interior & target).astype(np.uint8))[:3]
                rows.append([100*(1-mismatch[interior].mean()), 100*intersection/union if union else 100.,
                             100*mismatch[edge].mean() if edge.any() else None,
                             np.subtract(sky, figure) @ [.114, .587, .299] if edge.any() else None,
                             figure[0]-figure[2] if edge.any() else None])
            if stream.read()[0]:
                raise ValueError("Unexpected extra frames")
        finally:
            stream.release()
        keys = ("match_pct", "dark_iou_pct", "edge_error_pct", "luma_gap", "figure_blue_minus_red")
        report[mode] = {}
        for key, column in zip(keys, zip(*rows)):
            values = [v for v in column if v is not None]
            report[mode][key] = float(np.mean(values)) if values else None
    (out / "encoded.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def path_cost(images, goal, paths):
    valid = inside(paths, SIDE).all(axis=1)
    values = np.stack([previews(im, paths[:, i]) for i, im in enumerate(images)])
    scores = loss(values, goal)
    scores[~valid] = np.inf
    return scores


def smooth_path(images, goal, linear, *, motion_limit=None):
    """Beam over velocity knots. Integrating linear ramps gives C1 quadratic segments."""
    n = len(goal)
    knots = np.linspace(0, n-1, max(3, 1 + (n-1)//7)).round().astype(int)
    scale = linear[:, 2].min()
    angle = np.arange(8)*np.pi/4
    actions = [(0, 0, 0, 0, 0)]
    for radius in (.55, 1.2):
        actions.extend((radius*np.cos(a), radius*np.sin(a), 0, 0, 0) for a in angle)
    actions.extend([(0, 0, z, a, 0) for z, a in [(.0018, 0), (-.0018, 0), (0, .24), (0, -.24)]])
    actions = np.array(actions) * [scale, scale, scale, 1, 1]
    # A change to a knot affects the adjoining ramps; keep the shot midpoint anchored.
    beam = linear[None]
    for j in range(len(knots)):
        weights = np.interp(np.arange(n), knots, np.arange(len(knots)) == j)
        integral = np.r_[0, np.cumsum((weights[1:]+weights[:-1])*.5)]
        integral -= integral[(n-1)//2]
        paths = (beam[:, None] + actions[None, :, None] * integral[None, None, :, None]).reshape(-1, n, 5)
        # Clip velocity and acceleration by uniformly scaling the trajectory about
        # the midpoint, never by clamping individual frames or moving the mirror.
        mid = paths[:, [(n-1)//2]]
        excursions = paths - mid
        ratio = np.maximum(1., np.abs(excursions[:, :, 2]).max(1) / (.05*scale))
        for order, limits in enumerate(LIMITS, 1):
            delta = np.diff(paths, n=order, axis=1)
            ratio = np.maximum(ratio, np.linalg.norm(delta[:, :, :2], axis=2).max(1)/(.95*scale*limits[0]))
            ratio = np.maximum(ratio, abs(delta[:, :, 2]).max(1)/(.95*scale*limits[1]))
            ratio = np.maximum(ratio, abs(delta[:, :, 3]).max(1)/limits[2])
        paths = mid + excursions / ratio[:, None, None]
        if motion_limit is not None:
            paths = limit_camera(paths, motion_limit)
        scores = path_cost(images, goal, paths)
        beam = paths[scores.argsort()[:5]]
    # Compare to the exact linear baseline over every frame, including repeated scans.
    candidates = np.concatenate([linear[None], beam])
    if motion_limit is not None:
        candidates = limit_camera(candidates, motion_limit)
    scores = path_cost(images, goal, candidates)
    scores[1:] += .00003
    return candidates[scores.argmin()]


def limit_camera(paths, budget):
    """Constrain even the fastest corner, including rotation and zoom, by the local flow."""
    mid = paths[:, [(paths.shape[1]-1)//2]]
    if budget <= 0:
        return np.broadcast_to(mid, paths.shape).copy()
    scale = paths[:, :, 2].min(1)
    delta = np.diff(paths, axis=1)
    radius = np.hypot(W, H) / 2
    translation = np.linalg.norm(delta[:, :, :2], axis=2)
    zoom = radius * np.abs(delta[:, :, 2])
    rotation = radius * np.abs(np.radians(delta[:, :, 3]))
    speed = (translation + zoom) / scale[:, None] + rotation
    ratio = np.maximum(1., speed.max(1) / budget)
    return mid + (paths-mid) / ratio[:, None, None]


def clock(shot, event, start, duration=150):
    """Independent source phases, never loop a short archive to fill a long shot."""
    available = event.count * HOLD
    if available >= duration:
        phase = shot.cell * 5 % (available - duration + 1)
    else:
        # Stagger the shorter frontal sequence across the 5 s preview.
        phase = -(shot.cell * 37 % (duration-available+1))
    local = (np.arange(shot.start, shot.stop) + phase) // HOLD
    if local[0] < 0 or local[-1] >= event.count:
        return None
    return start + local


def match_pacific(source, images):
    """Select an event for a whole shot; use the same scans for all four controls."""
    luma = np.stack([cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images])
    shots = sorted(schedule(blocks(source), len(source)), key=lambda s: s.start)
    plans = np.empty((len(MODES), len(source), 64, 5))
    scans = np.empty((len(source), 64), int)
    starts = np.zeros_like(scans, bool)
    # Keep an array of frame references per candidate, not copies of full RGB scans.
    groups = defaultdict(list)
    choices = defaultdict(list)
    for j, shot in enumerate(shots):
        starts[shot.start, shot.cell] = True
        white = (shot.goal >= THRESHOLD).mean()
        for event, start in zip(EVENTS, offsets()):
            ids = clock(shot, event, start, len(source))
            if ids is None:
                continue
            if .012 < white < .988:
                groups[ids[len(ids)//2]].append((j, ids))
            else:
                # Densely sample ocean/cloud fields and rank full-shot stability.
                y, x = np.mgrid[84:SIDE-83:32, 84:SIDE-83:32].reshape(2, -1)
                poses = np.column_stack([x, y, np.full(len(x), .75), np.zeros(len(x)), np.ones(len(x))])
                choices[j].append((ids, poses, True))
    for key, batch in groups.items():
        goals = np.stack([shots[j].goal.mean(0) for j, _ in batch]).reshape(-1, 6, 2, 8, 2).mean((2, 4))
        queries = LEVELS[0] + goals * ((LEVELS[1]-LEVELS[0])/255)
        for (j, ids), poses in zip(batch, recall(luma[key], queries)):
            choices[j].append((ids, poses, False))
    occupied = defaultdict(set)
    for j, shot in enumerate(shots):
        n = len(shot.goal)
        relative = Shot(shot.cell, 0, n, 0, shot.goal)
        best = np.inf
        for ids, poses, uniform in choices[j]:
            # Obtain the coarse score without ever assembling adjacent regions.
            sample = np.linspace(0, n-1, min(n, 15 if uniform else 7)).round().astype(int)
            values = np.stack([previews(luma[ids[t]], poses) for t in sample])
            costs = loss(values, shot.goal[sample])
            region = int(np.searchsorted(offsets(), ids[0], side="right")-1)
            taken = set().union(*(occupied[region, t] for t in range(shot.start, shot.stop)))
            costs[~inside(poses, SIDE)] = np.inf
            costs[[tuple(p[:2]) in taken for p in poses]] = np.inf
            if costs.min() < best:
                best = costs.min()
                pick = ids, poses[costs.argsort()[:24]], region, taken, uniform
        if not np.isfinite(best):
            raise ValueError("No valid scene for shot")
        ids, seeds, region, taken, uniform = pick
        sl = slice(shot.start, shot.stop)
        scans[sl, shot.cell] = ids
        if uniform:
            plans[:, sl, shot.cell] = seeds[0]
        else:
            frames = luma[ids]
            times = (np.arange(n) - relative.middle)[:, None]
            fixed, linear = [pose + times * rate for pose, rate in refine(frames, relative, seeds, taken)]
            smooth = smooth_path(frames, shot.goal, linear)
            if np.any(camera_limits(smooth) > LIMITS+1e-8):
                raise ValueError("Camera speed or acceleration limit violated")
            plans[:, sl, shot.cell] = np.stack([fixed, linear, smooth, smooth])
        for t in range(shot.start, shot.stop):
            occupied[region, t].update(tuple(p[:2]) for p in plans[:, t, shot.cell])
    if not inside(plans, SIDE).all():
        raise ValueError("Out-of-bounds AHI camera")
    return plans, scans, starts
