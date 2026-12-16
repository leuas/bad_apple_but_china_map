"""V3: match intact, consecutive AHI views, with a local weather-motion budget."""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

from .weather_ahi import FLOW_EVENTS, SIDE, offsets
from .weather_match import (
    LEVELS, THRESHOLD, Shot, blocks, crop, inside, loss, previews, recall, refine, reversals, schedule,
)
from .weather_pacific import LIMITS, camera_limits, smooth_path


def wall_frame(obs, i, count):
    """Nine different full fields; crop a single native 16:9 rectangle in each."""
    tiles, indices = [], []
    for event, start in zip(obs.events, offsets(obs.events)):
        idx = start + i*event.count//count
        indices.append(idx)
        y = (SIDE-504)//2
        tile = cv2.resize(obs.images[idx, y:y+504], (640, 360), interpolation=cv2.INTER_AREA)
        tile[[0, -1]] = tile[:, [0, -1]] = 0
        tiles.append(tile)
    return np.stack(tiles).reshape(3, 3, 360, 640, 3).swapaxes(1, 2).reshape(1080, 1920, 3), indices


def contours(windows):
    """Signed edges distinguish protrusions from gaps; curvature emphasizes tips and forks."""
    luma = np.ascontiguousarray(windows, np.float32) / 255
    mask = np.clip((luma-.5)*4+.5, 0, 1)
    dx = np.diff(mask, axis=2)
    dy = np.diff(mask, axis=1)
    curvature = np.diff(dx, axis=2)[:, 1:-1] + np.diff(dy, axis=1)[:, :, 1:-1]
    return np.concatenate([a.reshape(len(windows), -1) for a in
                           (luma, .85*mask, .7*dx, .7*dy, .28*curvature)], axis=1)


def shot_clock(shot, event, start, duration, reservations=(), *, max_hold=2):
    """Use the fastest continuous local clock that can cover a whole shot."""
    n = shot.stop - shot.start
    low, high = start, start + event.count
    for time, first, last in reservations:
        if time < shot.start:
            low = max(low, last+1)
        else:
            high = min(high, first)
    if n > max_hold*(high-low):
        return None
    hold = (n + high-low-1)//(high-low)
    # Offset the update phase as well as the first scan for long white fields.
    skip = shot.cell % hold if max_hold == 3 and hold == 3 else 0
    skip = min(skip, hold*(high-low)-n)
    needed = (n + skip + hold-1)//hold
    # Centre the clip near its place on the time line. No wrapping at archive boundaries.
    slack = event.count - needed
    offset = round(slack * shot.start / max(1, duration-n))
    phase = (shot.cell*7 + start) % 5 - 2
    first = int(np.clip(start + offset + phase, low, high-needed))
    return first + (np.arange(n)+skip)//hold, hold


def local_flow(frames, ids, pose):
    """Mean fixed-camera Farnebäck displacement per output frame, including held scans."""
    before = crop(frames[0], pose)
    total = 0.
    for i in np.flatnonzero(np.diff(ids)) + 1:
        after = crop(frames[i], pose)
        flow = cv2.calcOpticalFlowFarneback(before, after, None, .5, 3, 17, 3, 5, 1.2, 0)
        total += float(cv2.magnitude(flow[..., 0], flow[..., 1]).mean())
        before = after
    return total / (len(frames)-1)


def _candidates(shots, luma, duration, *, joint=False, clock_fn=shot_clock):
    """Group neighbouring shot midpoints to share a transient index, never to render."""
    y, x = np.mgrid[72:SIDE-72:24, 72:SIDE-72:24].reshape(2, -1)
    fields = np.column_stack([x, y, np.full(len(x), .64), np.zeros(len(x)), np.ones(len(x))])
    choices = defaultdict(list)
    batches = defaultdict(list)
    regions = list(zip(FLOW_EVENTS, offsets(FLOW_EVENTS)))
    for j, shot in enumerate(shots):
        white = (shot.goal >= THRESHOLD).mean()
        for region, (event, start) in enumerate(regions):
            clock = clock_fn(shot, event, start, duration, max_hold=3 if joint and white >= .992 else 2)
            if clock is None:
                continue
            ids, _ = clock
            if .008 < white < .992:
                mid = ids[len(ids)//2] - start
                key = start + min(mid//4*4 + 2, event.count-1)
                batches[key].append((j, region))
            else:
                choices[j].append((region, fields, True))
    for key, batch in batches.items():
        goals = np.stack([shots[j].goal.mean(0) for j, *_ in batch]).reshape(-1, 6, 2, 8, 2).mean((2, 4))
        queries = LEVELS[0] + goals * ((LEVELS[1]-LEVELS[0])/255)
        # Keep the photometric neighbours as well as the contour-specific neighbourhood.
        shapes = recall(luma[key], queries, descriptor=contours, steps=(6, 9, 14, 22, 34))
        tones = recall(luma[key], queries)
        for (j, region), poses in zip(batch, np.concatenate([tones, shapes], axis=1)):
            choices[j].append((region, poses, False))
    return choices


def _score(luma, ids, poses, shot, uniform, importance=None):
    samples = min(len(ids), 17 if uniform else 9)
    times = np.linspace(0, len(ids)-1, samples).round().astype(int)
    values = np.stack([previews(luma[ids[t]], poses) for t in times])
    goal = shot.goal[times]
    costs = loss(values, goal)
    if not uniform:
        # Weight incorrect pixels in the original boundary band, not just global tone.
        edges = np.stack([cv2.morphologyEx((g >= 128).astype(np.uint8), cv2.MORPH_GRADIENT,
                                            np.ones((3, 3), np.uint8)) for g in goal])
        mismatch = (values >= THRESHOLD) != (goal[:, None] >= 128)
        costs += .16 * (edges[:, None]*mismatch).mean((0, 2, 3))
        if importance is not None:
            from .weather_joint import motion_error

            weight = importance[times, None]
            costs += .38 * (weight*mismatch).mean((0, 2, 3)) / weight.mean()
            costs += motion_error(values.swapaxes(0, 1), goal)
    costs[~inside(poses, SIDE)] = np.inf
    return costs


def moving_camera(luma, ids, shot, seeds, taken, *, beam=16):
    """Refine a whole shot; bound the moving camera by fixed-camera weather flow."""
    frames = [luma[j] for j in ids]
    relative = Shot(shot.cell, 0, len(ids), 0, shot.goal)
    t = (np.arange(len(ids)) - relative.middle)[:, None]
    fixed, linear = [p + t*v for p, v in refine(frames, relative, seeds, taken, beam=beam)]
    budget = min(1.35, .75 * local_flow(frames, ids, linear[relative.middle]))
    smooth = smooth_path(frames, shot.goal, linear, motion_limit=budget)
    if np.any(camera_limits(smooth) > LIMITS+1e-8):
        raise ValueError("Flow camera exceeded the acceleration or speed limit")
    return fixed, smooth, budget


def match_flow(source, images, *, joint=False, adaptive=False):
    joint = joint or adaptive
    luma = np.stack([cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images])
    # Reserve the longest shots first: they have the fewest continuous sources.
    target = blocks(source)
    shots = sorted(schedule(target, len(source), adaptive=adaptive), key=lambda s: (-len(s.goal), s.start))
    choices = _candidates(shots, luma, len(source), joint=joint)
    if joint:
        from .weather_joint import exposure_cost, joint_targets, optimize_grid

        targets = joint_targets(source, adaptive=adaptive, flips=reversals(target) if adaptive else ())
    if adaptive:
        # Reduce the whole-frame salience map to the same grid as the shortlist.
        importance = np.stack([cv2.resize(w, (16, 12), interpolation=cv2.INTER_AREA)
                               for w in targets[:, :, 1].reshape(-1, 30, 40)]).reshape(target.shape)
    plans = np.empty((2, len(source), 64, 5))
    scans = np.empty((len(source), 64), int)
    holds = np.empty_like(scans)
    budgets = np.zeros_like(scans, dtype=float)
    starts = np.zeros_like(scans, bool)
    # A source area has its own forward-only clock per cell. Never return to
    # a previously played observation, including after a cut to another event.
    reservations = defaultdict(list)
    occupied = defaultdict(set)
    usage = np.zeros(len(FLOW_EVENTS))
    density = np.zeros((len(FLOW_EVENTS), SIDE//64+1, SIDE//64+1))
    bases = offsets(FLOW_EVENTS)
    for j, shot in enumerate(shots):
        sl, cell = slice(shot.start, shot.stop), shot.cell
        starts[shot.start, cell] = True
        best = np.inf
        for region, poses, uniform in choices[j]:
            white = joint and uniform and shot.goal.mean() > THRESHOLD
            clock = shot_clock(shot, FLOW_EVENTS[region], bases[region], len(source), reservations[cell, region],
                               max_hold=3 if white else 2)
            if clock is None:
                continue
            ids, hold = clock
            costs = _score(luma, ids, poses, shot, uniform, importance[sl, cell] if adaptive else None)
            if white:
                costs += exposure_cost(luma, ids, poses)
            taken = set().union(*(occupied[region, i] for i in range(shot.start, shot.stop)))
            costs[[tuple(p[:2]) in taken for p in poses]] = np.inf
            x, y = (poses[:, :2]//64).astype(int).T
            # Apply pressure to repeatedly used footprints, especially in the
            # interchangeable solid fields. Never force a poor edge for a quota.
            costs += (.003 if uniform else .0007)*np.log1p(density[region, y, x])
            costs += .012 * usage[region] / (usage.sum()+1)
            costs += .006 * (hold-1)
            if costs.min() < best:
                best = costs.min()
                pick = region, ids, hold, poses[costs.argsort()[:32]], taken, uniform
        if not np.isfinite(best):
            raise ValueError(f"No unplayed sequence for cell {cell} at {shot.start}")
        region, ids, hold, seeds, taken, uniform = pick
        scans[sl, cell], holds[sl, cell] = ids, hold
        reservations[cell, region].append((shot.start, ids[0], ids[-1]))
        n = len(ids)
        if uniform:
            plans[:, sl, cell] = seeds[0]
        else:
            fixed, smooth, budget = moving_camera(luma, ids, shot, seeds, taken)
            budgets[sl, cell] = budget
            plans[:, sl, cell] = np.stack([fixed, smooth])
        usage[region] += n
        x, y = (plans[1, shot.middle, cell, :2]//64).astype(int)
        density[region, y, x] += n
        for i in range(shot.start, shot.stop):
            occupied[region, i].update(tuple(p[:2]) for p in plans[:, i, cell])
    if joint:
        optimize_grid(targets, shots, luma, scans, plans, budgets, adaptive=adaptive)
    if not inside(plans, SIDE).all():
        raise ValueError("Out-of-bounds flow camera")
    return plans, scans, starts, holds, budgets
