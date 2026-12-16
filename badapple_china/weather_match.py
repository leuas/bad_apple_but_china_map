"""Segment-level search for single, rigid 4:3 views of consecutive ABI scans."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import faiss
import numpy as np

W, H = 160, 120
GRID = 8
MIN_HOLD = 8
LEVELS = (22, 228)
THRESHOLD = 128


def blocks(originals):
    small = np.stack([cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (128, 96),
                                 interpolation=cv2.INTER_AREA) for frame in originals])
    return small.reshape(-1, GRID, 12, GRID, 16).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 12, 16)


def cuts(target, traffic, *, adaptive=False, max_hold=None):
    """DP: distortion of representing a shot by its mean shape + a cost per cut."""
    n = len(target)
    flat = target.reshape(n, -1).astype(np.float64) / 255
    sums = np.pad(flat.cumsum(0), ((1, 0), (0, 0)))
    norm = np.r_[0, (flat**2).sum(1).cumsum()]
    best = np.full(n + 1, np.inf)
    best[0] = 0
    prev = np.zeros(n + 1, int)
    penalty = .16 + .055 * traffic
    if adaptive:
        # A local jump is a better cut location than a nearly static neighbour.
        # Keep a nonzero congestion cost even during fast ordinary motion.
        change = np.abs(np.diff(flat, axis=0)).mean(1)
        speed = np.clip(change / .12, 0, 1)
        penalty[1:] = (.21 - .15*speed) + (.055 - .037*speed)*traffic[1:]
    penalty[0] = 0
    for end in range(MIN_HOLD, n + 1):
        first = 0 if max_hold is None else max(0, end-max_hold)
        starts = np.arange(first, end - MIN_HOLD + 1)
        diff = sums[end] - sums[starts]
        variance = norm[end] - norm[starts] - np.einsum("ij,ij->i", diff, diff) / (end - starts)
        cost = best[starts] + penalty[starts] + variance / flat.shape[1]
        winner = cost.argmin()
        prev[end] = starts[winner]
        best[end] = cost[winner]
    boundaries = [n]
    while boundaries[-1]:
        boundaries.append(int(prev[boundaries[-1]]))
    return boundaries[::-1]


@dataclass
class Shot:
    cell: int
    start: int
    stop: int
    offset: int
    goal: np.ndarray

    @property
    def middle(self):
        return (self.start + self.stop - 1) // 2


def reversals(target):
    """Global opposite-polarity transitions with enough real frames on both sides."""
    lit = target >= THRESHOLD
    flipped = (lit[1:] != lit[:-1]).mean(axis=(2, 3))
    global_flip = (flipped.mean(1) >= .80) & ((flipped >= .6).mean(1) >= .85)
    boundaries = []
    for frame in np.flatnonzero(global_flip) + 1:
        last = boundaries[-1] if boundaries else 0
        if frame-last >= MIN_HOLD and len(target)-frame >= MIN_HOLD:
            boundaries.append(int(frame))
    return boundaries


def schedule(target, scans, *, adaptive=False, bounded=False):
    traffic = np.zeros(len(target))
    sections = [0, *(reversals(target) if adaptive else []), len(target)]
    for cell in range(64):
        boundaries = [0]
        for a, b in zip(sections, sections[1:]):
            # A feature-length timeline cannot afford quadratic DP or shots
            # beyond the daylight archive. Avoid one expiry time for all cells.
            limit = 100 + (cell*17 + a*7) % 35 if bounded else None
            local = cuts(target[a:b, cell], traffic[a:b], adaptive=adaptive, max_hold=limit)
            boundaries.extend(a+i for i in local[1:])
            traffic[[a+i for i in local[1:-1]]] += 1
        # A phase per cell, monotonically advancing even across hard cuts.
        phase = cell * 17 % (scans - len(target) + 1)
        for start, stop in zip(boundaries, boundaries[1:]):
            yield Shot(cell, start, stop, phase, target[start:stop, cell])


def _windows(image, portrait, steps=(8, 12, 20, 32)):
    """Index 8x6 averages of native 64…256 px windows; no assembled tiles."""
    w, h = (6, 8) if portrait else (8, 6)
    patches, poses = [], []
    for step in steps:
        side = image.shape[0] // step
        reduced = cv2.resize(image[:side*step, :side*step], (side, side), interpolation=cv2.INTER_AREA)
        views = np.lib.stride_tricks.sliding_window_view(reduced, (h, w))
        y, x = np.indices(views.shape[:2]).reshape(2, -1)
        patches.append(views.reshape(-1, 48))
        poses.append(np.column_stack(((x+w/2)*step-.5, (y+h/2)*step-.5, np.full(len(x), 8*step/W))))
    return np.concatenate(patches), np.concatenate(poses)


def recall(image, goals, *, descriptor=None, steps=(8, 12, 20, 32)):
    """Inverse-transform the queries, not the source atlas. Return centre, scale, angle, sign."""
    found = []
    for portrait in (False, True):
        patches, poses = _windows(image, portrait, steps)
        if descriptor is None:
            vectors = patches.astype(np.float32)
        else:
            vectors = descriptor(patches.reshape(-1, 8, 6) if portrait else patches.reshape(-1, 6, 8))
        index = faiss.IndexFlatL2(vectors.shape[1])
        index.add(vectors)
        for turns in (int(portrait), 2 + int(portrait)):
            for sign in (1, -1):
                query = np.rot90(goals[:, :, ::sign], -turns, axes=(-2, -1))
                features = descriptor(query) if descriptor else query.reshape(-1, 48)
                _, ids = index.search(np.ascontiguousarray(features, np.float32), 12)
                angle = np.full(ids.shape, 90 * turns)
                found.append(np.concatenate([poses[ids], angle[..., None],
                                             np.full_like(angle[..., None], sign)], axis=-1))
    return np.concatenate(found, axis=1)


def matrix(pose, size=(W, H)):
    """Output pixel centres → ABI indices; the same sampling rule for scoring and display."""
    x, y, scale, degrees, sign = np.asarray(pose).T
    angle = np.radians(degrees)
    c, s = scale * np.cos(angle), scale * np.sin(angle)
    w, h = size
    a, b, d, e = c*sign*W/w, -s*H/h, s*sign*W/w, c*H/h
    return np.stack([a, b, x-a*(w-1)/2-b*(h-1)/2,
                     d, e, y-d*(w-1)/2-e*(h-1)/2], axis=-1).reshape((*np.shape(x), 2, 3))


def crop(image, pose):
    return cv2.warpAffine(image, matrix(pose), (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def inside(poses, side):
    # A circumscribed circle bounds the entire motion, including intermediate angles.
    radius = np.hypot(W, H) / 2 * poses[..., 2]
    centers = poses[..., :2]
    return ((centers >= radius[..., None]) & (centers <= side-1-radius[..., None])).all(-1)


_Y, _X = np.indices((12, 16))
_POINTS = np.stack([_X.ravel(), _Y.ravel(), np.ones(_X.size)])


def previews(image, poses):
    coords = matrix(poses, (16, 12)) @ _POINTS
    return cv2.remap(image, coords[:, 0].astype(np.float32), coords[:, 1].astype(np.float32),
                     cv2.INTER_LINEAR).reshape(-1, 12, 16)


def loss(values, goal):
    """Tone and silhouette, plus temporal change and signed contour direction."""
    p = values.astype(np.float32) / 255
    q = goal[:, None].astype(np.float32) / 255
    mismatch = ((values >= THRESHOLD) != (goal[:, None] >= THRESHOLD))
    residual = p - (LEVELS[0] + (LEVELS[1] - LEVELS[0]) * q) / 255
    axes = (0, 2, 3)
    cost = (residual**2 + .25 * mismatch).mean(axes)
    for axis, weight in ((0, .12), (2, .04), (3, .04)):
        cost += weight * (np.diff(residual, axis=axis)**2).mean(axes)
    return cost


def rank(images, shot, poses, velocities, samples):
    times = np.linspace(0, len(shot.goal)-1, min(len(shot.goal), samples)).round().astype(int)
    values = []
    valid = np.ones(len(poses), bool)
    for i in times:
        t = shot.start + i
        views = poses + velocities * (t-shot.middle)
        valid &= inside(views, images[0].shape[0])
        values.append(previews(images[t+shot.offset], views))
    cost = loss(np.stack(values), shot.goal[times])
    cost[~valid] = np.inf
    return cost


def refine(images, shot, initial, taken=(), *, beam=16):
    """Coarse to fine beam of whole-shot paths. Zero velocity is always available."""
    scores = rank(images, shot, initial, 0, 5)
    seeds = initial[scores.argsort()[:16]]
    for step in (16, 6):
        # Local rotation, framing, and scale around the best mid-shot poses.
        options = np.array([[dx, dy, 0, angle, 0] for dx, dy in
                            [(0, 0), (-step, 0), (step, 0), (0, -step), (0, step)]
                            for angle in (-step, 0, step)] + [[0, 0, zoom, 0, 0] for zoom in (-.08, .08)])
        variants = np.broadcast_to(options, (len(seeds), *options.shape)).copy()
        variants[:, :, :3] *= seeds[:, None, 2:3]
        poses = (seeds[:, None] + variants).reshape(-1, 5)
        scores = rank(images, shot, poses, 0, 7)
        # Don't park two simultaneous shots on the same centre, even at different UTCs.
        if taken:
            duplicate = [tuple(xy) in taken for xy in poses[:, :2]]
            scores[duplicate] = np.inf
        seeds = poses[scores.argsort()[:beam]]
    # Linear drift in input space: constant velocity, no inter-frame acceleration.
    # Cap both per-frame speed and total excursion for long shots.
    angles = np.arange(8) * np.pi / 4
    motion = [(0, 0)] + [(r*np.cos(a), r*np.sin(a)) for a in angles for r in (.75, 1.5)]
    rates = np.array([[x, y, z, a, 0] for x, y in motion
                      for z, a in [(0, 0), (.002, 0), (-.002, 0), (0, .28), (0, -.28)]])
    rates *= min(1, 36 / len(shot.goal))
    paths = np.repeat(seeds, len(rates), axis=0)
    velocity = np.tile(rates, (len(seeds), 1))
    velocity[:, :3] *= paths[:, 2:3]
    scores = rank(images, shot, paths, velocity, 9)
    if taken:
        scores[np.repeat([tuple(xy) in taken for xy in seeds[:, :2]], len(rates))] = np.inf
    fixed = scores[::len(rates)].argmin() * len(rates)
    scores += .001 * (np.arange(len(paths)) % len(rates) != 0)
    moving = scores.argmin()
    if not np.isfinite(scores[fixed]):
        raise ValueError("No in-bounds path")
    return [(paths[k], velocity[k]) for k in (fixed, moving)]


def solid(images, shot, occupied):
    # Keep uniform fields on the same textured cloud or ocean for the entire shot.
    limit = images.shape[1] - 90
    y, x = np.mgrid[96:limit:64, 96:limit:64].reshape(2, -1)
    poses = np.column_stack((x, y, np.full(len(x), .8), np.zeros(len(x)), np.ones(len(x))))
    scores = rank(images, shot, poses, 0, 15)
    for i in scores.argsort():
        if occupied[i] <= shot.start:
            occupied[i] = shot.stop
            return poses[i], np.zeros(5)
    raise ValueError("No free solid windows")


def match(originals, images):
    target = blocks(originals)
    shots = sorted(schedule(target, len(images)), key=lambda s: s.start)
    # Pose fields: ABI centre x/y, input px per output px, degrees, horizontal sign.
    plans = np.empty((2, len(target), 64, 5))
    scan = np.empty((len(target), 64), int)
    starts = np.zeros_like(scan, bool)
    groups = defaultdict(list)
    occupied = defaultdict(int)
    centers = [set() for _ in target]
    for shot in shots:
        sl = slice(shot.start, shot.stop)
        starts[shot.start, shot.cell] = True
        scan[sl, shot.cell] = np.arange(shot.start, shot.stop) + shot.offset
        white = (shot.goal >= THRESHOLD).mean()
        if .012 < white < .988:
            groups[(shot.middle + shot.offset) // 8].append(shot)
        else:
            pose, _ = solid(images, shot, occupied)
            plans[:, sl, shot.cell] = pose
            for used in centers[sl]:
                used.add(tuple(pose[:2]))
    for bucket, batch in sorted(groups.items()):
        goals = np.stack([s.goal.mean(0) for s in batch]).reshape(-1, 6, 2, 8, 2).mean((2, 4))
        queries = LEVELS[0] + goals * ((LEVELS[1] - LEVELS[0]) / 255)
        initial = recall(images[min(bucket*8+4, len(images)-1)], queries)
        for shot, seeds in zip(batch, initial):
            times = np.arange(shot.start, shot.stop) - shot.middle
            active = centers[shot.start:shot.stop]
            paths = refine(images, shot, seeds, set.union(*active))
            for mode, (pose, velocity) in enumerate(paths):
                plans[mode, shot.start:shot.stop, shot.cell] = pose + times[:, None] * velocity
                for used in active:
                    used.add(tuple(pose[:2]))
    if not inside(plans, images.shape[1]).all():
        raise ValueError("Out-of-bounds weather crop")
    return plans, scan, starts
