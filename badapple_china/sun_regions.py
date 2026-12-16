"""Source-only selection for quiet fields, active interiors and limb contours."""

from dataclasses import dataclass

import faiss
import numpy as np
from PIL import Image

from .features import apply_d4
from .sun_matcher import THRESHOLD, TURNS
from .sun_motion import structure
from .sun_tracks import FRAMES

LOOK = np.array([0, 1, 3, 7, 12, 24])
SOLID_WIDTHS = {1: (20, 24, 28), 2: (28, 32, 40, 48), 4: (48, 56, 64, 80), 8: (64, 80, 96, 112)}


def largest_blob(mask):
    """Largest 4-connected opposite-tone component in each 8×6 descriptor."""
    flat = mask.reshape(-1, 6, 8)
    labels = np.where(flat, np.arange(1, 49, dtype=np.uint8).reshape(6, 8), 0)
    for _ in range(48):
        old = labels.copy()
        # All neighbours read the same generation. Overlapping writes of
        # pairwise maxima would undo propagation at forks in a component.
        np.maximum(labels[:, 1:], old[:, :-1], out=labels[:, 1:])
        np.maximum(labels[:, :-1], old[:, 1:], out=labels[:, :-1])
        np.maximum(labels[:, :, 1:], old[:, :, :-1], out=labels[:, :, 1:])
        np.maximum(labels[:, :, :-1], old[:, :, 1:], out=labels[:, :, :-1])
        labels[~flat] = 0
        if np.array_equal(labels, old):
            break
    groups = labels.reshape(-1, 48) + np.arange(len(flat))[:, None] * 49
    counts = np.bincount(groups.ravel(), minlength=49 * len(flat)).reshape(-1, 49)
    return counts[:, 1:].max(1).reshape(mask.shape[:-2]) / 48


def valid_sites(invalid, sites):
    """Reject borders and rectangles containing any persistently unlit pixel."""
    x, y, width = sites[:, :3].T
    r, b = x + width, y + width * 3 // 4
    inside = (x >= 12) & (y >= 12) & (r <= 1012) & (b <= 1012)
    x, y, r, b = (v[inside] for v in (x, y, r, b))
    inside[inside] = invalid[b, r] + invalid[y, x] == invalid[b, x] + invalid[y, r]
    return inside


def sample(gray, sites, times, resolution=1):
    """Read scoring samples from half-size luma; sites use full-size coordinates."""
    x, y, width, clock, turn = sites.T
    step = 32 * resolution
    u = x[:, None] // 2 + width[:, None] * np.arange(1, 16*resolution, 2) // step
    v = y[:, None] // 2 + width[:, None] * np.arange(1, 12*resolution, 2) // step
    indices = clock[:, None] + times
    views = gray[indices[:, :, None, None], v[:, None, :, None], u[:, None, None, :]]
    for t in TURNS[1:]:
        chosen = turn == t
        if chosen.any():
            views[chosen] = apply_d4(views[chosen], t)
    return views


def _statistics(views):
    p05, p10, p90, p95 = np.percentile(views, [5, 10, 90, 95], axis=(2, 3))
    mean = views.mean((2, 3))
    texture = views.std((2, 3)).mean(1)
    motion = np.median(structure(views[:, :-1], views[:, 1:]), axis=1)
    return mean, texture, motion, p05, p10, p90, p95


def field_scores(views, golden, outside):
    """Scores in luma units, preserving separate low/high-tail and stability terms."""
    mean, texture, motion, p05, p10, p90, p95 = _statistics(views)
    level = mean.mean(1)
    variation = mean.std(1)
    light = (views >= THRESHOLD).mean((2, 3))
    if golden:
        # Faint off-limb signal is useful even when nearly textureless.
        dark = abs(level-6) + .6*texture + variation + .4*p95.mean(1) + 35*(~outside)
        bright = (.35*abs(level-142) + .38*variation + .26*abs(texture-36)
                  + .22*np.maximum(0, p95-219).mean(1) - 1.7*np.minimum(19, motion))
    else:
        dark = .6*abs(level-22) + .55*variation + .45*abs(texture-8) + .35*motion
        bright = (.58*abs(level-108) + .72*variation + .65*abs(texture-17)
                  + .15*(p90-p10).mean(1) + .35*motion + .36*np.maximum(0, p95-158).mean(1))
    dark += 185*light.mean(1) + 45*light.max(1) + .7*np.maximum(0, p90-48).mean(1)
    bright += 240*(1-light.mean(1)) + 55*(1-light.min(1)) + .65*np.maximum(0, 69-p05).mean(1)
    return dark, bright


def _fields(gray, invalid, width, rng, golden, *, duration=FRAMES):
    # A space-filling lattice gives the rare quiet, bright sites a fair chance.
    step = max(5, width // 9)
    y, x = np.mgrid[12:1013-width*3//4:step, 12:1013-width:step].reshape(2, -1)
    sites = np.column_stack((x, y, np.full(len(x), width), rng.integers(0, len(gray)-duration+1, len(x)),
                             rng.choice(TURNS, len(x))))
    sites = sites[valid_sites(invalid, sites)]
    scores = []
    for group in np.array_split(sites, 10):
        x, y = group[:, :2].T
        distance = np.hypot(np.maximum(0, abs(x+width/2-512)-width/2),
                            np.maximum(0, abs(y+width*3/8-512)-width*3/8))
        views = sample(gray, group, np.arange(0, duration, 16))
        scores.append(field_scores(views, golden, distance > 400))
    pools = []
    for tone, cost in enumerate(np.concatenate(scores, axis=1)):
        ids = np.argsort(cost)[:640]
        selected = sites[ids]
        keys = np.arange(0, duration-1, 10)
        views = sample(gray, selected, keys)
        bad = (views >= THRESHOLD) != tone
        blobs = largest_blob(bad)
        cost = cost[ids] + 90*blobs.mean(1) + 18*blobs.max(1)
        if tone:
            # A static bright arc and evolving loops can have similar contrast.
            # Compare adjacent exposures, not just widely spaced reference keys.
            following = sample(gray, selected, keys+1)
            evolution = np.median(structure(views, following), axis=1)
            cost -= (7 if golden else 2)*np.minimum(evolution, 9)
        pools.append((selected, cost))
    return pools


def _limb(gray, invalid, rng, *, duration=FRAMES):
    count = 24000
    angles = rng.uniform(0, 2*np.pi, count)
    width = rng.choice([32, 40, 48, 64, 80, 96, 112], count)
    radius = 411 + rng.uniform(-.48, .48, count)*width
    radius[::3] = rng.uniform(75, 385, len(radius[::3]))
    x = (512 + radius*np.cos(angles) - width/2).astype(int)
    y = (512 + radius*np.sin(angles) - width*3/8).astype(int)
    sites = np.column_stack((x, y, width, rng.integers(0, len(gray)-duration+1, count), rng.choice(TURNS, count)))
    return sites[valid_sites(invalid, sites)]


@dataclass
class Options:
    sites: np.ndarray
    loss: np.ndarray
    mean: np.ndarray


def _shape_vector(views):
    # Clamp only the retrieval descriptor. The RGB source never enters this mapping.
    values = np.clip((views.astype(np.float32) - THRESHOLD) / 60 + .5, 0, 1)
    return values.reshape(len(values), -1)


def edge_loss(views, goal, golden):
    light = views >= THRESHOLD
    values = np.clip((views.astype(np.float32)-THRESHOLD) / 70 + .5, 0, 1)
    spatial = np.square(values - goal).mean((-2, -1))
    mismatch = (light != (goal >= .5)).mean((-2, -1))
    direction = sum(abs(np.diff(values, axis=k) - np.diff(goal, axis=k)).mean((-2, -1)) for k in (-2, -1))
    target = (13 if golden else 22) + goal * (118 if golden else 86)
    mse = np.square(views - target).mean((-2, -1)) / 10000
    error = 44*mismatch + 38*spatial + 8*direction + 13*mse
    # A rapidly sweeping contour should not be pulled toward its distant future.
    divergence = abs(goal - goal[:1]).mean((1, 2))
    weight = np.exp(-5*divergence) / (1+LOOK)**1.55
    activity = np.minimum(1, divergence[2]*2 + direction.mean()*.5)
    motion = structure(views[:, 0], views[:, 2])
    return error @ (weight/weight.sum()) - (.10+.15*activity)*np.minimum(12, motion)


class Regions:
    def __init__(self, rgb, golden):
        full = np.stack([np.asarray(Image.fromarray(im).convert("L")) for im in rgb])
        self.invalid = np.pad((full.max(0) == 0).astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        self.gray = np.stack([np.asarray(Image.fromarray(f).reduce(2)) for f in full])
        self.golden = golden
        rng = np.random.default_rng(171)
        widths = sorted({w for options in SOLID_WIDTHS.values() for w in options})
        fields = {w: _fields(self.gray, self.invalid, w, rng, golden) for w in widths}
        self.fields = {}
        for span, sizes in SOLID_WIDTHS.items():
            for tone in (0, 1):
                allowed = sizes[1:] if span == 8 and golden and not tone else sizes
                sites, cost = (np.concatenate(parts) for parts in zip(*(fields[w][tone] for w in allowed)))
                cost += 6 * np.maximum(0, span*20/sites[:, 2] - 1.3)**2
                self.fields[span, tone] = sites, cost
        self.limb = _limb(self.gray, self.invalid, rng)

    def field(self, span, tone, times):
        sites, cost = self.fields[span, tone]
        views = sample(self.gray, sites, times)
        wrong = ((views >= THRESHOLD) != tone).mean((2, 3))
        loss = cost + 135*wrong[:, 0] + 115*wrong.mean(1)
        count = 640 if self.golden and not tone else 320
        order = np.argpartition(loss, count)[:count]
        return Options(sites[order], loss[order], views[order, 0].mean((1, 2)))

    def edges(self, shapes, times):
        if not shapes:
            return
        now = sample(self.gray, self.limb, times[:1])
        index = faiss.IndexFlatL2(48)
        index.add(_shape_vector(now))
        goals = np.stack(shapes)
        coarse = goals[:, 0].reshape(-1, 6, 2, 8, 2).mean((2, 4)).reshape(-1, 48)
        _, ids = index.search(coarse, 32)
        shifts = np.array([[0, 0], [-3, 0], [3, 0], [0, -3], [0, 3]])
        for goal, group in zip(goals, ids):
            sites = np.repeat(self.limb[group], len(shifts), axis=0)
            sites[:, :2] += np.tile(shifts, (len(group), 1))
            sites = sites[valid_sites(self.invalid, sites)]
            views = sample(self.gray, sites, times, 2)
            loss = edge_loss(views, goal, self.golden)
            if self.golden:
                x, y, w = sites[:, :3].T
                loss += 2 * (np.hypot(x+w/2-512, y+w*3/8-512) < 365)
            order = np.argpartition(loss, 23)[:24]
            yield Options(sites[order], loss[order], views[order, 0].mean((1, 2)))
