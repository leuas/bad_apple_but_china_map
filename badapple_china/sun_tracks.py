"""Long-lived solar tracks and independent, per-frame cut decisions for V3."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .features import apply_d4
from .mars_quadtree import GRID, Leaf
from .sun_matcher import Clip, THRESHOLD, TURNS
from .sun_motion import structure

LOOK = np.array([0, 2, 4, 8, 12, 16, 24])
FRAMES = 150
LEVELS = (31, 119)


def _cells(span):
    return [Leaf(x, y, span, 0) for y in range(0, GRID, span) for x in range(0, GRID, span)]


def _children(node):
    half = node.span // 2
    for y in (node.row, node.row + half):
        for x in (node.col, node.col + half):
            yield Leaf(x, y, half, 0)


def targets(frames):
    """8×6 shape per leaf at each of the three display scales."""
    result = {}
    for span in (2, 4, 8):
        grid = GRID // span
        data = np.stack([np.asarray(frame.resize((grid*8, grid*6), Image.Resampling.BOX)) for frame in frames])
        blocks = data.reshape(len(data), grid, 6, grid, 8).transpose(1, 3, 0, 2, 4)
        for leaf in _cells(span):
            result[leaf] = blocks[leaf.row//span, leaf.col//span].astype(np.float32) / 255
    return result


class StableGrid:
    """Keep a small tree open through short absences, with independent release times."""

    def __init__(self, goals):
        self.coverage = {node: goal.mean((1, 2)) for node, goal in goals.items() if node.span > 2}
        self.open = {}

    def visit(self, node, time):
        if node.span > 2:
            light = self.coverage[node][time:time+6]
            mixed = np.minimum(light, 1-light)
            if node in self.open:
                if mixed.max() > .035:
                    self.open[node] = time
                delay = 16 + (node.col * 3 + node.row * 7) // 4 % 9
                if time - self.open[node] >= delay and not any(c in self.open for c in _children(node)):
                    del self.open[node]
                    yield node
                    return
            elif (mixed > (.09 if node.span == 8 else .16)).sum() >= 3:
                self.open[node] = time
            else:
                yield node
                return
            for child in _children(node):
                yield from self.visit(child, time)
        else:
            yield node


def _features(gray, sites):
    """Sample reduced luma only for scoring. Keep a single uninterrupted clock per site."""
    x, y, width, start = sites.T
    xx = (x[:, None] + width[:, None] * np.arange(1, 16, 2) // 16) // 4
    yy = (y[:, None] + width[:, None] * np.arange(1, 12, 2) // 16) // 4
    indices = np.arange(FRAMES)[:, None] + start
    return gray[indices[:, :, None, None], yy[:, :, None], xx[:, None, :]]


def _motion(views):
    # Spatial pooling suppresses JPEG blocks. Reward persistent evolution, not
    # isolated spikes, uniform exposure changes or high-frequency shimmer.
    local = structure(views[:-1], views[1:])
    slow = structure(views[:-4], views[4:])
    return np.minimum(np.median(local, axis=0), .65 * np.median(slow, axis=0))


@dataclass(frozen=True)
class Track:
    # Source coordinates and the index the clock would have had at output t=0.
    origin: Clip
    since: int
    bright: bool

    def child(self, parent, child):
        crop = self.origin.child(parent, child)
        if crop is None:
            raise ValueError("Non-divisible solar track")
        return Track(crop, self.since, self.bright)


def cut_needed(track, light, observed, time):
    """Schmitt trigger: lower the switch barrier for real, persistent polarity flips."""
    if track is None:
        return True
    contrary = 1-light if track.bright else light
    age = time - track.since
    # Stagger borderline decisions by location, never by a global frame phase.
    jitter = ((track.origin.x * 7 + track.origin.y * 11) % 17 - 8) * .006
    confidence = .62 * contrary[0] + .28 * contrary[1] + .10 * contrary[2]
    penalty = .14 * max(0, 1 - age / 15) * (1 - abs(2*contrary[0] - 1))
    if confidence > .56 + jitter + penalty and contrary[0] > .42:
        return True
    # The Sun can drift out of range even while the target stays still.
    wrong = observed < 78 if track.bright else observed > 55
    return age >= 12 and contrary[0] < .15 and wrong


class TrackPool:
    """Spatially distinct sites, with 150 real observations available from each origin."""

    def __init__(self, gray, span, rng, count=10000):
        widths = {2: [32, 40, 48, 64], 4: [64, 80, 96, 112], 8: [128, 160, 192]}[span]
        width = rng.choice(widths, count)
        # Sample the observed disk and both limbs, not the black corners.
        radius = 430 * np.sqrt(rng.random(count))
        angle = rng.uniform(0, np.pi * 2, count)
        x = np.clip((512 + radius*np.cos(angle) - width/2).astype(int), 0, 1024-width)
        y = np.clip((512 + radius*np.sin(angle) - width*3/8).astype(int), 0, 1024-width*3//4)
        self.sites = np.column_stack((x, y, width, rng.integers(len(gray) - FRAMES + 1, size=count)))
        self.views = _features(gray, self.sites)
        self.turns = rng.choice(TURNS, count)
        for turn in TURNS[1:]:
            transformed = self.turns == turn
            self.views[:, transformed] = apply_d4(self.views[:, transformed], turn)
        self.mean = self.views.mean((2, 3), dtype=np.float32)
        self.light = (self.views >= THRESHOLD).mean((2, 3), dtype=np.float32)
        self.motion = np.concatenate([_motion(chunk) for chunk in np.array_split(self.views, 32, axis=1)])
        self.scale = np.maximum(0, span*20 / width - 1)
        self.center = np.column_stack((x + width//2, y + width*3//8))
        self.origins = [Clip(*map(int, site), int(turn)) for site, turn in zip(self.sites, self.turns)]

    def rank(self, goal, indices, bright, neighbor):
        # Search by sustained tone first. Evaluate the actual spatial history
        # of the shortlisted videos rather than matching only the first frame.
        level = LEVELS[bright]
        sustained = self.mean[indices].mean(0)
        coarse = abs(sustained - level) + .5 * abs(self.mean[indices[0]] - level)
        coarse += 16 * self.scale - 4 * np.minimum(7, self.motion)
        occupancy = goal.mean((1, 2))
        expected = .6 * occupancy[0] + .4 * occupancy[1]
        coarse += 35 * abs(self.light[indices].mean(0) - bright)
        ids = np.argpartition(coarse, 480)[:480]
        if .12 < expected < .88:
            # Offer genuine mixed-tone patches for partial silhouettes instead
            # of forcing every edge to the nearest uniform tone.
            shape = ((self.views[indices[0]].astype(np.float32) -
                      (LEVELS[0] + goal[0] * (LEVELS[1]-LEVELS[0]))) ** 2).mean((1, 2))
            ids = np.union1d(ids, np.argpartition(shape, 96)[:96])
        views = self.views[indices[:, None], ids].astype(np.float32)
        reference = LEVELS[0] + (LEVELS[1] - LEVELS[0]) * goal
        spatial = ((views - reference[:, None]) ** 2).mean((2, 3))
        mismatch = ((views >= THRESHOLD) != (goal[:, None] >= .5)).mean((2, 3))
        # Long-term predictions beyond a new target reversal shouldn't dictate today's crop.
        weights = 1 / (1 + LOOK / 4)
        weights *= 1 - .85 * abs(goal.mean((1, 2)) - int(bright))
        weights /= weights.sum()
        loss = weights @ (spatial + 3400 * mismatch)
        means = self.mean[indices[:, None], ids]
        trend = np.diff(means, axis=0) - np.diff(reference.mean((1, 2)))[:, None]
        loss += .12 * (trend ** 2).mean(0) + .28 * (means[0] - neighbor) ** 2
        loss += 950 * self.scale[ids] ** 2 - 340 * np.minimum(self.motion[ids], 7)
        # Background clocks should remain usable well beyond the short forecast.
        loss += 4200 * abs(self.light[indices[0]::8, ids].mean(0) - bright) * abs(2*expected-1)
        loss += 1200 * abs(means[0] - level) / 80
        return ids, loss


class VideoWall:
    def __init__(self, rgb, adaptive):
        self.gray = np.stack([np.asarray(Image.fromarray(frame).convert("L").reduce(4)) for frame in rgb])
        rng = np.random.default_rng(3664)
        self.pools = {s: TrackPool(self.gray, s, rng) for s in ((8, 4, 2) if adaptive else (4,))}
        self.adaptive = adaptive
        self.roots = _cells(8 if adaptive else 4)
        self.inherited = self.restored = 0

    def plan(self, goals):
        tree = StableGrid(goals)
        previous, parked = {}, {}
        for time in range(FRAMES):
            leaves = ([n for root in self.roots for n in tree.visit(root, time)]
                      if self.adaptive else self.roots)
            indices = np.minimum(time + LOOK, FRAMES - 1)
            current, pending = {}, []
            occupied = Counter()
            used = set()
            tones = np.full((GRID, GRID), np.nan)
            for node in leaves:
                track = previous.get(node)
                if not track:
                    span = node.span * 2
                    while span <= 8:
                        parent = Leaf(node.col//span*span, node.row//span*span, span, 0)
                        if parent in previous:
                            track = previous[parent].child(parent, node)
                            break
                        span *= 2
                    if not track:
                        track = parked.get(node)
                shape = goals[node][indices]
                light = shape.mean((1, 2))
                observed = None
                if track:
                    c = track.origin.advance(time)
                    x, y, r, b = c.box
                    observed = self.gray[c.index, y//4:b//4, x//4:r//4].mean()
                if cut_needed(track, light, observed, time) or (track.origin.box, track.origin.index) in used:
                    bright = bool(.7*light[0] + .3*light[1] > .5)
                    pending.append((node, shape, bright))
                    continue
                if node not in previous:
                    if track is parked.get(node):
                        self.restored += 1
                    else:
                        self.inherited += 1
                current[node] = track
                used.add((track.origin.box, track.origin.index))
                occupied[(c.x+c.width//2)//24, (c.y+c.width*3//8)//24] += 1
                tones[node.row:node.row+node.span, node.col:node.col+node.span] = observed

            for node, shape, bright in pending:
                x, y, s = node.col, node.row, node.span
                near = tones[max(0, y-1):y+s+1, max(0, x-1):x+s+1]
                same = near[np.isfinite(near) & ((near >= THRESHOLD) == bright)]
                pool = self.pools[s]
                ids, loss = pool.rank(shape, indices, bright, same.mean() if same.size else LEVELS[bright])
                centers = pool.center[ids] // 24
                loss += 700 * np.array([occupied[tuple(key)] for key in centers])
                for rank in np.argsort(loss):
                    candidate = pool.origins[ids[rank]]
                    if ((candidate.box, candidate.index) not in used
                            and (node not in previous or candidate.box != previous[node].origin.box)):
                        break
                else:
                    raise ValueError("No distinct site in shortlist")
                choice = ids[rank]
                used.add((candidate.box, candidate.index))
                occupied[tuple(centers[rank])] += 1
                tones[y:y+s, x:x+s] = pool.mean[time, choice]
                current[node] = Track(candidate, time, bright)
            parked.update(previous)
            previous = current
            yield leaves, {n.box: current[n].origin.advance(time) for n in leaves}
