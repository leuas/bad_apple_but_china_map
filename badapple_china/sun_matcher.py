"""Match whole, fixed 4:3 windows. The only playback clock is the observation index."""

from __future__ import annotations

from dataclasses import dataclass, replace

import faiss
import numpy as np
from PIL import Image

from .features import apply_d4
from .mars_quadtree import EDGE, GRID, Leaf, partition

THRESHOLD = 63
LEVELS = (20, 126)
WINDOW = 24
LOOK = (0, 1, 4)
TURNS = (0, 2, 4, 6)


@dataclass(frozen=True)
class Clip:
    x: int
    y: int
    width: int
    index: int
    turn: int = 0

    @property
    def box(self):
        return self.x, self.y, self.x + self.width, self.y + self.width * 3 // 4

    def advance(self, steps=1):
        return replace(self, index=self.index + steps)

    def child(self, parent: Leaf, leaf: Leaf):
        """Exact restriction of a displayed rectangle, including reflected axes."""
        n = parent.span // leaf.span
        if self.width % (4 * n) or self.width // n < max(32, leaf.span * 6):
            return None
        dx, dy = (leaf.col - parent.col) // leaf.span, (leaf.row - parent.row) // leaf.span
        if self.turn in (2, 4):
            dx = n - 1 - dx
        if self.turn in (2, 6):
            dy = n - 1 - dy
        w = self.width // n
        return Clip(self.x + dx * w, self.y + dy * (w * 3 // 4), w, self.index, self.turn)

    def image(self, rgb):
        x, y, r, b = self.box
        pixels = rgb[self.index, y:b, x:r]
        if self.turn:
            pixels = apply_d4(pixels.transpose(2, 0, 1), self.turn).transpose(1, 2, 0)
        return Image.fromarray(np.ascontiguousarray(pixels))


def descriptor(pixels):
    small = pixels.reshape(-1, 6, 2, 8, 2).mean((2, 4), dtype=np.float32).reshape(-1, 48)
    return np.column_stack((small, 3 * small.mean(1)))


def patches(gray, coords, offsets):
    """12×16 samples from half-resolution luma, never used as display pixels."""
    x, y, width, index = coords.T
    xx = x[:, None] // 2 + width[:, None] * np.arange(1, 32, 2) // 64
    yy = y[:, None] // 2 + (width[:, None] * 3 // 4) * np.arange(1, 24, 2) // 48
    times = np.minimum(index[:, None] + offsets, len(gray) - 1)
    return gray[times[:, :, None, None], yy[:, None, :, None], xx[:, None, None, :]]


def costs(pixels, goal):
    # Score the present much more strongly than a contour about to enter a cell.
    mse = np.square(pixels.astype(np.float32) - goal).mean((-2, -1))
    mismatch = ((pixels >= THRESHOLD) != (goal >= np.mean(LEVELS))).mean((-2, -1))
    return (mse + 5600 * mismatch) @ [0.54, 0.43, 0.03]


class Library:
    def __init__(self, rgb, duration, count=100_000):
        # Reserve enough runway even for a tile which survives the whole preview.
        starts = len(rgb) - max(WINDOW, duration) + 1
        if starts < 1:
            raise ValueError("Not enough continuous observations for this preview")
        self.gray = np.stack([np.asarray(Image.fromarray(f).convert("L").reduce(2)) for f in rgb])
        rng = np.random.default_rng(171)
        # Sample more densely around coronal structures than in empty outer space.
        width = rng.choice([32, 48, 64, 96, 128, 160], 3 * count)
        x = rng.integers(0, rgb.shape[2] - width + 1)
        y = rng.integers(0, rgb.shape[1] - width * 3 // 4 + 1)
        proposals = np.column_stack((x, y, width, rng.integers(starts, size=len(x))))
        chunks = []
        for group in np.array_split(proposals, 60):
            p = patches(self.gray, group, [0])[:, 0]
            chunks.append(p.std((1, 2)) + rng.uniform(0, 15, len(p)))
        # Reserve one in five proposals for low-contrast, textured dark areas.
        rank = np.concatenate(chunks)
        rank[::5] += 40
        chosen = np.argpartition(-rank, count - 1)[:count]
        self.coords = proposals[chosen]
        samples = []
        for group in np.array_split(self.coords, 25):
            samples.append(patches(self.gray, group, [*LOOK, 12, WINDOW - 1]))
        self.samples = np.concatenate(samples)
        mean = self.samples.mean((-2, -1), dtype=np.float32)
        self.mean = mean.mean(1)
        std = self.samples.std((-2, -1), dtype=np.float32).mean(1)
        motion = np.abs(self.samples[:, 2].astype(np.float32) - self.samples[:, 0]).mean((1, 2))
        self.penalty = 3 * mean.std(1) ** 2 + 70 * np.maximum(0, 3 - motion)
        light = (self.samples >= THRESHOLD).mean((1, 2, 3))
        self.pools = {}
        for tone, level in enumerate(LEVELS):
            score = ((self.mean - level) ** 2 + (std - (10, 36)[tone]) ** 2
                     + 9000 * abs(light - tone) + self.penalty)
            for minimum in (32, 64, 96, 128):
                valid = (self.coords[:, 2] >= minimum) & (std > 5) & (motion > 0.65)
                ids = np.flatnonzero(valid)
                if not len(ids):
                    raise ValueError("Insufficient textured, moving solar windows")
                order = ids[np.argsort(score[ids])[:512]]
                self.pools[tone, minimum] = order, score[order]

        vectors = descriptor(self.samples[:, 0])
        dim = vectors.shape[1]
        if count >= 20_000:
            self.index = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, 256)
            self.index.nprobe = 12
            self.index.train(vectors)
        else:
            self.index = faiss.IndexFlatL2(dim)
        self.index.add(vectors)

    def edges(self, goals):
        queries = np.stack([apply_d4(goals, t) for t in TURNS], axis=1)
        pooled = queries[:, :, 0] * .56 + queries[:, :, 1] * .44
        _, ids = self.index.search(descriptor(pooled), min(24, self.index.ntotal))
        ids = ids.reshape(len(goals), len(TURNS), -1)
        score = costs(self.samples[ids, :len(LOOK)], queries[:, :, None]) + self.penalty[ids]
        for group, loss in zip(ids, score):
            yield group.ravel(), loss.ravel(), np.repeat(TURNS, group.shape[1])


def target(photos, box):
    frames = np.stack([np.asarray(p.crop(box).resize((16, 12), Image.Resampling.BOX)) for p in photos])
    return LEVELS[0] + frames.astype(np.float32) * ((LEVELS[1] - LEVELS[0]) / 255)


class SunMatcher:
    def __init__(self, library: Library, grid=32):
        self.lib = library
        self.grid = grid
        self.previous = {}
        self.held = {}
        self.frame = 0
        self.inherited = 0
        self.leaves = []

    def prior(self, leaf):
        if leaf.box in self.previous:
            return self.previous[leaf.box].advance()
        # A merge can resume the original parent on its uninterrupted clock.
        if leaf.box in self.held:
            then, clip = self.held[leaf.box]
            return clip.advance(self.frame - then)
        span = leaf.span * 2
        while span <= GRID:
            parent = Leaf(leaf.col // span * span, leaf.row // span * span, span, EDGE)
            if parent.box in self.previous:
                return self.previous[parent.box].advance().child(parent, leaf)
            span *= 2
        return None

    def match(self, photos):
        if self.frame % 2:
            # Even fast-moving contours must play a video, not one still.
            self.previous = {box: c.advance() for box, c in self.previous.items()}
            self.frame += 1
            return self.leaves, self.previous
        leaves = partition(np.asarray(photos[0]), self.grid, adjacent=np.asarray(photos[1]))
        self.leaves = leaves
        lib = self.lib
        old = [self.prior(leaf) for leaf in leaves]
        goals = np.empty((len(leaves), len(LOOK), 12, 16), np.float32)
        for i, leaf in enumerate(leaves):
            if leaf.tone == EDGE:
                goals[i] = target(photos, leaf.box)
            else:
                goals[i].fill(LEVELS[leaf.tone])
        held_loss = np.full(len(leaves), np.inf)
        means = np.zeros(len(leaves))
        continuing = [i for i, clip in enumerate(old) if clip is not None]
        if continuing:
            coords = np.array([(c.x, c.y, c.width, c.index) for c in old if c is not None])
            views = patches(lib.gray, coords, LOOK)
            for j, i in enumerate(continuing):
                if old[i].turn:
                    views[j] = apply_d4(views[j], old[i].turn)
            held_loss[continuing] = costs(views, goals[continuing])
            means[continuing] = views[:, 0].mean((1, 2))

        # Never refresh for age or diversity. Only reconsider a visibly poor match.
        reconsider = [held_loss[i] > {EDGE: 1300, 0: 700, 1: 3200}[leaf.tone]
                      for i, leaf in enumerate(leaves)]
        edges = [i for i, leaf in enumerate(leaves) if leaf.tone == EDGE and reconsider[i]]
        rankings = lib.edges(goals[edges])
        occupied = []
        used = {(c.x, c.y, c.width) for c, check in zip(old, reconsider) if c and not check}
        neighbours = np.full((GRID, GRID), np.nan)
        current = {}
        for i, leaf in enumerate(leaves):
            clip = old[i]
            x, y, s = leaf.col, leaf.row, leaf.span
            if reconsider[i]:
                if leaf.tone == EDGE:
                    ids, loss, turns = next(rankings)
                else:
                    minimum = 128 if s >= 16 else 96 if s >= 8 else 64 if s >= 4 else 32
                    ids, loss = lib.pools[leaf.tone, minimum]
                    # Nearby solids should agree in tone, not necessarily in texture.
                    adjacent = [neighbours[y, x-1] if x else np.nan, neighbours[y-1, x] if y else np.nan]
                    same = [v for v in adjacent if np.isfinite(v) and (v >= THRESHOLD) == leaf.tone]
                    if same:
                        loss = loss + 0.6 * (lib.mean[ids] - np.mean(same)) ** 2
                    # Spread large fields across different coronal loops.
                    cx, cy, width, _ = lib.coords[ids].T
                    px, py = cx + width // 2, cy + width * 3 // 8
                    loss = loss + 250 * ((px * 13 + py * 29 + x * 23 + y * 17 + s) % 97) / 97
                    if s >= 8:
                        for ox, oy, ow in occupied:
                            radius = (width + ow) / 2
                            overlap = np.maximum(0, 1 - np.hypot(px-ox, py-oy) / radius)
                            loss += 900 * overlap ** 2
                ranked = np.argsort(loss)
                best = ranked[0]
                best_cost = np.inf
                for rank in ranked:
                    if loss[rank] >= best_cost:
                        break
                    cx, cy, w, _ = map(int, lib.coords[ids[rank]])
                    if clip and (cx, cy, w) == (clip.x, clip.y, clip.width):
                        continue  # never rewind an already-playing region
                    score = loss[rank] + 8000 * ((cx, cy, w) in used)
                    if score < best_cost:
                        best, best_cost = rank, score
                if best_cost + 800 < held_loss[i]:
                    turn = int(turns[best]) if leaf.tone == EDGE else 0
                    clip = Clip(*map(int, lib.coords[ids[best]]), turn)
                    means[i] = lib.mean[ids[best]]
            if clip == old[i] and leaf.box not in self.previous and leaf.box not in self.held:
                self.inherited += 1
            neighbours[y:y+s, x:x+s] = means[i]
            used.add((clip.x, clip.y, clip.width))
            if s >= 8:
                occupied.append((clip.x + clip.width // 2, clip.y + clip.width * 3 // 8, clip.width))
            current[leaf.box] = clip
            self.held[leaf.box] = self.frame, clip
        self.frame += 1
        self.previous = current
        return leaves, current
