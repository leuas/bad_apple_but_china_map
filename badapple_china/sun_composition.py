"""Shape-aware playback: quiet fields and an independently tracked solar limb."""

import numpy as np
from PIL import Image

from .mars_quadtree import Leaf
from .sun_matcher import Clip, THRESHOLD
from .sun_regions import LOOK, largest_blob, sample
from .sun_tracks import FRAMES, _cells, _children


def shapes(frames, golden):
    """Pool only scoring targets. D reverses the reference relation once, never RGB."""
    result = {}
    for span in (8, 4, 2, 1):
        grid = 64 // span
        data = np.stack([np.asarray(im.resize((grid*16, grid*12), Image.Resampling.BILINEAR)) for im in frames])
        if golden:
            data = 255 - data
        blocks = data.reshape(len(data), grid, 12, grid, 16).transpose(1, 3, 0, 2, 4)
        for node in _cells(span):
            result[node] = blocks[node.row//span, node.col//span]
    return result


class DetailGrid:
    def __init__(self, goals):
        self.open = {}
        self.triggers = {}
        for node, goal in goals.items():
            if node.span == 1:
                continue
            light = goal >= 128
            coverage = light.mean((1, 2))
            mixed = np.minimum(coverage, 1 - coverage)
            if node.span == 2:
                # A simple diagonal fits one limb. Spend four tiles only on thin
                # strokes, multiple crossings or corners that a single arc misses.
                crossings = [np.count_nonzero(np.diff(light, axis=k), axis=k) for k in (1, 2)]
                complex_edge = np.maximum(*[(v >= 2).mean(1) for v in crossings])
                split = (mixed > .055) & (complex_edge > .32)
            else:
                split = mixed > (.018 if node.span == 8 else .05)
            self.triggers[node] = split, mixed

    def visit(self, node, time):
        if node.span == 1:
            yield node
            return
        split, mixed = self.triggers[node]
        fine = node.span == 2
        if node in self.open:
            if (split[time:time+3].any() if fine else mixed[time:time+4].max() > .012):
                self.open[node] = time
            delay = (4 if fine else 12) + (node.col + 3*node.row) % 5
            if time - self.open[node] >= delay and not any(c in self.open for c in _children(node)):
                del self.open[node]
        elif np.count_nonzero(split[time:time+4]) >= 2:
            self.open[node] = time
        if node in self.open:
            for child in _children(node):
                yield from self.visit(child, time)
        else:
            yield node


def inherit(origin, parent, child):
    """Unlike V3-B, a child may be smaller than 32px if exactly representable."""
    scale = parent.span // child.span
    if origin.width % (4 * scale):
        return None
    w = origin.width // scale
    dx, dy = (child.col-parent.col)//child.span, (child.row-parent.row)//child.span
    if origin.turn in (2, 4):
        dx = scale - dx - 1
    if origin.turn in (2, 6):
        dy = scale - dy - 1
    return Clip(origin.x + dx*w, origin.y + dy*(w*3//4), w, origin.index, origin.turn)


def keep_views(views, goals, ages, golden):
    """Recheck geometry at playback time; mean luma alone misses dark holes."""
    target = goals >= .5
    light = views >= THRESHOLD
    wrong = light != target
    error = wrong.mean((2, 3))
    mass = target[:, 0].mean((1, 2))
    mixed = np.minimum(mass, 1-mass)
    now = views[:, 0]
    grouped = wrong[:, 0].reshape(-1, 6, 2, 8, 2).mean((2, 4)) >= .5
    hole = largest_blob(grouped)
    drift = .72*error[:, 0] + .19*error[:, 1] + .09*error[:, 2]
    # Don't let a future reversal make a good current field switch early.
    recent = np.clip(1 - ages / 7, 0, 1)
    solid = (error[:, 0] < .07 + .17*recent) & (hole < .075 + .18*recent)
    solid &= (drift < .10 + .09*recent) | (error[:, 0] < .03)
    means = now.mean((1, 2))
    solid &= np.where(mass > .5, means > (85 if golden else 79), means < (25 if golden else 44))
    # A moving boundary can leave the current crop at the next observation.
    # Avoid a cut to a transient edge that would need replacing immediately.
    sweep = abs(goals[:, 2]-goals[:, 0]).mean((1, 2))
    tolerance = .30 + .17*recent + .18*sweep
    edge = (error[:, 0] < tolerance) & (drift < tolerance+.02)
    edge &= hole < tolerance
    # For a fast sweep, wait for a decisive change in polarity and cut once,
    # instead of inserting a succession of one-frame transitional shapes.
    fast = sweep > .28
    opposite = abs(light[:, 0].mean((1, 2)) - mass)
    edge |= fast & (opposite < .52) & (error[:, 0] < .57)
    return np.where(mixed < .055, solid, edge) | ((ages == 1) & (error[:, 0] < .71))


class Footprints:
    """Reserve continuing sources first, independent of rotation or mirroring."""

    def __init__(self, capacity):
        self.rows = np.empty((capacity, 8), np.float32)
        self.count = 0
        self.clocks = set()

    def add(self, node, clip, mean):
        self.clocks.add((clip.box, clip.index))
        self.rows[self.count] = (clip.x, clip.y, clip.width, clip.index, node.col+node.span/2,
                                 node.row+node.span/2, node.span, mean)
        self.count += 1

    def penalties(self, node, options, time):
        if not self.count:
            return np.zeros(len(options.sites))
        x, y, w, start, _ = options.sites.astype(np.float32).T[:, :, None]
        u, v, size, clock, col, row, span, level = self.rows[:self.count].T
        dx = np.abs(x+w/2 - (u+size/2))
        dy = np.abs(y+w*.375 - (v+size*.375))
        width = np.maximum(0, np.minimum((w+size)/2 - dx, np.minimum(w, size)))
        height = np.maximum(0, np.minimum((w+size)*.375 - dy, np.minimum(w, size)*.75))
        area = width*height
        iou = area / ((w*w + size*size)*.75 - area)
        window = min(24, FRAMES-time)
        shared = np.maximum(0, window-abs(start-clock))
        temporal = shared / (2*window-shared)
        adjacent = ((abs(col-node.col-node.span/2) <= (span+node.span)/2) &
                    (abs(row-node.row-node.span/2) <= (span+node.span)/2))
        proximity = np.maximum(0, 1 - (dx*dx+dy*dy)/2304)
        overlap = iou**2 * (32 + 18*temporal + 65*adjacent) + 24*(iou > .5)
        loss = overlap.max(1) + 1.4*proximity.sum(1)
        if adjacent.any():
            similar = np.maximum(0, 1-abs(options.mean[:, None]-level[adjacent])/38)
            loss += 12*(similar*proximity[:, adjacent]).max(1)
            same = (options.mean[:, None] >= THRESHOLD) == (level[adjacent] >= THRESHOLD)
            loss += .35*(abs(options.mean[:, None]-level[adjacent])*same).mean(1)
        loss[(iou == 1).any(1)] += 500
        loss[((iou == 1) & (clock == start)).any(1)] = np.inf
        return loss


class Composition:
    def __init__(self, regions):
        self.regions = regions
        self.inherited = self.restored = 0

    def plan(self, goals, start=0, end=FRAMES, *, policy=None):
        grid = DetailGrid(goals)
        roots = _cells(8)
        previous, parked, born = {}, {}, {}
        for time in range(start, end):
            leaves = [n for root in roots for n in grid.visit(root, time)]
            times = np.minimum(time+LOOK, end-1)
            shapes_now = np.stack([goals[node][times] for node in leaves]).astype(np.float32) / 255
            old, inherited = {}, set()
            for j, node in enumerate(leaves):
                origin = previous.get(node)
                if origin is None:
                    span = node.span * 2
                    while span <= 8:
                        parent = Leaf(node.col//span*span, node.row//span*span, span, 0)
                        if parent in previous:
                            origin = inherit(previous[parent], parent, node)
                            if origin:
                                inherited.add(node)
                            break
                        span *= 2
                    origin = origin or parked.get(node)
                if origin:
                    old[j] = origin
            current = {}
            used = Footprints(len(leaves))
            if old:
                sites = np.array([(c.x, c.y, c.width, c.index, c.turn) for c in old.values()])
                views = sample(self.regions.gray, sites, times, 2)
                ages = np.array([time - born.get(leaves[j], time-12) for j in old])
                keep = keep_views(views, shapes_now[list(old)], ages, self.regions.golden)
                if policy is not None:
                    keep = policy.retention(keep, views, shapes_now[list(old)], ages)
                # A reactivated parent must not steal a currently playing view.
                priority = sorted(enumerate(old.items()), key=lambda item: leaves[item[1][0]] not in previous)
                for k, (j, origin) in priority:
                    if not keep[k] or (origin.box, origin.index) in used.clocks:
                        continue
                    node = leaves[j]
                    if node not in previous:
                        self.inherited += int(node in inherited)
                        self.restored += int(node not in inherited)
                        born[node] = time
                    current[node] = origin
                    used.add(node, origin, views[k, 0].mean())

            fields, edges = {}, []
            if policy is not None:
                policy.begin(time, goals, current)
            for j, node in enumerate(leaves):
                if node in current:
                    continue
                light, following, future = shapes_now[j, :3].mean((1, 2))
                sweeping = abs(light-future) > .23 and abs(light-following) > .09
                if .075 < light < .925 and not sweeping:
                    edges.append(j)
                else:
                    fields.setdefault((node.span, int(.65*light+.35*following > .5)), []).append(j)

            def assign(j, options, strength):
                node = leaves[j]
                if policy is not None:
                    options = policy.forecast(node, options)
                loss = options.loss + strength*used.penalties(node, options, time)
                if j in old:
                    c = old[j]
                    loss[np.all(options.sites[:, :3] == (c.x, c.y, c.width), axis=1)] += 1000
                if policy is not None:
                    loss = policy.rerank(node, options, loss)
                rank = loss.argmin()
                if not np.isfinite(loss[rank]):
                    raise ValueError("No distinct solar window available")
                origin = Clip(*map(int, options.sites[rank]))
                used.add(node, origin, options.mean[rank])
                current[node] = origin
                born[node] = time

            for j, options in zip(edges, self.regions.edges([shapes_now[j] for j in edges], times), strict=True):
                assign(j, options, .20)
            for (span, tone), group in sorted(fields.items(), reverse=True):
                options = self.regions.field(span, tone, times)
                for j in group:
                    assign(j, options, .38 if self.regions.golden and not tone else .85)

            parked.update(previous)
            previous = current
            yield leaves, {node.box: current[node].advance(time) for node in leaves}
