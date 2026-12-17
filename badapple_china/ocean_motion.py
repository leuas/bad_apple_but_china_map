"""V5: choose real moving crests and follow them without changing V4 cut times."""

import json
from dataclasses import replace

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .ocean import CYAN, INK, WHITE, label
from .ocean_detail import cost_volume, score
from .ocean_match import THRESHOLD, TICK, footprint
from .ocean_shapes import skeletons
from .ocean_sources import DIV, START


def trajectory(pixels, threshold=THRESHOLD, *, sequence=True):
    """Track the main bright component; missing frames are not bridged.

    The two tips are the ends of the principal-axis span. Assign them by
    minimum displacement so that a PCA sign flip doesn't fake a reversal.
    """
    masks = np.zeros_like(pixels, np.uint8)
    tips = np.zeros((len(pixels), 2, 2), np.float32)
    geometry = np.zeros((len(pixels), 4), np.float32)
    for t, image in enumerate(pixels):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(image >= threshold))
        if count <= 1:
            continue
        k = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        area = stats[k, cv2.CC_STAT_AREA]
        if area < 12:
            continue
        masks[t] = labels == k
        y, x = np.nonzero(masks[t])
        points = np.column_stack((x, y)).astype(np.float32)
        centre, axes = cv2.PCACompute(points, mean=None)
        along = (points-centre) @ axes[0]
        lo, hi = along.min(), along.max()
        length = hi-lo+1
        ends = centre + np.array([[lo], [hi]])*axes[0]
        if sequence and t and np.linalg.norm(ends[::-1]-tips[t-1]) < np.linalg.norm(ends-tips[t-1]):
            ends = ends[::-1]
        tips[t] = ends
        u, v = axes[0]
        # Double the angle: a line and its 180-degree rotation have the same axis.
        geometry[t] = (u*u-v*v, 2*u*v, length/32, area/length/24)
    _, crossings = skeletons(masks)
    # Keep branch motion spatial, not just a count of junctions.
    junctions = (crossings >= 3).reshape(len(masks), 3, 8, 4, 8).any((2, 4))
    return tips, geometry, junctions.astype(np.float32)


def motion_error(reference, observed):
    """Compare successive positions and shape changes, including appearance/disappearance."""
    rt, rg, rj = reference
    ot, og, oj = observed
    present, visible = rg[:, 2] > 0, og[:, 2] > 0
    paired = present & visible
    valid = paired[1:] & paired[:-1]
    moving = present[1:] & present[:-1]
    # Each sequence can have the opposite endpoint ordering on entry.
    def velocity_error(tips):
        delta = np.diff(rt-tips, axis=0)
        return np.linalg.norm(delta, axis=2).mean(1)

    err = np.minimum(velocity_error(ot), velocity_error(ot[:, ::-1]))
    speed = np.where(valid, np.minimum(err/8, 1), 1)[moving]
    delta = np.abs(np.diff(rg-og, axis=0))
    shape = np.where(valid, np.minimum(1, delta @ [.18, .18, .65, .9]), 1)[moving]
    fork = np.abs(np.diff(rj-oj, axis=0)).sum((1, 2)).clip(0, 1)
    return dict(tips=float(speed.mean()) if len(speed) else 0.,
                axis_and_extent=float(shape.mean()) if len(shape) else 0.,
                junctions=float(fork.mean()), presence=float((present != visible).mean()))


def loss(errors):
    return (.4*errors["tips"] + .3*errors["axis_and_extent"] +
            .1*errors["junctions"] + .2*errors["presence"])


def previews(shot, stream, ages):
    return np.stack([shot.extract(stream[shot.first+TICK[t]], t, DIV, (32, 24)) for t in ages])


def native_rank(seed, stream, poses, reference):
    """Compare the wave before any tracking pan; this is a fixed sensor rectangle."""
    pixels = previews(seed, stream, poses)
    return loss(motion_error(reference, trajectory(pixels)))


def shortlist(hits, key, start, ref, gray, blocked, rapid):
    pivot = key[1]-start
    poses = np.arange(max(0, pivot-4), min(len(ref), pivot+5))
    reference = trajectory(ref[poses], 128)
    ranked = []
    for rank, (idx, seed) in enumerate(hits.get(key, ())):
        if seed.source in blocked:
            continue
        shot = replace(seed, first=seed.first-int(TICK[pivot]))
        stream = gray[shot.source]
        if shot.first < 0 or shot.first+TICK[len(ref)-1] >= len(stream):
            continue
        error = native_rank(shot, stream, poses, reference)
        ranked.append((error + .001*rank, idx, shot, pivot, error))
    return sorted(ranked, key=lambda item: item[0])[:28 if rapid else 5]


def camera_beam(costs, speed, width=64):
    """Optimize position and velocity jointly instead of smoothing a path after scoring.

    Backward costs ignore acceleration, giving the forward beam a lower bound
    on the remaining error. This lets a pan begin before a feature enters.
    """
    n, h, w = costs.shape
    future = costs.copy()
    kernel = np.ones((speed*2+1, speed*2+1), np.uint8)
    for t in range(n-2, -1, -1):
        future[t] += cv2.erode(future[t+1], kernel)
    # Arrays use y,x until the final conversion to sensor coordinates.
    starts = np.argsort(future[0].ravel())[:width]
    xy = np.column_stack(np.unravel_index(starts, (h, w)))
    velocity = np.zeros_like(xy)
    total = costs[0, xy[:, 0], xy[:, 1]]
    history = [(xy, None)]
    for t in range(1, n):
        step = speed if t == 1 else 1
        changes = np.mgrid[-step:step+1, -step:step+1].reshape(2, -1).T
        parent = np.repeat(np.arange(len(xy)), len(changes))
        v = (velocity[:, None]+changes).reshape(-1, 2)
        p = xy[parent]+v
        valid = ((np.abs(v) <= speed) & (p >= 0) & (p < (h, w))).all(1)
        v, p, parent = v[valid], p[valid], parent[valid]
        if not len(parent):
            return None
        prefix = total[parent] + .002*np.abs(v).sum(1)
        if t > 1:
            prefix += .003*np.abs(v-velocity[parent]).sum(1)
        estimate = prefix + future[t, p[:, 0], p[:, 1]]
        # Retain only the cheapest prefix reaching a given (position, velocity).
        side = 2*speed+1
        state = ((p[:, 0]*w+p[:, 1])*side+v[:, 0])*side+v[:, 1]
        order = estimate.argsort()
        _, unique = np.unique(state[order], return_index=True)
        take = order[np.sort(unique)[:width]]
        xy, velocity = p[take], v[take]
        total = prefix[take] + costs[t, xy[:, 0], xy[:, 1]]
        history.append((xy, parent[take]))
    path = []
    i = total.argmin()
    for xy, parent in reversed(history):
        path.append(xy[i, ::-1])
        if parent is not None:
            i = parent[i]
    return np.array(path[::-1])


def track(seed, stream, top, ref, weight, pivot, rapid):
    costs, origin, unit = cost_volume(seed, stream, top, ref, weight, 27, pivot)
    path = camera_beam(costs, 5 if rapid else 3)
    if path is None:
        return None
    xy = np.rint(origin + unit*path).astype(int)
    if np.any(np.abs(xy[pivot] - [seed.x, seed.y]) > .25*np.array([seed.width, seed.height])):
        return None
    return replace(seed, x=int(xy[0, 0]), y=int(xy[0, 1]), positions=tuple(map(tuple, xy.tolist())))


def evaluate(shot, stream, colour, ref, weight, reference):
    pixels = previews(shot, stream, range(len(ref)))
    truth, foam = ref >= 128, pixels >= THRESHOLD
    overlap = float((truth & foam).sum()/max(1, (truth | foam).sum()))
    errors = motion_error(reference, trajectory(pixels))
    spatial = score(shot, stream, colour, ref, weight)
    cost = spatial + .55*loss(errors) + .65*(1-overlap)
    return dict(cost=cost, spatial=spatial, iou=overlap, motion=loss(errors), **errors)


def refine_pan(base, stream, top, ref, weights, reference, radius):
    """Track rapid reversals near a known valid take at half-step precision.

    Unlike a search for a different crest, this keeps V4's film, clock and
    scale. Each transition scores endpoint motion as well as silhouette fit.
    """
    unit = max(base.width, base.height)/24
    offsets = np.mgrid[-radius:radius+1, -radius:radius+1].reshape(2, -1).T
    limit = np.array([stream.shape[2]*DIV-base.width, stream.shape[1]*DIV-base.height])
    tips, geometry, forks = reference
    history = []
    for t, image in enumerate(ref):
        frame, x, y = base.at(t)
        positions = np.rint([x, y]+offsets*(unit/2)).astype(int)
        positions = positions[((positions >= [0, top]) & (positions <= limit)).all(1)]
        crops = np.stack([replace(base, x=int(u), y=int(v), positions=()).extract(
            stream[frame], 0, DIV, (32, 24)) for u, v in positions])
        bright, truth = crops >= THRESHOLD, image >= 128
        err = ((crops.astype(np.float32)-35)/176 - image/255.)**2 + .65*(bright != truth)
        cost = (err*weights[t]).mean((1, 2))
        cost += .9*np.logical_xor(bright, truth).mean((1, 2))
        # Candidates are alternatives, not successive frames: order both
        # endpoints relative to the reference, not the previous candidate.
        ends, extent, branches = trajectory(crops, sequence=False)
        reverse = np.linalg.norm(ends-tips[t], axis=(1, 2)) > np.linalg.norm(ends[:, ::-1]-tips[t], axis=(1, 2))
        ends[reverse] = ends[reverse, ::-1]
        residual = ends-tips[t], extent-geometry[t], branches-forks[t]
        cost += .11*((extent[:, 2] > 0) != (geometry[t, 2] > 0))
        if t == 0:
            total, xy, previous = cost, positions, residual
            history.append((xy, None))
            continue
        speed = positions[None] - xy[:, None]
        valid = (np.abs(speed) <= 5*unit).all(2)
        if t > 1:
            valid &= (np.abs(speed-velocity[:, None]) <= 5*unit/3).all(2)
        parent, dest = np.where(valid)
        if not len(parent):
            return None
        errors = total[parent] + cost[dest]
        if geometry[t, 2] and geometry[t-1, 2]:
            delta = residual[0][dest]-previous[0][parent]
            tip_cost = np.minimum(1, np.linalg.norm(delta, axis=2).mean(1)/8)
            change = np.abs(residual[1][dest]-previous[1][parent])
            shape_cost = np.minimum(1, change @ [.18, .18, .65, .9])
            visible = (extent[dest, 2] > 0) & (previous[1][parent, 2]+geometry[t-1, 2] > 0)
            errors += np.where(visible, .22*tip_cost+.165*shape_cost, .385)
        errors += .055*np.minimum(1, np.abs(residual[2][dest]-previous[2][parent]).sum((1, 2)))
        # Keep several incoming velocities at each position to avoid
        # pruning the only feasible way through a tight turn.
        order = np.argsort(errors)
        state = (dest*stream.shape[2]*DIV+xy[parent, 0])*stream.shape[1]*DIV+xy[parent, 1]
        unique = np.unique(state[order], return_index=True)[1]
        take = order[np.sort(unique)[:384]]
        parent, dest = parent[take], dest[take]
        total, velocity = errors[take], speed[parent, dest]
        xy, previous = positions[dest], tuple(r[dest] for r in residual)
        history.append((xy, parent))
    path = []
    i = total.argmin()
    for xy, parent in reversed(history):
        path.append(tuple(xy[i].tolist()))
        if parent is not None:
            i = parent[i]
    return replace(base, x=path[-1][0], y=path[-1][1], positions=tuple(reversed(path)))


def proposals(base, keys, a, ref, weight, hits, gray, records, blocked, rapid, reference):
    if rapid:
        s = base.source
        for radius in (2, 4):
            pan = refine_pan(base, gray[s], records[s]["top"], ref, weight, reference, radius)
            if pan is not None:
                yield pan, dict(method="retrack", radius=radius)
    for key in keys:
        for _, idx, seed, pivot, native in shortlist(hits, key, a, ref, gray, blocked, rapid):
            s = seed.source
            candidate = track(seed, gray[s], records[s]["top"], ref, weight, pivot, rapid)
            if candidate is not None:
                yield candidate, dict(method="crest", row=idx, pose=START+key[1], native_motion=native)


def choose(base, keys, a, ref, weight, hits, gray, colour, records, blocked, occupied):
    reference = trajectory(ref, 128)
    rapid = np.abs(np.diff(ref.astype(np.float32), axis=0)).mean((1, 2)).max() > 75
    before = evaluate(base, gray[base.source], colour[base.source], ref, weight, reference)
    best, best_cost, winner = base, before["cost"], None
    for candidate, info in proposals(base, keys, a, ref, weight, hits, gray, records, blocked, rapid, reference):
        if any(footprint(candidate, j) in occupied[a+j] for j in range(len(ref))):
            continue
        s = candidate.source
        after = evaluate(candidate, gray[s], colour[s], ref, weight, reference)
        if after["cost"] < best_cost and after["motion"] < before["motion"] and after["iou"] >= before["iou"]:
            best, best_cost = candidate, after["cost"]
            winner = dict(**info, before=before, after=after)
    return best, winner


class HandReview:
    """Measure horizontal movement in the decoded two-cell ROI, independent of PCA scoring."""

    def __init__(self, versions=("v4", "v5")):
        self.versions = versions
        self.samples = []
        self.sheet = Image.new("RGB", (1320, 680), INK)
        self.draw = ImageDraw.Draw(self.sheet)
        titles = {"v4": "V4   /   SHAPES", "v5": "V5   /   MOTION", "v6": "V6   /   TIMING",
                  "v7": "V7   /   SEAMS"}
        for i, name in enumerate(("ORIGINAL", *(titles[v] for v in versions))):
            label(self.draw, 20, 118+i*198, name, 16, CYAN)

    def add(self, frame, images):
        sample = {"frame": frame}
        for i, (name, image) in enumerate(zip(("original", *self.versions), images)):
            crop = image.crop((321, 361, 639, 479))
            gray = np.asarray(crop.convert("L"))
            selected = gray < 128 if i == 0 else gray >= THRESHOLD
            selected[:, 158:160] = False
            x = np.where(selected)[1]
            sample[name] = float(x.mean()) if len(x) else None
            if frame in (1029, 1033, 1037, 1041, 1045, 1049):
                left = 170 + (frame-1029)//4 * 190
                if i == 0:
                    label(self.draw, left, 25, str(frame), 17, WHITE)
                tile = image.crop((300, 324, 680, 684))
                self.sheet.paste(tile.resize((184, 174), Image.Resampling.LANCZOS), (left, 64+i*198))
        self.samples.append(sample)

    def save(self, output):
        # Compare on the same visible frames, with no interpolation across gaps.
        xy = np.array([[sample[k] for k in ("original", *self.versions)] for sample in self.samples], float)
        valid = np.isfinite(xy).all(1)
        adjacent = valid[:-1] & valid[1:]
        delta = np.diff(xy, axis=0)[adjacent]
        result = dict(valid_pairs=int(adjacent.sum()), centres_x_px=self.samples)
        for i, version in enumerate(self.versions, 1):
            errors = np.abs(delta[:, i]-delta[:, 0])
            result[version] = dict(missing_frames=int(np.isnan(xy[:, i]).sum()),
                                   displacement_mae_px=float(errors.mean()) if len(errors) else None)
        (output/"hand_motion.json").write_text(json.dumps(result, indent=2))
        self.sheet.save(output/"hand_motion.png")
