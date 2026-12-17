"""Retrieve whole rectangular shots, then cut a minimum-cost timeline per cell."""

from dataclasses import dataclass, replace

import cv2
import faiss
import numpy as np

from .ocean_sources import COUNT, DIV, FPS, RATE

STEP = 5  # interval between possible cut points, not a permitted shot length
MIN_SHOT = 10
LOOK = (0, 1, 3, 6, 12, 18, 24, 30, 36, 42, 44)
HORIZON = LOOK[-1] + 1
THRESHOLD = 126
TICK = np.rint(np.arange(COUNT) * RATE / FPS).astype(int)


def boundaries(cell):
    """Stagger cuts spatially, keeping at least MIN_SHOT frames at either end."""
    phase = (cell % 8 + 2 * (cell // 8)) % STEP
    return [0, *range(MIN_SHOT + phase, COUNT - MIN_SHOT + 1, STEP), COUNT]


@dataclass(frozen=True)
class Shot:
    source: int
    first: int
    x: int
    y: int
    width: int
    height: int
    turn: int = 0
    mirror: bool = False
    dx: float = 0
    dy: float = 0
    positions: tuple[tuple[int, int], ...] = ()

    def at(self, age):
        """Native frame and unrotated, integer sensor coordinates."""
        if self.positions:
            return (self.first + int(TICK[age]), *self.positions[age])
        return (self.first + int(TICK[age]), round(self.x + self.dx * age), round(self.y + self.dy * age))

    def velocity(self, age):
        if not self.positions:
            return self.dx, self.dy
        x, y = self.positions[age]
        px, py = self.positions[max(0, age-1)]
        return x-px, y-py

    def extract(self, frame, age, divisor=1, size=(160, 120)):
        _, x, y = self.at(age)
        x, y = round(x / divisor), round(y / divisor)
        w, h = self.width // divisor, self.height // divisor
        if x < 0 or y < 0 or x + w > frame.shape[1] or y + h > frame.shape[0]:
            raise ValueError("ocean crop outside source")
        crop = frame[y:y+h, x:x+w]
        # Resize first so rotations never require resampling or padded corners.
        tile = cv2.resize(crop, size[::-1] if self.turn % 2 else size, interpolation=cv2.INTER_AREA)
        tile = np.rot90(tile, self.turn)
        return tile[:, ::-1] if self.mirror else tile


def descriptor(gray):
    flat = gray.reshape(len(gray), -1)
    return np.hstack((flat.astype(np.float32) / 180, (flat >= THRESHOLD).astype(np.float32) * .72))


def grid(image, w, h, stride):
    return np.lib.stride_tricks.sliding_window_view(image, (h, w))[::stride, ::stride]


def master_grid(frame):
    # A 270 px proxy sampled at ::4 has 68 samples but only 67 *full*
    # blocks. Do not let a partial last block extend a crop off the sensor.
    h, w = frame.shape
    return grid(frame[:h//4*4:4, :w//4*4:4], 16, 12, 8)


def motion(a, b):
    """Gradient-weighted normal optical flow (pixels per sample), and boundary normal."""
    # Local brightness constancy: v_normal = -It * grad(I) / |grad(I)|².
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    mid = (a + b) * .5
    gx = (mid[:, 1:-1, 2:] - mid[:, 1:-1, :-2]) * .5
    gy = (mid[:, 2:, 1:-1] - mid[:, :-2, 1:-1]) * .5
    dt = (a - b)[:, 1:-1, 1:-1]
    energy = (gx * gx + gy * gy + 16).sum((1, 2))
    flow = np.stack([(dt * g).sum((1, 2)) / energy for g in (gx, gy)], axis=1)
    normal = np.arctan2(gy.mean((1, 2)), gx.mean((1, 2)))
    return flow, normal


def select_masters(entries, count=64):
    """Prefer a new film when its five-second take has comparable tone and texture."""
    by_source = {}
    for cost, shot in sorted(entries, key=lambda p: -p[0]):
        by_source.setdefault(shot.source, []).append((cost, shot))
    penalties = dict.fromkeys(by_source, 0)
    selected = []
    for _ in range(count):
        source = min(by_source, key=lambda s: by_source[s][-1][0] + penalties[s])
        _, shot = by_source[source].pop()
        selected.append(shot)
        penalties[source] += 12
        if not by_source[source]:
            del by_source[source]
    return selected


def collect_solids(solids, s, frames, colour, top):
    """Long uncut takes for the interior; check stability throughout five seconds."""
    for first in range(0, len(frames) - TICK[-1] - 1, 60):
        stack = np.stack([master_grid(frames[first + dt]) for dt in TICK[::6]])
        means = stack.mean((-1, -2))
        for white, valid in enumerate((means.max(0) < 72, means.min(0) > 178)):
            valid[np.arange(len(valid))*128 < top] = False
            for y, x in zip(*np.where(valid)):
                pixels = stack[:, y, x].astype(np.float32)
                error = np.mean((pixels - (211 if white else 35)) ** 2)
                # Prefer textured water to nearly black rock and warm sand.
                rgb = colour[first, y*32//3:y*32//3+16, x*32//3:x*32//3+21].mean((0, 1))
                penalty = max(0, (4 if white else 13) - (rgb[2] - rgb[0])) ** 2
                change = np.abs(np.diff(pixels, axis=0)).mean()
                score = error + 2 * penalty + 25 * max(0, 6 - change) ** 2
                shot = Shot(s, first, int(x)*128, int(y)*128, 256, 192)
                solids[white].append((score, shot))


def build_library(gray, colour, data, records):
    """Index base orientations only. Flips and half turns are applied to the queries."""
    rows, patches, futures, colours = [], [], [], []
    solids = [[], []]
    stats = {}
    for s, frames in enumerate(gray):
        top = records[s]["top"]
        sample = frames[::12]
        probe = sample[:, ::2, ::2]
        info = stats[records[s]["id"]] = dict(
            luma_p05_p50_p95=np.percentile(probe, [5, 50, 95]).tolist(),
            luma_histogram_16=np.histogram(probe, 16, (0, 256))[0].tolist(),
            laplacian_variance=float(np.mean([cv2.Laplacian(f, cv2.CV_32F).var() for f in sample])),
            mean_abs_change_3_frames=float(np.abs(frames[3::12].astype(np.int16) - sample[:len(frames[3::12])]).mean()),
            contours=0, dark=0, bright=0)
        counts = list(map(len, solids))
        collect_solids(solids, s, frames, colour[s], top)
        info["dark"], info["bright"] = (len(group)-n for group, n in zip(solids, counts))

        for t in range(int(TICK[5]), len(frames) - int(TICK[HORIZON-1]) + int(TICK[5]), 12):
            for scale in (3, 5, 8, 12):
                h, w = frames.shape[1:]
                scaled = [cv2.resize(f[:h//scale*scale, :w//scale*scale], (w//scale, h//scale),
                                     interpolation=cv2.INTER_AREA) for f in frames[[t, t+2]]]
                for turn, (cw, ch) in enumerate(((16, 12), (12, 16))):
                    views = grid(scaled[0], cw, ch, 5)
                    low, high = views.min((-1, -2)), views.max((-1, -2))
                    valid = (low < 99) & (high > 159) & (high - low > 100)
                    valid[np.arange(len(valid))*5*scale*DIV < top] = False
                    y, x = np.where(valid)
                    if not len(x):
                        continue
                    info["contours"] += len(x)
                    patches.append(np.rot90(views[y, x], turn, (1, 2)))
                    futures.append(np.rot90(grid(scaled[1], cw, ch, 5)[y, x], turn, (1, 2)))
                    px, py = x * 5 * scale, y * 5 * scale
                    colours.append(colour[s][t, (py+ch*scale//2)//3, (px+cw*scale//2)//3])
                    rows.append(np.column_stack(np.broadcast_arrays(s, t, px*DIV, py*DIV,
                                                                     cw*scale*DIV, ch*scale*DIV, turn)))
    if not rows or min(map(len, solids)) < 64:
        raise ValueError("Need contours and at least 64 distinct stable takes of each tone")
    meta = np.concatenate(rows).astype(np.int32)
    previews = np.concatenate(patches)
    ahead = np.concatenate(futures)
    # Bound temporary float arrays even when a new clip has many surf edges.
    flow = np.empty((len(meta), 2), np.float32)
    normal = np.empty(len(meta), np.float32)
    for start in range(0, len(meta), 8192):
        block = slice(start, start+8192)
        flow[block], normal[block] = motion(previews[block], ahead[block])
    np.savez(data / "library_v2.npz", anchor=meta, gray=previews, binary=np.packbits(previews >= THRESHOLD, axis=2),
             source_ids=[r["id"] for r in records], luma_p05_p50_p95=np.percentile(previews, [5, 50, 95], axis=(1, 2)).T,
             available_frames=[records[s]["frames"] - t for s, t in meta[:, :2]],
             centre_rgb=np.concatenate(colours), boundary_radians=normal, flow_per_frame=flow/2,
             luma_change_per_frame=(ahead.mean((1, 2)) - previews.mean((1, 2))) / 2)
    index = faiss.IndexFlatL2(384)
    for start in range(0, len(meta), 8192):
        index.add(descriptor(previews[start:start+8192]))
    # Give each cell a distinct dark and light master take.
    pool = [select_masters(entries) for entries in solids]
    return index, meta, pool, stats


def retrieve(index, meta, targets):
    """Search once for both polarities, sharing results for identical silhouettes."""
    queries, keys = [], []
    for version, cells in enumerate(targets):
        for cell in range(64):
            for start in boundaries(cell)[:-1]:
                window = cells[start:start+10, cell]
                ratios = window.mean((1, 2)) / 255
                if np.all(ratios < .015) or np.all(ratios > .985):
                    continue
                anchor = min(5, len(window)-1)
                queries.append(cv2.resize(window[anchor], (16, 12), interpolation=cv2.INTER_AREA))
                keys.append((version, cell, start))
    if not keys:
        return {}
    unique, inverse = np.unique(np.stack(queries), axis=0, return_inverse=True)
    flips = np.concatenate([unique, unique[:, :, ::-1], unique[:, ::-1, ::-1], unique[:, ::-1]])
    dist, ids = index.search(descriptor(flips), 16)
    dist = dist.reshape(4, len(unique), -1)
    ids = ids.reshape(dist.shape)
    results = []
    for n in range(len(unique)):
        shots = []
        for pos in dist[:, n].ravel().argsort()[:36]:
            transform, rank = divmod(int(pos), 16)
            s, frame, x, y, w, h, turn = meta[ids[transform, n, rank]].tolist()
            shots.append(Shot(s, frame - int(TICK[5]), x, y, w, h,
                              turn + 2 * (transform // 2), bool(transform % 2)))
        results.append(shots)
    return {k: results[i] for k, i in zip(keys, inverse.ravel())}


# Native sensor axes, in fractions of the respective crop dimensions per tick.
# The only time-varying camera parameter is translation; acceleration is zero.
VELOCITIES = np.array([(0, 0)] + [(i*k, j*k) for k in (.032, .064)
                      for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j])


def shortlist(frames, shots, target, durations, records):
    """Score constant-velocity paths pivoting about the retrieved frame at age 5."""
    velocities = VELOCITIES
    times = [t for t in LOOK if t < len(target)]
    queries = [cv2.resize(target[t], (16, 12), interpolation=cv2.INTER_AREA) for t in times]
    costs = np.empty((len(shots), len(velocities), len(times)))
    for i, shot in enumerate(shots):
        stream = frames[shot.source]
        scale = shot.width // (12 if shot.turn % 2 else 16) // DIV
        w, h = shot.width // DIV // scale, shot.height // DIV // scale
        origin = np.array((shot.x, shot.y)) / (scale * DIV)
        xy = origin + velocities[:, None] * [w, h] * (np.array(times)[:, None] - 5)
        for j, age in enumerate(times):
            frame = stream[shot.first + TICK[age]]
            rows, cols = np.array(frame.shape) // scale
            image = cv2.resize(frame[:rows*scale, :cols*scale], (cols, rows), interpolation=cv2.INTER_AREA)
            x, y = np.rint(xy[:, j]).astype(int).T
            patches = grid(image, w, h, 1)[np.clip(y, 0, rows-h), np.clip(x, 0, cols-w)]
            oriented = np.rot90(patches, shot.turn, (1, 2))
            if shot.mirror:
                oriented = oriented[:, :, ::-1]
            q = queries[j].astype(np.float32) / 255
            diff = (oriented - (35 + q*176)) / 176
            mismatch = (oriented >= THRESHOLD) != (q >= .5)
            costs[i, :, j] = (diff*diff + .5*mismatch).mean((1, 2))
            costs[i, (x < 0) | (y < 0) | (x+w > cols) | (y+h > rows), j] = np.inf
    result = {}
    for length in durations:
        if length > len(target):
            break
        rank = costs[:, :, np.array(times) < length].mean(2) + .9 * (velocities**2).sum(1)
        # Include the best stationary proposals even if moving cameras dominate.
        trials = [(i, 0) for i in rank[:, 0].argsort()[:10]]
        trials.extend(zip(*np.unravel_index(rank.ravel().argsort()[:10], rank.shape)))
        for i, j in trials:
            shot = shots[i]
            dx, dy = (velocities[j] * [shot.width, shot.height]).tolist()
            path = replace(shot, x=round(shot.x-5*dx), y=round(shot.y-5*dy), dx=dx, dy=dy)
            if path in result and result[path] >= length:
                continue
            end, x, y = path.at(length-1)
            n, h, w = frames[shot.source].shape
            if (end < n and min(x, path.x) >= 0 and min(y, path.y) >= records[shot.source]["top"] and
                    max(x, path.x)+path.width <= w*DIV and max(y, path.y)+path.height <= h*DIV):
                result[path] = length
    return result


def features(images):
    flow, normal = motion(images, np.concatenate([images[1:], images[-1:]]))
    return flow, normal, images.astype(np.float32).mean((1, 2))


def evaluate(shot, frames, colour, length):
    stream = frames[shot.source]
    pixels = np.stack([shot.extract(stream[shot.first + TICK[a]], a, DIV, (32, 24)) for a in range(length)])
    flow, normal, tone = features(pixels)
    f, x, y = shot.at(length//2)
    rgb = colour[shot.source][f, y//12:(y+shot.height)//12, x//12:(x+shot.width)//12].mean((0, 1))
    context = np.column_stack([flow, np.broadcast_to((rgb - rgb.mean()) / 25, (length, 3))])
    return pixels, normal, tone, context


def frame_cost(view, target, neighbours):
    pixels, normal, tone, context = view
    ref, flow, angle, mean = target
    error = ((pixels.astype(np.float32) - 35) / 176 - ref/255.)**2
    mismatch = (pixels >= THRESHOLD) != (ref >= 128)
    cost = (error + .55*mismatch).mean((1, 2))
    # Compare oriented edges only where the reference actually has one.
    edge = ref.std((1, 2)) / 128
    cost += edge * (.014 * (1 - np.cos(angle - normal))
                    + .025 * np.minimum(2, np.linalg.norm(flow - context[:, :2], axis=1)))
    cost[:-1] += .18 * np.abs(np.diff(mean)/255 - np.diff(tone)/176)
    for neighbour in neighbours:
        cost += .004 * np.minimum(3, np.linalg.norm(context - neighbour, axis=1))
    return cost


@dataclass
class Segment:
    shot: Shot
    length: int
    cost: float
    context: np.ndarray


def best_path(options):
    """DAG shortest path; a cut must change footage, never jump within a shot."""
    # Only the two best suffixes starting on *different* sources can be needed.
    suffix = {COUNT: [(0., [])]}
    for start in sorted(options, reverse=True):
        best = {}
        for segment in options[start]:
            source = segment.shot.source
            for score, tail in suffix[start + segment.length]:
                if tail and tail[0].shot.source == source:
                    continue
                # Discount neither end of a short shot. Even a cheap replacement
                # should not interrupt a good take for just a few frames.
                total = segment.cost + score + (.94 if tail else 0) + .07 * max(0, 15-segment.length)
                if source not in best or total < best[source][0]:
                    best[source] = (total, [segment, *tail])
                break
        suffix[start] = sorted(best.values(), key=lambda pair: pair[0])[:2]
    return suffix[0][0][1]


def footprint(shot, age):
    return (shot.source, *shot.at(age), shot.width, shot.height)


def match(cells, version, frames, colour, pool, hits, records, baseline=False):
    """Build a timeline, including the fixed baseline using the same shortlist."""
    modes = ("fixed", "moving") if baseline else ("moving",)
    contexts = {mode: np.zeros((64, COUNT, 5)) for mode in modes}
    occupied = {mode: [set() for _ in range(COUNT)] for mode in modes}
    plans = {mode: [] for mode in modes}
    for cell in range(64):
        target = cells[:, cell]
        reference = (target, *features(target))
        neighbours = ([cell-1] if cell % 8 else []) + ([cell-8] if cell >= 8 else [])
        options = {mode: {} for mode in modes}
        masters = [group[(cell*29) % 64] for group in pool]
        boundaries_for_cell = boundaries(cell)
        for i, start in enumerate(boundaries_for_cell[:-1]):
            durations = [end - start for end in boundaries_for_cell[i+1:] if end-start >= MIN_SHOT]
            # Restart the native cadence at the cut. At 24000/1001 fps the
            # rounded tick of a sum can differ from the sum of rounded ticks.
            tracks = {replace(s, first=s.first + int(TICK[start])): COUNT-start for s in masters}
            candidates = hits.get((version, cell, start))
            if candidates:
                tracks.update(shortlist(frames, candidates, target[start:start+HORIZON], durations, records))
            views = {s: evaluate(s, frames, colour, n) for s, n in tracks.items()}
            for mode in modes:
                choices = options[mode][start] = []
                for shot, view in views.items():
                    pan = shot.dx != 0 or shot.dy != 0
                    if mode == "fixed" and pan:
                        continue
                    n = len(view[0])
                    region = slice(start, start+n)
                    costs = frame_cost(view, tuple(v[region] for v in reference),
                                       [contexts[mode][i, region] for i in neighbours])
                    cumulative = (costs + (.006 if pan else 0)).cumsum()
                    for age in range(n):
                        if footprint(shot, age) in occupied[mode][start+age]:
                            n = age
                            break
                    for duration in durations:
                        if duration > n:
                            break
                        choices.append(Segment(shot, duration, float(cumulative[duration-1]), view[-1][:duration]))
        for mode in modes:
            path = best_path(options[mode])
            contexts[mode][cell] = np.concatenate([segment.context for segment in path])
            plans[mode].append(path)
            t = 0
            for segment in path:
                for age in range(segment.length):
                    occupied[mode][t].add(footprint(segment.shot, age))
                    t += 1
    return plans
