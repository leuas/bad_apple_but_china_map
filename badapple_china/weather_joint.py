"""V4: choose an entire camera trajectory per cell, never edit its pixels."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .weather_ahi import SIDE
from .weather_flow import local_flow
from .weather_match import GRID, H, LEVELS, THRESHOLD, W, Shot, inside, matrix, previews
from .weather_pacific import LIMITS, camera_limits, limit_camera


def exposure_cost(luma, ids, poses):
    """Inspect every distinct scan of a white field, including both ends of the shot."""
    means = np.stack([previews(luma[j], poses).mean((1, 2)) for j in np.unique(ids)])
    quarter = max(1, len(means)//4)
    drop = means[:quarter].mean(0) - means[-quarter:].mean(0)
    floor = means.min(0)
    cost = ((means.std(0) + np.maximum(210-floor, 0)) / 180)**2
    cost[(drop > 24) | (floor < 180)] = np.inf
    return cost


def detail_masks(target, scale=1):
    """Whole-frame edge band and narrow features of either polarity, before splitting."""
    binary = (target < THRESHOLD).astype(np.uint8)
    edge = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, np.ones((2*scale+1,)*2, np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6*scale+1,)*2)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return edge, closing - opening


def component_weights(gray):
    """Protect small components and narrow appendages, regardless of figure polarity."""
    weight = np.ones(gray.shape, np.float32)
    dark = gray < THRESHOLD
    for mask in (dark, ~dark):
        binary = mask.astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        areas = stats[:, cv2.CC_STAT_AREA]
        # Ignore isolated compression specks. Large backgrounds have no area bonus.
        small = np.clip(np.sqrt(.12*gray.size / np.maximum(areas, 1))-1, 0, 1.5)
        valid = mask & (areas[labels] >= 8)
        # A local inscribed radius, rather than distance to the contour alone:
        # otherwise every edge of a large uniform field would count as thin.
        radius = cv2.dilate(cv2.distanceTransform(binary, cv2.DIST_L2, 5), np.ones((11, 11), np.uint8))
        narrow = np.clip((6-radius)/5, 0, 1)
        weight[valid] += (.65*small[labels[valid]] + .75*narrow[valid])
    return weight


def joint_targets(source, *, adaptive=False, flips=()):
    targets = []
    for rgb in source:
        gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (GRID*40, GRID*30),
                          interpolation=cv2.INTER_AREA)
        edge, thin = detail_masks(gray)
        weights = 1 + 3*edge + 6*thin
        if adaptive:
            weights = weights * component_weights(gray)
        targets.append(np.stack([gray, weights]))
    targets = np.stack(targets).reshape(len(source), 2, GRID, 30, GRID, 40).transpose(
        0, 2, 4, 1, 3, 5).reshape(len(source), GRID**2, 2, 30, 40)
    for frame in flips:
        targets[frame-1:frame+1, :, 1] *= 3
    return targets


# Sample the first/last *visible* pixels either side of the two-pixel gutter.
_Y, _X = np.indices((30, 40))*4 + 1.5
_Y[0], _Y[-1] = 1, H-2
_X[:, 0], _X[:, -1] = 1, W-2
_POINTS = np.stack([_X.ravel(), _Y.ravel(), np.ones(_X.size)])


def _views(frame, poses):
    points = matrix(poses) @ _POINTS
    return cv2.remap(frame, points[:, 0].astype(np.float32), points[:, 1].astype(np.float32),
                     cv2.INTER_LINEAR).reshape(-1, 30, 40)


def _sides(values):
    return values[..., :, 0], values[..., :, -1], values[..., 0, :], values[..., -1, :]


def seam_cost(left, right, goal_left, goal_right):
    """Penalize false breaks, not a genuine silhouette crossing along the seam."""
    def jump(a, b):
        return (a >= THRESHOLD).astype(np.int8) - (b >= THRESHOLD).astype(np.int8)

    wrong = np.abs(jump(left, right) - jump(goal_left, goal_right))
    residual = (left.astype(np.float32) - right) - (goal_left.astype(np.float32) - goal_right)
    return (wrong + .3*np.abs(residual)/255).mean(-1)


@dataclass
class Options:
    shot: Shot
    paths: np.ndarray
    scores: np.ndarray
    sides: tuple


def _options(shot, frames, path, target, *, adaptive=False):
    # A constant offset/roll over a full shot preserves its acceleration and mirror.
    mid = (len(path)-1)//2
    delta = [(0, 0, 0, 0, 0)]
    if np.any(target[:, 1] > 1) and .008 < (shot.goal >= THRESHOLD).mean() < .992:
        delta = [(x, y, 0, a, 0) for x in (0, -5, 5, -10, 10) for y in (0, -5, 5, -10, 10)
                 for a in (0, -5, 5)]
    paths = path[None] + np.array(delta)[:, None, :] * [path[mid, 2], path[mid, 2], 1, 1, 1]
    paths = paths[inside(paths, SIDE).all(1)]
    values = np.stack([_views(image, paths[:, t]) for t, image in enumerate(frames)], axis=1)
    goal, weights = target[:, 0], target[:, 1]
    error = (values >= THRESHOLD) != (goal >= THRESHOLD)
    tone = (values.astype(np.float32) - (LEVELS[0] + goal * ((LEVELS[1]-LEVELS[0])/255))) / 255
    scores = ((.6 * error + tone**2)*weights).sum((1, 2, 3)) / weights.sum() * len(frames)
    if adaptive and len(paths) > 1:
        scores += motion_error(values, goal) * len(frames)
    return Options(shot, paths, scores, tuple(a.copy() for a in _sides(values)))


def motion_error(values, goal):
    """Compare signed evolution of cloud boundaries over a whole candidate shot."""
    # values: candidates × time × height × width. No flow is applied to source pixels.
    span = max(1, len(goal)//2)
    change = (goal[span:].astype(np.float32)-goal[:-span])/255
    observed = (values[:, span:].astype(np.float32)-values[:, :-span])/255
    return .22 * np.mean((observed-change)**2, axis=(1, 2, 3))


def neighbors(cell):
    row, col = divmod(cell, GRID)
    for side, valid, step in ((0, col > 0, -1), (1, col < GRID-1, 1),
                              (2, row > 0, -GRID), (3, row < GRID-1, GRID)):
        if valid:
            yield side, cell+step


def _coordinate_descent(options, targets, plan, *, borders=None):
    # Neighbour shots need not share cut times. Store borders by output time so
    # every candidate pays for exactly the frames on which a neighbour is visible.
    goal = _sides(targets[:, :, 0])
    if borders is None:
        borders = [np.empty_like(a) for a in goal]
    selected = np.zeros(len(options), int)

    def choose(i, k):
        item = options[i]
        s = item.shot
        selected[i] = k
        plan[s.start:s.stop, s.cell] = item.paths[k]
        for dest, side in zip(borders, item.sides):
            dest[s.start:s.stop, s.cell] = side[k]

    for i, item in enumerate(options):
        choose(i, item.scores.argmin())
    for sweep in range(5):
        changed = False
        for i in range(len(options)) if sweep % 2 == 0 else reversed(range(len(options))):
            item = options[i]
            if len(item.paths) == 1:
                continue
            s = item.shot
            sl = slice(s.start, s.stop)
            scores = item.scores.copy()
            for side, other in neighbors(s.cell):
                opposite = side ^ 1
                cost = seam_cost(item.sides[side], borders[opposite][sl, other],
                                 goal[side][sl, s.cell], goal[opposite][sl, other])
                scores += .10 * cost.sum(1)
            if scores.min() < scores[selected[i]] - 1e-8:
                choose(i, scores.argmin())
                changed = True
        if not changed:
            break


def optimize_grid(targets, shots, luma, scans, plans, budgets, *, adaptive=False, moving_only=False,
                  borders=None):
    for mode, plan in enumerate(plans):
        options = []
        for s in shots:
            sl = slice(s.start, s.stop)
            ids = scans[sl, s.cell]
            frames = [luma[j] for j in ids]
            options.append(_options(s, frames, plan[sl, s.cell], targets[sl, s.cell], adaptive=adaptive))
        _coordinate_descent(options, targets, plan, borders=borders)
        if not moving_only and mode == 0:
            continue
        for s in shots:
            sl = slice(s.start, s.stop)
            path = plan[sl, s.cell]
            if not budgets[s.start, s.cell]:
                continue
            # The chosen mid-shot window has moved: remeasure its weather, not
            # the old window's, before accepting the camera.
            ids = scans[sl, s.cell]
            flow = local_flow([luma[j] for j in ids], ids, path[s.middle-s.start])
            budget = min(1.35, .75*flow)
            budgets[sl, s.cell] = budget
            path[:] = limit_camera(path[None], budget)[0]
            if np.any(camera_limits(path) > LIMITS + 1e-8):
                raise ValueError("Joint camera exceeds velocity or acceleration bounds")


def _seam_pairs(image):
    """Visible pixels immediately across the 112 shared sides; omit grid intersections."""
    tiles = image.reshape(GRID, H, GRID, W).swapaxes(1, 2)
    return (np.concatenate([tiles[:, :-1, 1:-1, -2].ravel(), tiles[:-1, :, -2, 1:-1].ravel()]),
            np.concatenate([tiles[:, 1:, 1:-1, 1].ravel(), tiles[1:, :, 1, 1:-1].ravel()]))


def diagnostics_frame(rgb, panels):
    """Compare decoded canvases at full resolution, independently of the search loss."""
    target = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (GRID*W, GRID*H))
    edge, thin = detail_masks(target, scale=4)
    interior = np.ones_like(target, bool)
    interior[::H] = interior[H-1::H] = False
    interior[:, ::W] = interior[:, W-1::W] = False
    white = (target > 245) & interior
    a, b = _seam_pairs(target < THRESHOLD)
    e, f = _seam_pairs(edge)
    same = a == b
    at_edge = same & ((e | f) != 0)
    details = interior & (thin != 0)
    result = []
    for panel in panels:
        luma = np.asarray(panel.convert("L"))
        dark = luma < THRESHOLD
        left, right = _seam_pairs(dark)
        broken = left != right
        error = dark != (target < THRESHOLD)
        result.append(dict(white=float(luma[white].mean()) if white.any() else None,
                           details=[int(error[details].sum()), int(details.sum())],
                           breaks=[int(broken[same].sum()), int(same.sum())],
                           contour_breaks=[int(broken[at_edge].sum()), int(at_edge.sum())]))
    return result


def summarize_diagnostics(frames):
    report = {}
    for name, rows in zip(("v3", "v4"), zip(*frames)):
        white = [r["white"] for r in rows if r["white"] is not None]
        stats = dict(white_first_15=float(np.mean(white[:15])) if white else None,
                     white_last_15=float(np.mean(white[-15:])) if white else None)
        for key in ("details", "breaks", "contour_breaks"):
            errors, total = np.sum([r[key] for r in rows], axis=0)
            stats[f"{key}_pct"] = float(errors*100/total) if total else None
        report[name] = dict(**stats, frames=rows)
    return report
