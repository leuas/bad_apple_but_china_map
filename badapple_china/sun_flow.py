"""V4 image-plane motion. Vectors are (right, down, confidence) per frame."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter


_RADIUS = 7  # original Bad Apple pixels
_OFFSETS = np.arange(-_RADIUS, _RADIUS + 1, dtype=np.float32)


def _scene_cut(a, b):
    # At 1/8 scale, a one-cell tolerance absorbs ordinary contour displacement.
    a, b = (im.resize((80, 60), Image.Resampling.BOX).point(
        [0] * 128 + [255] * 128) for im in (a, b))
    aa, bb = np.asarray(a), np.asarray(b)
    changed = np.mean(aa != bb)
    if changed < .10:
        return False
    lo = np.asarray(a.filter(ImageFilter.MinFilter(3)))
    hi = np.asarray(a.filter(ImageFilter.MaxFilter(3)))
    unexplained = np.mean((bb < lo) | (bb > hi))
    return unexplained > .22 or (changed > .24 and unexplained > .45 * changed)


def _sample(image, x, y):
    ix, iy = x.astype(np.intp), y.astype(np.intp)
    u, v = x - ix, y - iy
    return ((1 - v) * ((1 - u) * image[iy, ix] + u * image[iy, ix + 1])
            + v * ((1 - u) * image[iy + 1, ix] + u * image[iy + 1, ix + 1]))


def _crossing(profile):
    """Subpixel dark-to-light crossing, unique on its normal scanline."""
    p, q = profile[:, :-1], profile[:, 1:]
    cross = (p >= 127.5) != (q >= 127.5)
    row = np.arange(len(profile))
    i = cross.argmax(axis=1)
    dark, light = p[row, i], q[row, i]
    pos = _OFFSETS[i] + (127.5 - dark) / np.maximum(light - dark, 1)
    valid = (cross.sum(axis=1) == 1) & (light - dark >= 30)
    return pos, valid


def _contour_pair(first, second):
    if _scene_cut(first, second):
        return None
    a, b = (np.asarray(im, dtype=np.float32) for im in (first, second))
    mask = a >= 127.5
    yx, xx = np.nonzero(mask[:, :-1] != mask[:, 1:])
    yy, xy = np.nonzero(mask[:-1, :] != mask[1:, :])
    # Edge midpoints, with one sample per dominant gradient axis.
    x = np.r_[xx + .5, xy].astype(np.float32)
    y = np.r_[yx, yy + .5].astype(np.float32)
    h, w = a.shape
    interior = ((x >= _RADIUS) & (x < w - _RADIUS - 1)
                & (y >= _RADIUS) & (y < h - _RADIUS - 1))
    axis_x = (np.arange(len(x)) < len(xx))[interior]
    x, y = x[interior], y[interior]
    smooth = np.asarray(first.filter(ImageFilter.GaussianBlur(1.4)), dtype=np.float32)
    gx = _sample(smooth, x + 1, y) - _sample(smooth, x - 1, y)
    gy = _sample(smooth, x, y + 1) - _sample(smooth, x, y - 1)
    magnitude = np.hypot(gx, gy)
    keep = (magnitude >= 24) & ((abs(gx) >= abs(gy)) == axis_x)
    x, y, gx, gy, magnitude = (v[keep] for v in (x, y, gx, gy, magnitude))
    nx, ny = gx / magnitude, gy / magnitude
    sx = x[:, None] + nx[:, None] * _OFFSETS
    sy = y[:, None] + ny[:, None] * _OFFSETS
    p, good_a = _crossing(_sample(a, sx, sy))
    q, good_b = _crossing(_sample(b, sx, sy))
    good = good_a & good_b & (abs(p) <= 1) & (abs(q - p) <= _RADIUS - 1)
    # Keep rejected points in the index to measure local match support.
    order = y.argsort()
    return x[order], y[order], (2 * (q - p)[:, None] * np.stack(
        (nx, ny), axis=1))[order], good[order]


def target_flow(frames):
    """Return flow(t, (left, top, right, bottom)) for a 1280x960 layout.

    The result describes t -> t+1, in output pixels. Pair data is computed on
    demand and only the two most recently used pairs are retained. Unmatched,
    flat and cut regions return three zeros; a stable edge can have nonzero
    confidence with zero velocity.
    """
    @lru_cache(maxsize=2)
    def pair(time):
        return _contour_pair(frames[time], frames[time + 1])

    def flow(time, box):
        zero = np.zeros(3, dtype=np.float32)
        if not 0 <= time < len(frames) - 1:
            return zero
        left, top, right, bottom = (v / 2 for v in box)
        if left >= right or top >= bottom:
            return zero
        data = pair(time)
        if data is None:
            return zero
        x, y, vectors, valid = data
        a, b = y.searchsorted([top, bottom])
        inside = (x[a:b] >= left) & (x[a:b] < right)
        n = np.count_nonzero(inside)
        selected = vectors[a:b][inside & valid[a:b]]
        if len(selected) < max(3, .5 * n):
            return zero
        center = np.median(selected, axis=0)
        agree = np.linalg.norm(selected - center, axis=1) <= 1 + .4 * np.linalg.norm(center)
        if agree.sum() < max(3, .6 * len(selected)):
            return zero
        vx, vy = selected[agree].mean(axis=0)
        return np.array([vx, vy, agree.mean() * len(selected) / n
                         * min(1, agree.sum() / 8)], dtype=np.float32)

    return flow


def _lk(gx, gy, dt):
    """Symmetric Lucas–Kanade over the last two axes."""
    axes = (-2, -1)
    xx, xy, yy = ((gx * gx).mean(axes), (gx * gy).mean(axes), (gy * gy).mean(axes))
    xt, yt = (-(gx * dt).mean(axes), -(gy * dt).mean(axes))
    det = np.maximum(xx * yy - xy * xy, 0)
    trace = xx + yy
    denom = np.maximum(det, 1e-7)
    u, v = (yy * xt - xy * yt) / denom, (xx * yt - xy * xt) / denom
    conditioning = np.clip(12 * det / np.maximum(trace * trace, 1e-7), 0, 1)
    return np.stack((u, v), axis=-1), conditioning


def _solar_gradients(views):
    f = views.astype(np.float32)
    # Symmetric box smoothing suppresses isolated shimmer and preserves mirror
    # equivariance. Normalize each frame after smoothing to remove gain/offset.
    f = .25 * (f[..., :-1, :-1] + f[..., 1:, 1:]
               + f[..., 1:, :-1] + f[..., :-1, 1:])
    f -= f.mean(axis=(-2, -1), keepdims=True)
    contrast = np.sqrt((f * f).mean(axis=(-2, -1), keepdims=True))
    f /= np.maximum(contrast, 2)
    mid = .5 * (f[:, 1:] + f[:, :-1])
    gx = .5 * (mid[..., 1:-1, 2:] - mid[..., 1:-1, :-2])
    gy = .5 * (mid[..., 2:, 1:-1] - mid[..., :-2, 1:-1])
    dt = f[:, 1:, 1:-1, 1:-1] - f[:, :-1, 1:-1, 1:-1]
    return gx, gy, dt, contrast[:, :, 0, 0].min(axis=1)


def _solar_fit(gx, gy, dt):
    v, _ = _lk(gx, gy, dt)
    residual = dt + gx * v[..., 0, None, None] + gy * v[..., 1, None, None]
    # One robust refinement: large photometric outliers contribute less to
    # the solve, but still contribute to the confidence check.
    weight = 1 / np.maximum(1, abs(residual) / .25)
    v, condition = _lk(gx * weight, gy * weight, dt * weight)
    residual = dt + gx * v[..., 0, None, None] + gy * v[..., 1, None, None]
    error = abs(residual).mean(axis=(-2, -1))
    return v, condition * np.clip(1 - error / .32, 0, 1)


def solar_flow(views, widths, *, details=False):
    """Estimate motion of already transformed (N,3,12,16) uint8 views.

    Returns float32 (N,3) in output pixels per input solar-frame interval,
    using a 4:3 cell and widths of shape (N,). With details=True return
    (flow, diagnostics); see _solar_details for keys. No motion is inferred
    from temporal luminance alone.
    """
    views, widths = np.asarray(views), np.asarray(widths, dtype=np.float32)
    if views.ndim != 4 or views.shape[1:] != (3, 12, 16) or widths.shape != (len(views),):
        raise ValueError("expected views (N,3,12,16) and widths (N,)")
    gx, gy, dt, contrast = _solar_gradients(views)
    v, fit = _solar_fit(gx, gy, dt)
    speed = np.linalg.norm(v, axis=-1)
    delta = np.linalg.norm(v[:, 0] - v[:, 1], axis=-1)
    coherence = np.clip(1 - delta / (.35 + .75 * speed.mean(axis=1)), 0, 1)
    texture = np.clip((contrast - 2) / 4, 0, 1)
    confidence = fit.min(axis=1) * coherence * texture
    confidence[(speed.max(axis=1) > 1.5) | (confidence < .12)] = 0
    mean = v.mean(axis=1)
    mean[np.linalg.norm(mean, axis=1) < .04] = 0
    scale = widths / 16
    flow = np.column_stack((np.where(confidence[:, None] > 0,
                                     mean * scale[:, None], 0), confidence))
    if not details:
        return flow
    return flow, _solar_details(gx, gy, dt, scale, coherence, texture)


def _solar_details(gx, gy, dt, scale, coherence, texture):
    """Four local samples (TL, TR, BL, BR); eight direction bins from +x.

    Local speeds are in output pixels/frame. The histogram sums to one for
    patches with supported motion and zero otherwise. Divergence is frame⁻¹,
    with a separate confidence (zero means it couldn't be estimated).
    """
    regions = [(slice(y, y + 4), slice(x, x + 6)) for y in (0, 5) for x in (0, 7)]
    local = [np.stack([g[..., y, x] for y, x in regions], axis=2) for g in (gx, gy, dt)]
    uv, fit = _solar_fit(*local)
    consistency = np.linalg.norm(uv[:, 0] - uv[:, 1], axis=-1)
    speed = np.linalg.norm(uv, axis=-1)
    weights = (fit.min(axis=1) * texture[:, None]
               * np.clip(1 - consistency / (.4 + speed.mean(axis=1)), 0, 1))
    weights[(speed.max(axis=1) > 1.5) | (weights < .15)] = 0
    uv = uv.mean(axis=1)
    uv[weights == 0] = 0
    speed = np.linalg.norm(uv, axis=-1)
    angle = np.arctan2(uv[..., 1], uv[..., 0])
    index = np.floor(angle * (4 / np.pi) + .5).astype(np.intp) % 8
    hist = ((index[..., None] == np.arange(8))
            * (weights * (speed >= .04))[..., None]).sum(axis=1)
    hist /= np.maximum(hist.sum(axis=1, keepdims=True), 1e-7)
    div_conf = weights.min(axis=1)
    u, v = uv[..., 0], uv[..., 1]
    div = ((u[:, 1] + u[:, 3] - u[:, 0] - u[:, 2]) / 14
           + (v[:, 2] + v[:, 3] - v[:, 0] - v[:, 1]) / 10)
    return dict(coherence=coherence, local_speeds=speed * scale[:, None],
                local_confidence=weights, direction_histogram=hist,
                divergence=np.where(div_conf > 0, div, 0), divergence_confidence=div_conf)


def direction_loss(target, sources):
    """Vectorized lower-is-better cost, neutral when target confidence is zero.

    Low-confidence sources interpolate toward an unknown-motion penalty,
    not the cost of a genuinely stationary source.
    """
    target, sources = np.asarray(target), np.asarray(sources)
    t, s = np.linalg.norm(target[:2]), np.linalg.norm(sources[:, :2], axis=1)
    cos = (sources[:, :2] * target[:2]).sum(axis=1) / np.maximum(t * s, 1e-7)
    # Suppress unstable angles below a fraction of an output pixel per frame.
    angular = .65 * (1 - np.clip(cos, -1, 1)) * np.clip(2 * np.minimum(t, s), 0, 1)
    speed = abs(t - s) / (.5 + np.maximum(t, s))
    known = np.clip(sources[:, 2], 0, 1)
    return np.clip(target[2], 0, 1) * (known * (angular + speed) + (1 - known))
