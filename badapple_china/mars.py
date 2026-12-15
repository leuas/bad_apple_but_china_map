"""8x8 colour mosaic from the USGS Viking MDIM 2.1 equirectangular map."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .features import BRIGHT, DARK, EDGE, FINE_ANGLES, FINE_EXT, FINE_PATCH, apply_d4
from .geo import haversine_km
from .matcher import DescriptorIndex, TemporalMatcher
from .render import (
    GRID_ORIGIN, GRID_PIXELS, HEIGHT, WHITE, WIDTH, _blocks_to_image, _font, _queries, video_pipes,
)

VIKING_URL = (
    "https://astrogeology.usgs.gov/ckan/dataset/7131d503-cdc9-45a5-8f83-5126c0fd397e/"
    "resource/5ea881c6-01b3-41fa-a7af-42d2131b54f1/download/mars_viking_mdim21_clrmosaic_1km.jpg"
)
VIKING_SHA256 = "fdfcd335559c3dc67052b7e8a9565d850e336ac0d1f3ea7f5eb7826ffb44ecb2"
GRID = 8
SIDE = GRID_PIXELS // GRID
FINE_SCALE = SIDE // FINE_PATCH
CROP_LIMIT = 100_000  # distinct map windows, before rotations/reflections
SOLIDS_PER_CLASS = 384
TARGET = (60.0, 150.0)
THRESHOLD = sum(TARGET) / 2
MARS_RADIUS_KM = 3389.5
PREVIEW = Path("output/prototype_authentic_900_1050.mp4")
ACCENT = (255, 121, 78)
LABEL = (193, 177, 165)


def load_viking(data_dir: Path) -> Image.Image:
    path = data_dir / "viking.jpg"
    data_dir.mkdir(parents=True, exist_ok=True)
    cached = path.exists()
    candidate = path if cached else path.with_suffix(".part")
    if not cached:
        subprocess.run(["curl", "-fLsS", "--retry", "2", "-o", str(candidate), VIKING_URL], check=True)
    with candidate.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != VIKING_SHA256:
            raise ValueError(f"Unexpected USGS mosaic checksum: {candidate}")
    if not cached:
        candidate.replace(path)
    # Only this exact, verified 21339 x 10670 JPEG exceeds Pillow's default safety limit.
    limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = 21339 * 10670
        image = Image.open(path)
    finally:
        Image.MAX_IMAGE_PIXELS = limit
    image.load()
    return image


def coordinates(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Crop centres, east-positive degrees, using the USGS .jpg.aux.xml geotransform (km)."""
    return np.degrees(np.column_stack((x + SIDE / 2 - 10670, 5335 - y - SIDE / 2)) / 3396.19)


def _window(image: Image.Image, cx: float, cy: float, side: int, angle: float) -> Image.Image:
    """Rotate about a map point, sampling surrounding terrain rather than padding a crop."""
    if angle == 0:
        return image.crop((cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    affine = (c, -s, cx - (c - s) * side / 2, s, c, cy - (s + c) * side / 2)
    return image.transform((side, side), Image.Transform.AFFINE, affine, Image.Resampling.BICUBIC)


class MarsIndex(DescriptorIndex):
    """Generate fine rotations only for shortlisted positions, not all 99k edge crops."""

    def __init__(self, image: Image.Image, xy: np.ndarray, views: np.ndarray, kinds: np.ndarray):
        super().__init__(views, kinds, np.arange(len(xy)), THRESHOLD)
        gray = image.convert("L").reduce(FINE_SCALE)
        centres = (xy + SIDE // 2) // FINE_SCALE
        # Circumscribe the padded window at every angle, allowing two pixels for bicubic taps.
        margin = math.ceil(FINE_EXT / math.sqrt(2)) + 2
        self.safe = ((centres >= margin) & (centres <= np.array(gray.size) - margin)).all(axis=1)

        @lru_cache(maxsize=4096)
        def rotations(base: int) -> np.ndarray:
            cx, cy = centres[base]
            return np.stack([np.asarray(_window(gray, cx, cy, FINE_EXT, a)) for a in FINE_ANGLES])

        self.rotations = rotations

    def fine_windows(self, descriptors: np.ndarray, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        bases = self.base_of[descriptors]
        safe = self.safe[bases]
        if not safe.any():
            return None  # at the map boundary, fall back to the original unrotated shortlist
        valid = np.broadcast_to(safe[:, None], (len(bases), len(slots)))
        raw = np.zeros((*valid.shape, FINE_EXT, FINE_EXT), dtype=np.uint8)
        for row in np.flatnonzero(safe):
            raw[row] = self.rotations(int(bases[row]))[slots]
        return raw, valid


def build_index(image: Image.Image, crop_limit: int = CROP_LIMIT) -> tuple[DescriptorIndex, np.ndarray]:
    """Scan overlapping native 128 px squares once; keep RGB only in the source map."""
    if crop_limit < 2 * SOLIDS_PER_CLASS + GRID**2:
        raise ValueError("Crop limit must leave room for a full frame of edges after solids")
    scale = SIDE // 16
    gray = np.asarray(image.convert("L").reduce(scale))
    # Exclude incomplete reduction blocks and the badly stretched polar tips.
    gray = gray[: image.height // scale, : image.width // scale]
    windows = np.lib.stride_tricks.sliding_window_view(gray, (16, 16))[::2, ::2]
    scores, positions, kinds = [], [], []
    for row, strip in enumerate(windows):
        y = row * 2 * scale
        if abs(5335 - y - SIDE / 2) > 4750:
            continue
        pixels = strip.reshape(-1, 256).astype(np.float32)
        means, std = pixels.mean(axis=1), pixels.std(axis=1)
        # Prefer textured solids and edges with two distinct tones near our target levels.
        textured = (std >= 5) & (std <= 15)
        dark = textured & (means < 72)
        bright = textured & (np.abs(means - TARGET[1]) < 15)
        edge = (std > 20) & (np.abs(means - THRESHOLD) < 44)
        selected = np.flatnonzero(dark | bright | edge)
        values = pixels[selected]
        error = np.minimum((values - TARGET[0]) ** 2, (values - TARGET[1]) ** 2)
        scores.append(error.mean(axis=1))
        positions.append(np.column_stack((selected * 2 * scale, np.full(len(selected), y))))
        kinds.append(np.where(edge[selected], EDGE, np.where(dark[selected], DARK, BRIGHT)))
    score, xy, kind = map(np.concatenate, (scores, positions, kinds))
    keep = []
    # Preserve the clean solid pools and spend the remaining budget on contour diversity.
    for code in (DARK, BRIGHT, EDGE):
        ids = np.flatnonzero(kind == code)
        ids = ids[np.argsort(score[ids])]
        count = crop_limit - len(keep)
        if code != EDGE:
            # Don't fill solid fields with near-identical 16 px shifts of one crater.
            _, first = np.unique(xy[ids] // (SIDE // 2), axis=0, return_index=True)
            ids = ids[np.sort(first)]
            count = SOLIDS_PER_CLASS
        if len(ids) < GRID**2:
            raise ValueError(f"Insufficient Viking windows for class {code}: {len(ids)}")
        keep.extend(ids[:count])
    xy = xy[keep]
    cols, rows = (xy // (2 * scale)).T
    views = windows[rows, cols]
    return MarsIndex(image, xy, views, kind[keep]), xy


def shifted_origins(xy: np.ndarray, angles: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Map the matcher's pre-D4 shifts from rotated patch axes back into map pixels."""
    radians = np.radians(angles.astype(np.float64))
    c, s = np.cos(radians), np.sin(radians)
    dx, dy = shifts.T * FINE_SCALE
    return xy + np.column_stack((c * dx - s * dy, s * dx + c * dy))


def tile(image: Image.Image, x: float, y: float, transform: int, angle: float = 0.0) -> Image.Image:
    crop = _window(image, x + SIDE / 2, y + SIDE / 2, SIDE, angle)
    if not transform:
        return crop
    rgb = np.asarray(crop).transpose(2, 0, 1)
    return Image.fromarray(apply_d4(rgb, transform).transpose(1, 2, 0))


def dashboard(image: Image.Image) -> Image.Image:
    base = Image.new("RGB", (WIDTH, HEIGHT), (18, 16, 17))
    draw = ImageDraw.Draw(base)
    draw.rectangle((1072, 28, 1892, 1052), fill=(33, 29, 29))
    draw.rectangle((1100, 59, 1106, 90), fill=ACCENT)
    draw.text((1123, 55), "BAD APPLE!!   /   MARS", fill=WHITE, font=_font(34, True))
    label = _font(16, True)
    draw.text((1864, 68), "VIKING    +    8 × 8    /    RGB", anchor="rt", font=label, fill=ACCENT)
    for x, y, text in [(1100, 124, "SOURCE"), (1492, 124, "SILHOUETTE ERROR"), (1100, 511, "ACTIVE LOCATIONS")]:
        draw.text((x, y), text, fill=LABEL, font=label)
    draw.rectangle((1100, 155, 1863, 394), fill="black")
    base.paste(image.resize((764, 382), Image.Resampling.LANCZOS), (1100, 546))
    grid = ImageDraw.Draw(base, "RGBA")
    for k in range(1, 12):
        x = 1100 + round(k * 764 / 12)
        grid.line((x, 546, x, 927), fill=(255, 240, 225, 60))
    for k in range(1, 6):
        y = 546 + round(k * 382 / 6)
        grid.line((1100, y, 1863, y), fill=(255, 240, 225, 60))
    draw.line((1100, 959, 1864, 959), fill=ACCENT, width=2)
    draw.text((1100, 981), "VIKING ORBITER   /   MDIM 2.1   •   NASA AMES + USGS", font=label, fill=WHITE)
    draw.text((1100, 1010), "GLOBAL COLOR MOSAIC    /    1 KM PER PIXEL    /    EQUIRECTANGULAR", font=_font(14), fill=LABEL)
    return base


def render_mars(
    data_dir: Path, source: Path | None, output: Path, samples: Path, start: int = 900, end: int = 1050,
    *, detail: bool = False, terrain: bool = False, atlas: bool = False, adaptive: bool = False,
    quadtree: bool = False, cycle_terrain: bool = True,
) -> Path:
    if not 0 <= start < end:
        raise ValueError("Expected 0 <= start-frame < end-frame")
    # The supplied comparison clip contains a 277x208 original panel, starting at frame 900.
    if source is None and not 900 <= start < end <= 1050:
        raise ValueError("Supply --source-video for frames outside the bundled preview [900, 1050)")
    video = source or PREVIEW
    if not video.is_file():
        raise FileNotFoundError(video)
    seek, crop = (start, "") if source else (start - 900, "277:208:1146:130:exact=1")
    image = load_viking(data_dir)
    if quadtree:
        from .mars_quadtree import render_quadtree

        return render_quadtree(image, video, output, samples, start, end, seek, crop, cycle_terrain=cycle_terrain)
    if atlas or adaptive:
        from .mars_atlas import render_atlas

        return render_atlas(image, video, output, samples, start, end, seek, crop, adaptive=adaptive)
    if detail or terrain:
        from .mars_detail import render_detail

        return render_detail(image, video, output, samples, start, end, seek, crop, terrain=terrain)
    index, xy = build_index(image)
    matcher = TemporalMatcher(
        index, cells=GRID**2, target_range=TARGET, solid_hold=6, max_hold=30,
        cooldown_penalty=0.005, hysteresis_penalty=0.0015, temperature=0.00025,
        stage2_tiles=32, hybrid_binary_weight=0.10,
    )
    print(f"Viking: {len(xy):,} crops, {index.descriptor_count:,} descriptors", flush=True)
    base = dashboard(image)
    label, number = _font(15, True), _font(29, True)
    samples.mkdir(parents=True, exist_ok=True)
    sample_frames = set(np.linspace(start, end - 1, 5, dtype=int))
    matches = []
    edges = rotated = shifted = edge_errors = 0
    unique = set()
    previous = None
    distance = 0.0
    with video_pipes(video, output, seek, end - start, crop) as (frames, sink):
        for frame, original in enumerate(frames, start):
            queries, fine_targets = _queries(original, GRID, TARGET)
            result = matcher.match(queries, frame, fine_targets)
            ids = index.base_of[result.indices]
            unique.update(ids.tolist())
            origins = shifted_origins(xy[ids], result.angles, result.shifts)
            active = coordinates(*origins.T)
            if previous is not None:
                distance += sum(haversine_km(a, b, MARS_RADIUS_KM) for a, b in zip(previous, active))
            previous = active
            canvas = base.copy()
            draw = ImageDraw.Draw(canvas)
            focus = int(np.argmax(result.target.std(axis=(2, 3))))
            for cell, ((x, y), transform) in enumerate(zip(origins, index.transforms[result.indices])):
                row, col = divmod(cell, GRID)
                canvas.paste(tile(image, x, y, int(transform), float(result.angles[cell])),
                             (GRID_ORIGIN + col * SIDE, GRID_ORIGIN + row * SIDE))
                mx = 1100 + round((x + SIDE / 2) * 764 / image.width)
                my = 546 + round((y + SIDE / 2) * 382 / image.height)
                draw.ellipse((mx - 4, my - 4, mx + 4, my + 4), fill=ACCENT, outline="black")
                if cell == focus:
                    focus_x, focus_y = mx, my
            draw.ellipse((focus_x - 10, focus_y - 10, focus_x + 10, focus_y + 10), outline=WHITE, width=2)

            # Measure the actual native RGB render, not the interpolated fine-search proxy.
            end_px = GRID_ORIGIN + GRID_PIXELS
            panel = canvas.crop((GRID_ORIGIN, GRID_ORIGIN, end_px, end_px))
            shown = np.asarray(panel.convert("L").reduce(SIDE // 16))
            mismatch = (_blocks_to_image(result.target) * 255 >= THRESHOLD) != (shown >= THRESHOLD)
            edges += int(result.edge_cells.sum())
            rotated += int(np.count_nonzero(result.angles))
            shifted += int(np.count_nonzero(result.shifts.any(axis=1)))
            errors = mismatch.reshape(GRID, 16, GRID, 16).sum(axis=(1, 3))
            edge_errors += int(errors.ravel()[result.edge_cells].sum())
            matches.append(100 * (1 - mismatch.mean()))
            diff = np.zeros((*mismatch.shape, 3), dtype=np.uint8)
            diff[mismatch] = ACCENT
            canvas.paste(original.resize((320, 240), Image.Resampling.LANCZOS), (1126, 155))
            canvas.paste(Image.fromarray(diff).resize((240, 240), Image.Resampling.NEAREST), (1558, 155))
            stats = [
                ("MATCH", f"{matches[-1]:.1f}%"), ("FRAME", f"{frame:05d}"),
                ("UNIQUE CROPS", f"{len(unique):,}"), ("KM TRAVELLED", f"{distance:,.0f}"),
            ]
            for i, (name, value) in enumerate(stats):
                draw.text((1100 + 180 * i, 420), name, font=label, fill=LABEL)
                draw.text((1100 + 180 * i, 444), value, font=number, fill=WHITE if i else ACCENT)
            lon, lat = active[focus]
            position = f"{abs(lat):.2f}° {'N' if lat >= 0 else 'S'}    {abs(lon):.2f}° {'E' if lon >= 0 else 'W'}"
            draw.text((1864, 516), f"CELL {focus + 1:02}    /    {position}", anchor="rt", font=label, fill=WHITE)
            if frame in sample_frames:
                canvas.save(samples / f"frame_{frame:05d}.png")
            sink.write(canvas.tobytes())
    summary = {
        "map": VIKING_URL, "source": str(video), "grid": GRID, "frames": len(matches),
        "start_frame": start, "end_frame": end, "binary_threshold": THRESHOLD, "target": TARGET,
        "binary_match_mean": float(np.mean(matches)), "binary_match_min": float(min(matches)),
        "unique_crops": len(unique), "km_travelled": distance, "indexed_crops": len(xy),
        "solid_crops": index.solid_count, "edge_crops": len(xy) - index.solid_count,
        "descriptors": index.descriptor_count,
        "edge_cells": edges, "rotated_cells": rotated, "shifted_cells": shifted,
        "edge_binary_match": 100 * (1 - edge_errors / (edges * 256)) if edges else None,
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Rendered {output}: {len(matches)} frames, mean binary match {np.mean(matches):.2f}%")
    return output
