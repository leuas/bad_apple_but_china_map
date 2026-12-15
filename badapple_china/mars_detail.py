"""Aspect-correct Mars mosaic with independently matched edge crops and optional terrain cycling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from PIL import Image, ImageDraw

from .features import apply_d4
from .mars import ACCENT, CROP_LIMIT, GRID, LABEL, SIDE, THRESHOLD, VIKING_URL
from .render import FPS, HEIGHT, WHITE, WIDTH, _font, video_pipes

CELL_HEIGHT = SIDE * 3 // 4
SIZE = (GRID * SIDE, GRID * CELL_HEIGHT)
PATCH = 16
LEVELS = (55, 155)
DESCRIPTOR = PATCH // 2
HOLD = 12
FIELD_COUNT = 4


@dataclass(frozen=True)
class Layout:
    width: int = SIDE
    height: int = CELL_HEIGHT
    patch: int | None = PATCH  # None: one continuous rectangular crop per grid cell
    adaptive: bool = False

    def __post_init__(self):
        if self.adaptive and (self.patch is not None or self.width % 2 or self.height % 2):
            raise ValueError("Adaptive tiles require even rectangular cells")
        if self.patch is not None and (
            self.patch <= 0 or self.patch % DESCRIPTOR or self.width % self.patch or self.height % self.patch
        ):
            raise ValueError("Patch must be a positive multiple of the descriptor side and divide each cell")

    @property
    def crop_size(self) -> tuple[int, int]:
        if self.adaptive:
            return self.width // 2, self.height // 2
        return (self.width, self.height) if self.patch is None else (self.patch, self.patch)

    @property
    def shape(self) -> tuple[int, int]:
        w, h = self.crop_size
        return GRID * self.height // h, GRID * self.width // w

# Gazetteer of Planetary Nomenclature: (crater, planetocentric latitude, east longitude).
# Grouped by the surrounding terrain's tone on the Viking mosaic, not crater size.
CRATERS = (
    (("Alnif", -15.14, -31.09), ("Polotsk", -19.89, -26.34), ("Lydda", 24.42, -31.95),
     ("Lorica", -19.83, -28.33), ("Calahorra", 26.46, -38.65), ("Nitro", -21.26, -24.00),
     ("Tuskegee", -2.80, -36.09), ("Chimbote", -1.42, -39.68)),
    (("Poti", -36.31, 86.56), ("Poynting", 8.42, -112.75), ("Thom", -41.11, 92.35),
     ("Njesko", -35.25, 85.11), ("Tooting", 23.21, -152.24)),
)


def crater_centre(lat: float, lon: float) -> tuple[int, int]:
    """Inverse of the Viking JPEG's 1 km/px equirectangular geotransform."""
    return round(10670 + np.radians(lon) * 3396.19), round(5335 - np.radians(lat) * 3396.19)


def field_slots(frame: int) -> np.ndarray:
    """A dispersed, deterministic rolling change; seeking to a frame needs no warm-up."""
    return ((frame + np.arange(GRID**2) * 5 % HOLD) // HOLD) % FIELD_COUNT


def terrain_fields(image: Image.Image, moving: bool, layout: Layout) -> np.ndarray:
    """Select native terrain centres indexed by tone, refresh slot and base cell."""
    count = FIELD_COUNT if moving else 1
    width, height = layout.width, layout.height
    scale = width // 16
    reduced = np.asarray(image.reduce(scale))
    h, w = height // scale, width // scale
    stride = max(2, 32 // scale)
    rows, cols = np.mgrid[0:reduced.shape[0] - h:stride, 0:reduced.shape[1] - w:stride]
    inside = np.abs(5335 - (rows * scale + height / 2)) <= 4750
    rows, cols = rows[inside], cols[inside]
    xy = np.column_stack((cols, rows)) * scale
    centres = []
    # Score RGB as well as luma: keep a consistent warm background and slate shadow.
    windows = np.lib.stride_tricks.sliding_window_view(reduced, (h, w), axis=(0, 1))
    pixels = windows[rows, cols]
    means = pixels.mean(axis=(2, 3), dtype=np.float32)
    texture = pixels.var(axis=(2, 3), dtype=np.float32).mean(axis=1)
    palette = ((78, 57, 57), (161, 133, 130)) if moving else ((61, 57, 71), (172, 148, 149))
    for bright, rgb in enumerate(palette):
        # Prefer warm terrain with relief instead of minimizing all variation.
        colour = ((means - rgb) ** 2).mean(axis=1)
        scores = 4 * colour + 3 * (np.sqrt(texture) - 15) ** 2 if moving else 6 * colour + texture
        order = np.argsort(scores)
        _, first = np.unique(xy[order] // (SIDE // 2), axis=0, return_index=True)
        candidates = order[np.sort(first)[:count * (8 if moving else 4) * GRID**2]]
        if len(candidates) < count * GRID**2:
            raise ValueError("Insufficient terrain for a complete 8x8 field")
        # Tiny crater rims vanish at index resolution but read like holes in a silhouette.
        # Penalize wrong-side pixels at native resolution without modifying the terrain.
        for idx in candidates:
            x, y = xy[idx]
            patch = np.asarray(image.crop((x, y, x + width, y + height)).convert("L"))
            scores[idx] += (100_000 if moving else 25_000) * np.mean((patch >= THRESHOLD) != bright)
        chosen = candidates[np.argsort(scores[candidates])[:count * GRID**2]]
        if moving:
            np.random.default_rng(2025 + bright).shuffle(chosen)
        positions = xy[chosen]
        centres.append(positions.reshape(count, GRID**2, 2) + [width // 2, height // 2])
    return np.stack(centres)


def edge_library(gray: Image.Image, limit: int, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Find native transitions, ranked by proximity to both terrain tones."""
    width, height = size
    square = width == height
    scale = width // DESCRIPTOR if square else max(size) // 16
    h, w = height // scale, width // scale
    stride = max(1, 8 // scale)
    small = np.asarray(gray.reduce(scale))[:gray.height // scale, :gray.width // scale]
    windows = np.lib.stride_tricks.sliding_window_view(small, (h, w))[::stride, ::stride]
    locations, errors = [], []
    for row, strip in enumerate(windows):
        if abs(5335 - (row * stride * scale + height / 2)) > 4750:
            continue
        pixels = strip.reshape(-1, h * w).astype(np.float32)
        # Large windows average more terrain per descriptor pixel.
        selected = np.flatnonzero((np.abs(pixels.mean(1) - THRESHOLD) < 50) & (pixels.std(1) > (23 if square else 14)))
        if not len(selected):
            continue
        p = pixels[selected]
        errors.append(np.minimum((p - LEVELS[0]) ** 2, (p - LEVELS[1]) ** 2).mean(1))
        locations.append(np.column_stack((selected, np.full(len(selected), row))))
    if not locations:
        raise ValueError("No usable Mars contour patches")
    keep = np.argsort(np.concatenate(errors))[:limit]
    cols, rows = np.concatenate(locations)[keep].T
    return windows[rows, cols], np.column_stack((cols, rows)) * stride * scale


class DetailMosaic:
    def __init__(self, image: Image.Image, moving: bool = False, layout: Layout = Layout()):
        self.image = image
        self.moving = moving
        self.layout = layout
        self.centres = terrain_fields(image, moving, layout)
        width, height = layout.crop_size
        h, w = layout.height // height, layout.width // width
        yy, xx = np.indices(layout.shape)
        self.cells = yy // h * GRID + xx // w
        self.offsets = np.stack((xx % w, yy % h), axis=-1) * layout.crop_size - [layout.width // 2, layout.height // 2]
        self.base_count = self.centres.size // 2 + (sum(map(len, CRATERS)) if moving else 0)
        # Match odd quarter-turns against portrait windows, never a stretched landscape crop.
        gray = image.convert("L")
        orientations = [layout.crop_size]
        if layout.patch is None:
            orientations.append(layout.crop_size[::-1])
        self.searches = []
        self.indexed_crops = self.base_count
        for i, size in enumerate(orientations):
            limit = (CROP_LIMIT - self.indexed_crops) // (len(orientations) - i)
            views, xy = edge_library(gray, limit, size)
            vectors = views.reshape(len(views), -1).astype(np.float32)
            index = faiss.IndexFlatL2(vectors.shape[1])
            index.add(vectors)
            self.searches.append((index, xy))
            self.indexed_crops += len(xy)
            if i == 0:
                self.descriptor_shape = views.shape[1:]
        if layout.patch is None:
            self.fine_scale = width // 32
            self.fine_map = np.asarray(gray.reduce(self.fine_scale))[:image.height // self.fine_scale,
                                                                     :image.width // self.fine_scale]

    def compose(self, source: Image.Image, frame: int = 0) -> tuple[Image.Image, np.ndarray, np.ndarray]:
        # In strict mode each decision selects the entire cell, including mixed cells.
        ny, nx = self.layout.shape
        width, height = self.layout.crop_size
        dh, dw = self.descriptor_shape
        luma = source.convert("L")
        gray = luma.resize((nx * dw, ny * dh), Image.Resampling.LANCZOS)
        blocks = np.asarray(gray).reshape(ny, dh, nx, dw).transpose(0, 2, 1, 3)
        bright = blocks.mean(axis=(2, 3)) >= 128
        mixed = (blocks.min(axis=(2, 3)) < 128) & (blocks.max(axis=(2, 3)) >= 128)
        if self.layout.patch is None:
            fine = luma.resize((nx * dw * 2, ny * dh * 2), Image.Resampling.LANCZOS)
            fine_blocks = np.asarray(fine).reshape(ny, dh * 2, nx, dw * 2).transpose(0, 2, 1, 3)
            # Keep narrow features that would vanish from the coarse retrieval query.
            mixed = (fine_blocks.min(axis=(2, 3)) < 128) & (fine_blocks.max(axis=(2, 3)) >= 128)
        slots = field_slots(frame) if self.moving else np.zeros(GRID**2, dtype=int)
        centres = self.centres[:, slots, np.arange(GRID**2)]
        self.landmarks = {}
        if self.moving:
            for tone in (1, 0):
                self._place_crater(centres[tone], (bright == tone) & ~mixed, tone, frame)
        # The same source coordinates used to build the image also drive its provenance map.
        self.origins = centres[bright.astype(int), self.cells] + self.offsets
        self.transforms = np.zeros((ny, nx), dtype=int)
        if self.layout.adaptive:
            # A boundary can fall exactly between children without crossing any one child.
            tones = np.where(mixed, -1, bright.astype(int)).reshape(GRID, 2, GRID, 2)
            low, high = tones.min(axis=(1, 3)), tones.max(axis=(1, 3))
            self.split = (low < 0) | (low != high)
            small = self.split.ravel()[self.cells]
            full = ~self.split.ravel()
            large_centres = centres[bright[::2, ::2].ravel()[full].astype(int), np.flatnonzero(full)]
            child_centres = self.origins[small & ~mixed] + [width // 2, height // 2]
            active = np.concatenate((large_centres, child_centres))
        else:
            active = np.concatenate([centres[tone, np.unique(self.cells[(bright == tone) & ~mixed])] for tone in (0, 1)])
        if mixed.any():
            if self.layout.patch is None:
                targets = self._targets(blocks[mixed])
                refined = self._whole_cells(targets, self._targets(fine_blocks[mixed]), active)
                self.origins[mixed], self.transforms[mixed] = refined
            else:
                self.origins[mixed], self.transforms[mixed] = self._match_edges(blocks[mixed])
        panel = Image.new("RGB", (nx * width, ny * height))
        for row, col in np.ndindex(ny, nx):
            cw, ch = width, height
            if self.layout.adaptive and not small[row, col]:
                if row % 2 or col % 2:
                    continue
                cw, ch = self.layout.width, self.layout.height
            x, y = self.origins[row, col]
            t = int(self.transforms[row, col])
            w, h = (ch, cw) if t % 2 else (cw, ch)
            crop = self.image.crop((x, y, x + w, y + h))
            if t:
                rgb = apply_d4(np.asarray(crop).transpose(2, 0, 1), t).transpose(1, 2, 0)
                crop = Image.fromarray(rgb)
            panel.paste(crop, (col * width, row * height))
        sizes = np.where(self.transforms[mixed, None] % 2, [height, width], [width, height])
        return panel, active, self.origins[mixed] + sizes // 2

    @staticmethod
    def _targets(blocks: np.ndarray) -> np.ndarray:
        return LEVELS[0] + blocks.astype(np.float32) * ((LEVELS[1] - LEVELS[0]) / 255)

    def _match_edges(self, blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        targets = self._targets(blocks)
        index, xy = self.searches[0]
        variants = np.stack([apply_d4(targets, t) for t in range(8)], axis=1)
        loss, indices = index.search(variants.reshape(-1, index.d), 1)
        transforms = loss.reshape(-1, 8).argmin(axis=1)
        chosen = indices.reshape(-1, 8)[np.arange(len(blocks)), transforms]
        # Reflections are self-inverse; undo plain rotations in the opposite direction.
        return xy[chosen], np.where(transforms >= 4, transforms, -transforms % 4)

    def _refine(self, target: np.ndarray, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Score the shortlisted crops at double resolution, sliding the entire window."""
        h, w = target.shape
        windows = np.lib.stride_tricks.sliding_window_view(self.fine_map, (h, w))
        # Include the unshifted candidate; never sample black padding at the map boundary.
        shifts = np.mgrid[-2:3, -2:3].reshape(2, -1).T
        origins = candidates[:, None] // self.fine_scale + shifts
        origins = np.clip(origins, 0, [windows.shape[1] - 1, windows.shape[0] - 1])
        pixels = windows[origins[..., 1], origins[..., 0]]
        mse = np.mean((pixels - target) ** 2, axis=(-2, -1))
        wrong = np.mean((pixels >= THRESHOLD) != (target >= THRESHOLD), axis=(-2, -1))
        costs = mse + 4500 * wrong
        best = np.argmin(costs, axis=1)
        rows = np.arange(len(best))
        return costs[rows, best], origins[rows, best] * self.fine_scale

    def _whole_cells(self, targets: np.ndarray, fine: np.ndarray, active: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rank entire terrain rectangles and reserve distinct centres, hardest cell first."""
        n = len(targets)
        losses, positions, transforms = [], [], []
        for parity, (index, xy) in enumerate(self.searches):
            turns = np.arange(parity, 8, 2)
            variants = np.stack([apply_d4(targets, t) for t in turns], axis=1)
            k = min(index.ntotal, max(GRID**2, n))
            scores, ids = index.search(variants.reshape(-1, index.d), k)
            losses.append(scores.reshape(n, -1))
            positions.append(xy[ids.reshape(n, -1)])
            transforms.extend(np.repeat(turns, k))
        costs = np.concatenate(losses, axis=1)
        origins = np.concatenate(positions, axis=1)
        transforms = np.asarray(transforms)
        # Keep a wider fallback list for frames with many nearly identical edge cells.
        refined = []
        for cell in range(n):
            top = np.argsort(costs[cell])[:48]
            loss = np.empty(len(top))
            xy = np.empty((len(top), 2), dtype=int)
            for t in np.unique(transforms[top]):
                group = transforms[top] == t
                loss[group], xy[group] = self._refine(apply_d4(fine[cell], int(t)), origins[cell, top[group]])
            refined.append((loss, xy, transforms[top]))
        used = set(map(tuple, active))
        selected = np.empty((n, 2), dtype=int)
        rotations = np.empty(n, dtype=int)
        size = self.layout.crop_size
        for cell in np.argsort([-loss.min() for loss, _, _ in refined]):
            for loss, xy, turns in (refined[cell], (costs[cell], origins[cell], transforms)):
                for candidate in np.argsort(loss):
                    t = int(turns[candidate])
                    half = np.array(size[::-1] if t % 2 else size) // 2
                    centre = tuple(xy[candidate] + half)
                    if centre in used:
                        continue
                    used.add(centre)
                    selected[cell] = xy[candidate]
                    rotations[cell] = t if t >= 4 else -t % 4
                    break
                else:
                    continue
                break
            else:
                raise ValueError("Not enough distinct whole-cell crops")
        return selected, rotations

    def _place_crater(self, centres: np.ndarray, uniform: np.ndarray, tone: int, frame: int):
        # A named landmark must never replace any part of the silhouette boundary.
        counts = np.bincount(self.cells[uniform], minlength=GRID**2)
        full = np.flatnonzero(counts == self.cells.size // GRID**2)
        if not len(full):
            return
        # Prefer the same position for a second, even if other cells change polarity.
        step = frame // FPS
        anchor = (step * 23 + 7) % GRID**2
        cell = int(full[np.argmin((full - anchor) % GRID**2)])
        sites = CRATERS[tone]
        site = sites[step % len(sites)]
        x, y = crater_centre(*site[1:])
        w, h = self.layout.width // 2, self.layout.height // 2
        if not (w <= x <= self.image.width - w and h <= y <= self.image.height - h):
            return
        centres[cell] = (x, y)
        self.landmarks[cell] = site


def _globe(texture: np.ndarray, lat: float, lon: float, radius: int = 94) -> Image.Image:
    """Orthographic locator centred on a featured tile. Lighting is confined to the HUD."""
    sy, sx = np.mgrid[radius:-radius:-1, -radius:radius] / radius
    z = np.sqrt(np.maximum(0, 1 - sx**2 - sy**2))
    tilt = np.radians(lat)
    phi = np.arcsin(np.clip(sy * np.cos(tilt) + z * np.sin(tilt), -1, 1))
    theta = np.radians(lon) + np.arctan2(sx, z * np.cos(tilt) - sy * np.sin(tilt))
    h, w = texture.shape[:2]
    x = ((theta / (2 * np.pi) + 0.5) * w).astype(int) % w
    y = np.clip(((0.5 - phi / np.pi) * h).astype(int), 0, h - 1)
    light = np.clip(0.24 + 0.80 * z - 0.34 * sx + 0.23 * sy, 0.14, 1.0)
    rgb = (texture[y, x] * light[:, :, None]).astype(np.uint8)
    rgb[z == 0] = (33, 29, 29)
    globe = Image.fromarray(rgb)
    draw = ImageDraw.Draw(globe)
    draw.circle((radius, radius), round(radius * 0.085), outline=WHITE, width=max(2, radius // 47))
    draw.circle((radius, radius), round(radius * 0.032), fill=ACCENT, outline="black")
    return globe


def _spotlight(canvas, panel, texture, landmarks):
    draw = ImageDraw.Draw(canvas)
    if not landmarks:
        draw.text((1436, 720), "CONTOUR DETAIL", font=_font(18, True), fill=LABEL)
        return
    cell, (name, lat, lon) = next(iter(landmarks.items()))
    x, y = cell % GRID * SIDE, cell // GRID * CELL_HEIGHT
    crop = panel.crop((x, y, x + SIDE, y + CELL_HEIGHT))
    canvas.paste(_globe(texture, lat, lon), (1434, 642))
    canvas.paste(crop.resize((224, 168), Image.Resampling.LANCZOS), (1640, 652))
    draw.text((1436, 605), f"{name.upper()} CRATER", font=_font(19, True), fill=WHITE)
    draw.text((1864, 610), f"CELL {cell + 1:02d}", anchor="rt", font=_font(16, True), fill=ACCENT)
    coords = f"{abs(lat):.2f}° {'N' if lat >= 0 else 'S'}     {abs(lon):.2f}° {'E' if lon >= 0 else 'W'}"
    draw.text((1436, 847), coords, font=_font(15, True), fill=LABEL)
    draw.text((1864, 850), "VIKING  /  RGB", anchor="rt", font=_font(15, True), fill=LABEL)


def _dashboard(image: Image.Image, terrain: bool = False) -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (18, 16, 17))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((1408, 36, 1891, 1043), fill=(33, 29, 29))
    draw.rectangle((1436, 64, 1442, 94), fill=ACCENT)
    draw.text((1457, 61), "BAD APPLE!!   /   MARS", font=_font(30, True), fill=WHITE)
    for y, text in [(121, "SOURCE    /    4:3"), (913, "VIKING ORBITER    /    MDIM 2.1")]:
        draw.text((1436, y), text, font=_font(16, True), fill=LABEL)
    if not terrain:
        draw.text((1436, 604), "ACTIVE LOCATIONS", font=_font(16, True), fill=LABEL)
        canvas.paste(image.resize((428, 214), Image.Resampling.LANCZOS), (1436, 638))
    draw.line((1436, 885, 1864, 885), fill=ACCENT, width=2)
    draw.text((1436, 946), "8 × 8 BASE   +   16 PX CONTOUR CROPS", font=_font(16, True), fill=WHITE)
    draw.text((1436, 983), "NASA AMES + USGS   /   1 KM PER PIXEL", font=_font(15), fill=LABEL)
    return canvas


def render_detail(
    image: Image.Image, video: Path, output: Path, samples: Path, start: int, end: int, seek: int, crop: str,
    *, terrain: bool = False,
) -> Path:
    mosaic = DetailMosaic(image, moving=terrain)
    base = _dashboard(image, terrain)
    texture = np.asarray(image.resize((2048, 1024), Image.Resampling.LANCZOS)) if terrain else None
    label, value = _font(15, True), _font(26, True)
    samples.mkdir(parents=True, exist_ok=True)
    sample_frames = set(np.linspace(start, end - 1, 5, dtype=int)) | {944}
    ious, counts = [], []
    craters = set()
    with video_pipes(video, output, seek, end - start, crop) as (frames, sink):
        for frame, source in enumerate(frames, start):
            panel, fields, contours = mosaic.compose(source, frame)
            target = np.asarray(source.convert("L").resize(SIZE, Image.Resampling.LANCZOS)) < 128
            dark = np.asarray(panel.convert("L")) < THRESHOLD
            union = np.count_nonzero(target | dark)
            iou = 100 * np.count_nonzero(target & dark) / union if union else 100.0
            ious.append(iou)
            counts.append(len(contours))
            canvas = base.copy()
            canvas.paste(panel.resize((1344, 1008), Image.Resampling.LANCZOS), (32, 36))
            canvas.paste(source.resize((428, 321), Image.Resampling.LANCZOS), (1436, 152))
            draw = ImageDraw.Draw(canvas)
            for x, name, text in [(1436, "DARK IoU", f"{iou:.1f}%"), (1594, "FRAME", f"{frame:05d}"),
                                  (1735, "EDGE CROPS", str(len(contours)))]:
                draw.text((x, 502), name, font=label, fill=LABEL)
                draw.text((x, 530), text, font=value, fill=ACCENT if x == 1436 else WHITE)
            if terrain:
                craters.update(site[0] for site in mosaic.landmarks.values())
                _spotlight(canvas, panel, texture, mosaic.landmarks)
            else:
                for points, colour in [(fields, WHITE), (contours, ACCENT)]:
                    for x, y in np.unique((points * [428, 214] // image.size), axis=0):
                        x, y = int(x) + 1436, int(y) + 638
                        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=colour, outline="black")
            if frame in sample_frames:
                canvas.save(samples / f"frame_{frame:05d}.png")
            sink.write(canvas.tobytes())
    summary = {
        "map": VIKING_URL, "source": str(video), "grid": GRID, "panel_size": SIZE, "patch_size": PATCH,
        "start_frame": start, "end_frame": end, "frames": len(ious), "indexed_crops": mosaic.indexed_crops,
        "binary_threshold": THRESHOLD, "dark_iou_mean": float(np.mean(ious)), "dark_iou_min": min(ious),
        "edge_crops_mean": float(np.mean(counts)),
    }
    if terrain:
        summary.update(terrain_hold_frames=HOLD, named_craters=sorted(craters))
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Rendered {output}: {len(ious)} frames, mean dark IoU {np.mean(ious):.2f}%")
    return output
