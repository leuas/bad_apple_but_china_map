"""1080p atlas: merge uniform terrain and keep only silhouette leaves at 64×64."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from PIL import Image

from .features import apply_d4
from .mars import CROP_LIMIT, THRESHOLD, VIKING_SHA256, VIKING_URL
from .mars_atlas import _dashboard, _draw_sidebar
from .mars_detail import HOLD, LEVELS
from .render import HEIGHT, WIDTH, video_pipes

GRID = 64
W, H = 20, 15
SIZE = GRID * W, GRID * H
ORIGIN = 34, 60
GAP = 2
EDGE = -1


@dataclass(frozen=True)
class Leaf:
    # Position and side length in units of the finest grid.
    col: int
    row: int
    span: int
    tone: int

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.col * W, self.row * H, (self.col + self.span) * W, (self.row + self.span) * H


def partition(luma: np.ndarray, max_grid: int = GRID, *, adjacent=None) -> list[Leaf]:
    """Stop at the first uniform ancestor. A uniform frame is one uninterrupted crop."""
    if not 1 <= max_grid <= GRID or max_grid & (max_grid - 1):
        raise ValueError("max_grid must be a power of two up to 64")
    unit = GRID // max_grid
    light = (luma >= 128).reshape(max_grid, H * unit, max_grid, W * unit)
    tones = np.where(light.all(axis=(1, 3)), 1, np.where(light.any(axis=(1, 3)), EDGE, 0))
    if adjacent is not None:
        # Keep the partition for a pair of frames, not their pixel values. A
        # node may merge only if it is uniform in both frames (either tone).
        other = (adjacent >= 128).reshape(light.shape)
        other_tones = np.where(other.all(axis=(1, 3)), 1, np.where(other.any(axis=(1, 3)), EDGE, 0))
    leaves = []

    def visit(col: int, row: int, span: int):
        block = tones[row:row + span, col:col + span]
        tone = int(block[0, 0])
        uniform = tone != EDGE and np.all(block == tone)
        if adjacent is not None:
            second = other_tones[row:row + span, col:col + span]
            uniform = uniform and second[0, 0] != EDGE and np.all(second == second[0, 0])
            if tone != second[0, 0]:
                tone = EDGE
        if span == 1 or uniform:
            leaves.append(Leaf(col * unit, row * unit, span * unit, tone))
            return
        half = span // 2
        for y in (row, row + half):
            for x in (col, col + half):
                visit(x, y, half)

    visit(0, 0, max_grid)
    return leaves


def _pools(gray: Image.Image, span: int, edge_limit: int, *, check_native: bool = False):
    """Rank continuous windows at one scale. Store coordinates, not copies of the RGB map."""
    small = np.asarray(gray.reduce(span))[:gray.height // span, :gray.width // span]
    step = max(3, 10 // span)
    windows = np.lib.stride_tricks.sliding_window_view(small, (H, W))[::step, ::step]
    positions, costs = [], []
    for row, strip in enumerate(windows):
        y = row * step * span
        if abs(5335 - y - H * span / 2) > 4750:
            continue
        pixels = strip.reshape(len(strip), -1).astype(np.float32)
        mean, std = pixels.mean(1), pixels.std(1)
        light = (pixels >= THRESHOLD).mean(1)
        # Retain relief, but penalize bright crater rims inside dark silhouettes and vice versa.
        dark = (mean - 68) ** 2 + (std - 12) ** 2 + 9000 * light
        bright = (mean - 144) ** 2 + (std - 12) ** 2 + 9000 * (1 - light)
        scores = [dark, bright]
        if edge_limit:
            error = np.minimum((pixels - LEVELS[0]) ** 2, (pixels - LEVELS[1]) ** 2).mean(1)
            scores.append(np.where((std > 22) & (light > 0) & (light < 1), error, np.inf))
        positions.append(np.column_stack((np.arange(len(strip)), np.full(len(strip), row))))
        costs.append(np.stack(scores, axis=1))
    if not positions:
        raise ValueError("Viking image has no usable windows at this scale")
    xy, scores = np.concatenate(positions), np.concatenate(costs)
    pools = []
    for tone, values in enumerate(scores.T):
        limit = edge_limit if tone == 2 else min(1024, 4 * (GRID // span) ** 2)
        count = min(limit, np.isfinite(values).sum())
        if not count:
            raise ValueError("No suitable Viking terrain at this scale")
        # Reduction can hide bright rims or dark holes in otherwise uniform crops.
        # Rerank a wider shortlist against the actual pixels, not just the descriptor.
        check = check_native and tone != 2 and span >= 4
        shortlist = min(len(values), count * 4) if check else count
        ids = np.argpartition(values, shortlist - 1)[:shortlist]
        if check:
            for idx in ids:
                x, y = xy[idx] * (step * span)
                crop = np.asarray(gray.crop((x, y, x + W * span, y + H * span)))
                values[idx] += 25_000 * np.mean((crop >= THRESHOLD) != tone)
        pools.append(xy[ids[np.argsort(values[ids])[:count]]] * (step * span))
    return pools


def _vectors(pixels: np.ndarray) -> np.ndarray:
    # A 10×5 descriptor is an exact block average of a 20×15 crop.
    return pixels.reshape(-1, 5, 3, 10, 2).mean(axis=(2, 4), dtype=np.float32).reshape(-1, 50)


class QuadtreeMosaic:
    def __init__(self, image: Image.Image, *, cycle_terrain: bool = True):
        self.image = image
        self.cycle_terrain = cycle_terrain
        gray = image.convert("L")
        self.solids = {}
        budget = CROP_LIMIT
        span = GRID
        while span:
            pools = _pools(gray, span, budget - 2048 if span == 1 else 0, check_native=not cycle_terrain)
            self.solids[span] = pools[:2]
            budget -= sum(map(len, pools))
            span //= 2
        self.xy = pools[2]
        self.count = CROP_LIMIT - budget
        x, y = self.xy.T
        self.pixels = np.lib.stride_tricks.sliding_window_view(np.asarray(gray), (H, W))[y, x]
        self.index = faiss.IndexFlatL2(50)
        self.index.add(_vectors(self.pixels))

    def match_edges(self, blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Refine the nearest shapes at native resolution; transform only whole rectangles."""
        target = LEVELS[0] + blocks.astype(np.float32) * ((LEVELS[1] - LEVELS[0]) / 255)
        turns = np.array([0, 2, 4, 6])  # All four preserve aspect ratio and are self-inverse.
        queries = np.stack([apply_d4(target, t) for t in turns], axis=1)
        _, ids = self.index.search(_vectors(queries), min(12, self.index.ntotal))
        ids = ids.reshape(len(blocks), len(turns), -1)
        candidates = self.pixels[ids]
        goal = queries[:, :, None]
        mse = ((candidates - goal) ** 2).mean(axis=(-2, -1))
        mismatch = ((candidates >= THRESHOLD) != (goal >= THRESHOLD)).mean(axis=(-2, -1))
        costs = (mse + 4500 * mismatch).reshape(len(blocks), -1)
        # Similar contours can return the same crater many times. Prefer an unused
        # native window when the runner-up is a close match.
        if self.cycle_terrain:
            best = self._prefer_unused(costs, ids)
        else:
            # Another cell claiming a crop must not change a stationary contour.
            best = costs.argmin(axis=1)
        angle, rank = np.divmod(best, ids.shape[2])
        return self.xy[ids[np.arange(len(blocks)), angle, rank]], turns[angle]

    @staticmethod
    def _prefer_unused(costs: np.ndarray, ids: np.ndarray) -> np.ndarray:
        ranked = np.argsort(costs, axis=1)
        best = ranked[:, 0].copy()
        used = set()
        for i, order in enumerate(ranked):
            for candidate in order:
                if costs[i, candidate] > costs[i, best[i]] + 180:
                    break
                tile = int(ids[i].flat[candidate])
                if tile not in used:
                    used.add(tile)
                    best[i] = candidate
                    break
        return best

    def compose(self, luma: np.ndarray, frame: int):
        leaves = partition(luma)
        edges = [leaf for leaf in leaves if leaf.tone == EDGE]
        if edges:
            blocks = luma.reshape(GRID, H, GRID, W).transpose(0, 2, 1, 3)
            positions, turns = self.match_edges(np.stack([blocks[t.row, t.col] for t in edges]))
            matches = iter(zip(positions, turns))
        panel = Image.new("RGB", SIZE)
        sources = []
        used = set()
        for leaf in leaves:
            span, tone = leaf.span, leaf.tone
            w, h = W * span, H * span
            key = (leaf.row // span) * (GRID // span) + leaf.col // span
            t = 0
            if tone == EDGE:
                (x, y), t = next(matches)
            else:
                pool = self.solids[span][tone]
                # Large fields stay anchored. Roll smaller pieces in staggered groups.
                epoch = (frame + key * 5 % HOLD) // HOLD if self.cycle_terrain and span <= 8 else 0
                # A permuted index avoids repeated rows of terrain in the fine grid.
                start = (key * 137 + key // len(pool) * 31 + epoch * 53) % len(pool)
                for offset in range(len(pool)):
                    x, y = pool[(start + offset) % len(pool)]
                    if not self.cycle_terrain or (span, x, y) not in used:
                        used.add((span, x, y))
                        break
            crop = self.image.crop((x, y, x + w, y + h))
            if t:
                rgb = apply_d4(np.asarray(crop).transpose(2, 0, 1), int(t)).transpose(1, 2, 0)
                crop = Image.fromarray(rgb)
            panel.paste(crop, leaf.box)
            sources.append((int(x), int(y), int(t)))
        # The sidebar observes an existing crop; it never influences tile selection.
        i = max(range(len(leaves)), key=lambda j: leaves[j].span)
        x, y, _ = sources[i]
        lon, lat = np.degrees([(x + W * leaves[i].span / 2 - 10670) / 3396.19,
                              (5335 - y - H * leaves[i].span / 2) / 3396.19])
        return panel, leaves, sources, (i, "TERRAIN SAMPLE", lat, lon)


def draw_sheet(panel: Image.Image, leaves: list[Leaf], colour=(18, 16, 17)) -> Image.Image:
    """Inset every leaf equally, including at T-junctions between different scales."""
    sheet = Image.new("RGB", SIZE, colour)
    pad = GAP // 2
    for leaf in leaves:
        x, y, right, bottom = leaf.box
        box = x + pad, y + pad, right - pad, bottom - pad
        sheet.paste(panel.crop(box), box)
    return sheet


def render_quadtree(image: Image.Image, video: Path, output: Path, samples: Path,
                    start: int, end: int, seek: int, crop: str, *, cycle_terrain: bool = True) -> Path:
    mosaic = QuadtreeMosaic(image, cycle_terrain=cycle_terrain)
    base = _dashboard(image)
    texture = np.asarray(image.resize((2048, 1024), Image.Resampling.LANCZOS))
    samples.mkdir(parents=True, exist_ok=True)
    sample = 944 if start <= 944 < end else start
    totals, ious, levels = [], [], Counter()
    with video_pipes(video, output, seek, end - start, crop) as (frames, sink):
        for frame, source in enumerate(frames, start):
            luma = np.asarray(source.convert("L").resize(SIZE, Image.Resampling.LANCZOS))
            panel, leaves, sources, focus = mosaic.compose(luma, frame)
            sheet = draw_sheet(panel, leaves)
            index, title, lat, lon = focus
            centres = np.array([(x + W * leaf.span // 2, y + H * leaf.span // 2)
                                for leaf, (x, y, _) in zip(leaves, sources)])
            edges = np.array([leaf.tone == EDGE for leaf in leaves])
            hud = base.copy()
            _draw_sidebar(hud, texture, image.size, source, centres[~edges], centres[edges], frame,
                          title, lat, lon, panel.crop(leaves[index].box), f"TILE   {index + 1:03d}",
                          f"1 → 64    /    {len(leaves)} TILES")
            canvas = hud.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
            canvas.paste(sheet, ORIGIN)
            if frame == sample:
                path = samples / f"frame_{frame:05d}.png"
                canvas.save(path)
                manifest = {
                    "frame": frame, "map": VIKING_URL, "sha256": VIKING_SHA256, "origin": ORIGIN, "gap": GAP,
                    "format": "[left,top,right,bottom,x,y,t]; panel box, map origin, D4; inset each side by gap/2",
                    "tiles": [[*leaf.box, *src] for leaf, src in zip(leaves, sources)],
                }
                path.with_suffix(".json").write_text(json.dumps(manifest))
            target, dark = luma < 128, np.asarray(panel.convert("L")) < THRESHOLD
            union = np.count_nonzero(target | dark)
            ious.append(100 * np.count_nonzero(target & dark) / union if union else 100.0)
            totals.append(len(leaves))
            levels.update(GRID // leaf.span for leaf in leaves)
            sink.write(canvas.tobytes())
            if len(totals) % 300 == 0:
                print(f"Rendered {len(totals)}/{end - start} frames", flush=True)
    summary = {
        "map": VIKING_URL, "source": str(video), "start_frame": start, "end_frame": end,
        "frames": len(totals), "output_size": [WIDTH, HEIGHT], "panel_size": SIZE, "gap": GAP,
        "max_grid": GRID, "cycle_terrain": cycle_terrain, "indexed_crops": mosaic.count,
        "tiles_by_level": dict(sorted(levels.items())),
        "crops_min": min(totals), "crops_max": max(totals), "crops_mean": float(np.mean(totals)),
        "dark_iou_mean": float(np.mean(ious)), "binary_threshold": THRESHOLD,
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Rendered {output}: {len(totals)} frames, mean dark IoU {np.mean(ious):.2f}%")
    return output
