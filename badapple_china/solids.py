"""Runtime cleanup of the neutral-white solid pool (no index rebuild)."""
from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image

from .features import crop_box
from .matcher import FeatureIndex

BRIGHT_TARGET_LUMA = 215.0  # centre of the 205-225 band the clean pool should sit in
CAST_WEIGHT = 6.0  # luma points charged per unit of green cast above the allowed amount
GREEN_OVER_BLUE_RED = 3.0  # allowed mean(G) - max(mean(R), mean(B))
GREEN_OVER_RED = 6.0  # allowed mean(G) - mean(R)


def _tile_rgb(data_dir: Path, index: FeatureIndex, descriptor: int, db: sqlite3.Connection) -> np.ndarray:
    path = data_dir / str(index.paths[descriptor])
    if path.is_file():
        source = Image.open(path)
    else:
        blob = db.execute("SELECT image_blob FROM tiles WHERE id=?", (int(index.tile_ids[descriptor]),)).fetchone()
        if blob is None or blob[0] is None:
            raise FileNotFoundError(path)
        source = Image.open(io.BytesIO(blob[0]))
    with source:
        return np.asarray(source.convert("RGB"), dtype=np.float32)


def bright_view_scores(index: FeatureIndex, data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every solid-bright descriptor: (descriptor ids, mean luma, green-cast excess).

    The cast excess is how far the view's mean colour is greener than the allowed amount
    (0 for neutral or warm views). Luma is the mean of the indexed 16x16 raw view.
    """
    descriptors = np.asarray([i for i in range(index.solid_count) if index.tile_classes[i] == "solid_bright"])
    db = sqlite3.connect(data_dir / "catalog.sqlite3")
    pixels: dict[str, np.ndarray] = {}
    excess = np.zeros(len(descriptors))
    for position, descriptor in enumerate(descriptors):
        key = str(index.paths[descriptor])
        if key not in pixels:
            pixels[key] = _tile_rgb(data_dir, index, int(descriptor), db)
        rgb = pixels[key]
        left, top, right, bottom = crop_box(int(index.crops[descriptor]), rgb.shape[1])
        red, green, blue = rgb[top:bottom, left:right].reshape(-1, 3).mean(axis=0)
        excess[position] = max(0.0, green - max(red, blue) - GREEN_OVER_BLUE_RED, green - red - GREEN_OVER_RED)
    db.close()
    luma = np.asarray([float(index.base_views[index.base_of[d]].mean()) for d in descriptors])
    return descriptors, luma, excess


def select_bright_solids(
    index: FeatureIndex,
    data_dir: Path,
    max_tiles: int,
    min_tiles: int,
    target: float = BRIGHT_TARGET_LUMA,
    cast_weight: float = CAST_WEIGHT,
) -> tuple[np.ndarray, dict[str, float]]:
    """Boolean mask over descriptor ids that keeps only the cleanest neutral-white tiles.

    Each solid-bright view scores ``|luma - target| + cast_weight * green_cast``; the best
    ``max_tiles`` distinct physical tiles survive (never fewer than ``min_tiles``, so a
    full-white frame can still show distinct tiles), keeping every view of theirs that is
    at least as good as the last tile admitted. Everything else stays allowed.
    """
    allowed = np.ones(index.descriptor_count, dtype=np.bool_)
    descriptors, luma, excess = bright_view_scores(index, data_dir)
    if len(descriptors) == 0:
        return allowed, {"tiles": 0, "views": 0, "luma": 0.0, "luma_min": 0.0, "luma_max": 0.0, "luma_std": 0.0, "cast_excess": 0.0, "dropped_views": 0}
    score = np.abs(luma - target) + cast_weight * excess
    physical = index.physical_indices[descriptors]
    wanted = max(max_tiles, min_tiles)
    seen: list[int] = []
    cutoff = float(score.max())
    for position in np.argsort(score, kind="stable"):
        if int(physical[position]) not in seen:
            seen.append(int(physical[position]))
        if len(seen) == wanted:
            cutoff = float(score[position])
            break
    keep = score <= cutoff
    allowed[descriptors[~keep]] = False
    return allowed, {
        "tiles": float(len(set(physical[keep].tolist()))),
        "views": float(keep.sum()),
        "luma": float(luma[keep].mean()),
        "luma_min": float(luma[keep].min()),
        "luma_max": float(luma[keep].max()),
        "luma_std": float(luma[keep].std()),
        "cast_excess": float(excess[keep].mean()),
        "dropped_views": float((~keep).sum()),
    }
