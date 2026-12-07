"""Runtime tone model and clean-pool selection for solid-bright tiles (no index rebuild)."""
from __future__ import annotations

import io
import sqlite3
from collections import OrderedDict
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from .features import crop_box
from .matcher import FeatureIndex

LUMA_WEIGHTS = np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
BRIGHT_PIXEL_LUMA = 128.0  # pixels at least this bright count as an edge tile's "bright" side

# Clean-pool selection: hard limits drop the worst, then a score ranks the rest.
BRIGHT_TARGET_LUMA = 205.0  # the matching target for white, so MAE stays low
LUMA_RANGE = (175.0, 235.0)
MAX_CHROMA = 30.0  # max(R,G,B) - min(R,G,B) of a view's mean colour: drops strong cream/yellow/green
MAX_LUMA_STD = 40.0  # std of pixel luma inside the view: drops blotchy cloud
LUMA_SCALE, CHROMA_SCALE, STD_SCALE = 15.0, 12.0, 15.0  # a view this far off scores 1 on that term


class RegionStats(NamedTuple):
    mean_rgb: np.ndarray  # mean colour of every pixel in the view's crop
    bright_rgb: np.ndarray  # mean colour of its pixels with luma >= 128 (the whole mean if none)
    luma: float
    luma_std: float


class ToneModel:
    """Colour of tile views, read lazily from the source JPEGs.

    Views are keyed by (tile path, crop); the eight D4 variants of a view share one entry.
    Solid-bright views are measured up front (``solid_rgb``); other views on demand.
    """

    def __init__(self, index: FeatureIndex, data_dir: Path, decoded_tiles: int = 256):
        self.index = index
        self.data_dir = data_dir
        self._decoded_limit = decoded_tiles
        self._decoded: OrderedDict[str, np.ndarray] = OrderedDict()
        self._stats: dict[tuple[str, int], RegionStats] = {}
        self._db = sqlite3.connect(data_dir / "catalog.sqlite3")
        self.bright_descriptors = np.asarray(
            [i for i in range(index.solid_count) if index.tile_classes[i] == "solid_bright"], dtype=np.int64
        )
        self.solid_rgb = np.full((index.solid_count, 3), np.nan, dtype=np.float32)
        for descriptor in self.bright_descriptors:
            self.solid_rgb[descriptor] = self.stats(int(descriptor)).mean_rgb

    def _tile(self, descriptor: int) -> np.ndarray:
        key = str(self.index.paths[descriptor])
        if key in self._decoded:
            self._decoded.move_to_end(key)
            return self._decoded[key]
        path = self.data_dir / key
        if path.is_file():
            source = Image.open(path)
        else:
            blob = self._db.execute(
                "SELECT image_blob FROM tiles WHERE id=?", (int(self.index.tile_ids[descriptor]),)
            ).fetchone()
            if blob is None or blob[0] is None:
                raise FileNotFoundError(path)
            source = Image.open(io.BytesIO(blob[0]))
        with source:
            pixels = np.asarray(source.convert("RGB"), dtype=np.uint8)
        self._decoded[key] = pixels
        if len(self._decoded) > self._decoded_limit:
            self._decoded.popitem(last=False)
        return pixels

    def stats(self, descriptor: int) -> RegionStats:
        key = (str(self.index.paths[descriptor]), int(self.index.crops[descriptor]))
        if key not in self._stats:
            pixels = self._tile(descriptor)
            left, top, right, bottom = crop_box(key[1], pixels.shape[1])
            region = pixels[top:bottom, left:right].reshape(-1, 3).astype(np.float32)
            luma = region @ LUMA_WEIGHTS
            bright = luma >= BRIGHT_PIXEL_LUMA
            self._stats[key] = RegionStats(
                region.mean(axis=0),
                region[bright].mean(axis=0) if bright.any() else region.mean(axis=0),
                float(luma.mean()),
                float(luma.std()),
            )
        return self._stats[key]

    def bright_pixel_rgb(self, descriptor: int) -> np.ndarray:
        """Mean colour of a view's bright pixels: the tone an edge cell shows against white."""
        return self.stats(descriptor).bright_rgb

    def close(self) -> None:
        self._db.close()


def select_bright_solids(
    index: FeatureIndex,
    tones: ToneModel,
    max_tiles: int,
    min_tiles: int,
    target: float = BRIGHT_TARGET_LUMA,
) -> tuple[np.ndarray, dict[str, float]]:
    """Boolean mask over descriptor ids that keeps the cleanest neutral-white tiles.

    Views outside the luma range, with strong overall chroma (cream, yellow or green) or a
    blotchy pixel distribution (cloud) are dropped. The rest score the sum of how far their
    luma is from ``target``, their chroma and their pixel std (each in its own scale); the best
    ``max_tiles`` distinct physical tiles survive (never fewer than ``min_tiles``, relaxing the
    hard limits if too few pass), keeping every view of theirs at least as good as the last
    tile admitted. Everything that is not a solid-bright view stays allowed.
    """
    allowed = np.ones(index.descriptor_count, dtype=np.bool_)
    descriptors = tones.bright_descriptors
    empty = {"tiles": 0, "views": 0, "luma": 0.0, "luma_min": 0.0, "luma_max": 0.0, "luma_std": 0.0,
             "chroma": 0.0, "pixel_std": 0.0, "dropped_views": 0}
    if len(descriptors) == 0:
        return allowed, empty
    stats = [tones.stats(int(d)) for d in descriptors]
    luma = np.asarray([s.luma for s in stats])
    pixel_std = np.asarray([s.luma_std for s in stats])
    chroma = np.ptp(np.stack([s.mean_rgb for s in stats]), axis=1)
    physical = index.physical_indices[descriptors]
    score = np.abs(luma - target) / LUMA_SCALE + chroma / CHROMA_SCALE + pixel_std / STD_SCALE
    eligible = (luma >= LUMA_RANGE[0]) & (luma <= LUMA_RANGE[1]) & (chroma <= MAX_CHROMA) & (pixel_std <= MAX_LUMA_STD)
    if len(set(physical[eligible].tolist())) < min_tiles:
        eligible = np.ones(len(descriptors), dtype=bool)  # too few clean tiles: rank everything instead
    wanted = max(max_tiles, min_tiles)
    seen: list[int] = []
    cutoff = float(score[eligible].max())
    for position in np.argsort(np.where(eligible, score, np.inf), kind="stable"):
        if not eligible[position]:
            break
        if int(physical[position]) not in seen:
            seen.append(int(physical[position]))
        if len(seen) == wanted:
            cutoff = float(score[position])
            break
    keep = eligible & (score <= cutoff)
    allowed[descriptors[~keep]] = False
    return allowed, {
        "tiles": float(len(set(physical[keep].tolist()))),
        "views": float(keep.sum()),
        "luma": float(luma[keep].mean()),
        "luma_min": float(luma[keep].min()),
        "luma_max": float(luma[keep].max()),
        "luma_std": float(luma[keep].std()),
        "chroma": float(chroma[keep].mean()),
        "pixel_std": float(pixel_std[keep].mean()),
        "dropped_views": float((~keep).sum()),
    }
