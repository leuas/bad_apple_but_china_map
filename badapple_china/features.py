from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

LUMINANCE_LOW = 20.0
LUMINANCE_HIGH = 235.0


def grayscale_16(image: Image.Image) -> np.ndarray:
    gray = ImageOps.grayscale(image)
    return np.asarray(gray.resize((16, 16), Image.Resampling.LANCZOS), dtype=np.float32)


def _d4_variants(pixels: np.ndarray) -> list[np.ndarray]:
    """Return identity plus the seven rotations/reflections of a square array."""
    flipped = np.fliplr(pixels)
    return [
        np.ascontiguousarray(np.rot90(pixels, turns)) for turns in range(4)
    ] + [
        np.ascontiguousarray(np.rot90(flipped, turns)) for turns in range(4)
    ]


def build_features(data_dir: Path, output: Path, augment_d4: bool = False) -> Path:
    db = sqlite3.connect(data_dir / "catalog.sqlite3")
    db.row_factory = sqlite3.Row
    rows = db.execute(
        """SELECT id, image_path, lon, lat, province, elevation_m
           FROM tiles WHERE status='downloaded' AND elevation_m IS NOT NULL ORDER BY id"""
    ).fetchall()
    if not rows:
        raise RuntimeError("no downloaded tiles with elevation; run scrape first")

    raw: list[np.ndarray] = []
    valid: list[sqlite3.Row] = []
    for number, row in enumerate(rows, 1):
        try:
            with Image.open(data_dir / row["image_path"]) as image:
                raw.append(grayscale_16(image.convert("RGB")))
            valid.append(row)
        except (OSError, ValueError) as exc:
            print(f"skip corrupt tile {row['id']}: {exc}")
        if number % 1000 == 0:
            print(f"features read {number:,}/{len(rows):,}", flush=True)
    pixels = np.stack(raw)
    means = np.mean(pixels, axis=(1, 2))
    p10 = np.percentile(pixels, 10.0, axis=(1, 2))
    p90 = np.percentile(pixels, 90.0, axis=(1, 2))
    keep = (means < 70.0) | (means > 180.0) | ((p90 - p10) > 85.0)
    kept_pixels = pixels[keep]
    kept_rows = [row for row, accepted in zip(valid, keep) if accepted]
    if not kept_rows:
        raise RuntimeError("bimodal contrast filter rejected every downloaded tile")

    if augment_d4:
        descriptor_pixels = np.empty((len(kept_pixels) * 8, 16, 16), dtype=np.float32)
        for tile_number, tile in enumerate(kept_pixels):
            descriptor_pixels[tile_number * 8 : (tile_number + 1) * 8] = _d4_variants(tile)
        metadata_indices = np.repeat(np.arange(len(kept_rows)), 8)
        transforms = np.tile(np.arange(8, dtype=np.uint8), len(kept_rows))
    else:
        descriptor_pixels = kept_pixels
        metadata_indices = np.arange(len(kept_rows))
        transforms = np.zeros(len(kept_rows), dtype=np.uint8)
    features = np.clip(
        (descriptor_pixels - LUMINANCE_LOW) / (LUMINANCE_HIGH - LUMINANCE_LOW),
        0.0,
        1.0,
    ).reshape(len(descriptor_pixels), -1).astype(np.float32)

    def metadata(name: str, dtype=None) -> np.ndarray:
        values = np.asarray([row[name] for row in kept_rows], dtype=dtype)
        return values[metadata_indices]

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        features=features,
        tile_ids=metadata("id", np.int64),
        paths=metadata("image_path"),
        lons=metadata("lon", np.float64),
        lats=metadata("lat", np.float64),
        provinces=metadata("province"),
        elevations=metadata("elevation_m", np.float32),
        transforms=transforms,
        contrast=np.asarray([LUMINANCE_LOW, LUMINANCE_HIGH], dtype=np.float32),
        base_tile_count=np.asarray([len(kept_rows)], dtype=np.int64),
        augment_d4=np.asarray([augment_d4], dtype=np.bool_),
        schema_version=np.asarray([2], dtype=np.int64),
    )
    rejected = len(valid) - len(kept_rows)
    suffix = f"; D4 -> {len(features):,} descriptors" if augment_d4 else ""
    print(
        f"indexed {len(kept_rows):,}/{len(valid):,} tiles after bimodal filtering "
        f"({rejected:,} rejected); fixed luminance {LUMINANCE_LOW:.0f}..{LUMINANCE_HIGH:.0f}{suffix}; {output}"
    )
    return output
