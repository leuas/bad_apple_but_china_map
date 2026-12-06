from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def grayscale_16(image: Image.Image) -> np.ndarray:
    gray = ImageOps.grayscale(image)
    return np.asarray(gray.resize((16, 16), Image.Resampling.LANCZOS), dtype=np.float32)


def build_features(data_dir: Path, output: Path) -> Path:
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
    low, high = (float(x) for x in np.percentile(pixels, [2.0, 98.0]))
    if high - low < 1.0:
        raise RuntimeError("satellite library has no usable global contrast range")
    features = np.clip((pixels - low) / (high - low), 0.0, 1.0).reshape(len(valid), -1).astype(np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        features=features,
        tile_ids=np.asarray([r["id"] for r in valid], dtype=np.int64),
        paths=np.asarray([r["image_path"] for r in valid]),
        lons=np.asarray([r["lon"] for r in valid], dtype=np.float64),
        lats=np.asarray([r["lat"] for r in valid], dtype=np.float64),
        provinces=np.asarray([r["province"] for r in valid]),
        elevations=np.asarray([r["elevation_m"] for r in valid], dtype=np.float32),
        contrast=np.asarray([low, high], dtype=np.float32),
    )
    print(f"indexed {len(valid):,} tiles; global stretch {low:.1f}..{high:.1f}; {output}")
    return output
