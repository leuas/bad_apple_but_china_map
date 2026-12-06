from __future__ import annotations

import io
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

LUMINANCE_LOW = 25.0
LUMINANCE_HIGH = 195.0
CROP_SIZE = 160
CROP_OFFSETS = (0, 48, 96)
SCHEMA_VERSION = 4
CLASS_NAMES = ("rejected", "solid_dark", "solid_bright", "edge")
DARK, BRIGHT, EDGE = 1, 2, 3


def crop_box(crop: int, size: int = 256) -> tuple[int, int, int, int]:
    """Crop 0 is the full tile; crops 1..9 are the 3x3 grid of 160 px windows."""
    if crop == 0:
        return 0, 0, size, size
    scale = size / 256.0
    column = CROP_OFFSETS[(crop - 1) % 3]
    row = CROP_OFFSETS[(crop - 1) // 3]
    left, top = round(column * scale), round(row * scale)
    side = round(CROP_SIZE * scale)
    return left, top, left + side, top + side


def d4_variants(views: np.ndarray) -> np.ndarray:
    """Expand (n, 16, 16) to (n * 8, 16, 16): rotations, then flipped rotations."""
    flipped = np.flip(views, axis=2)
    variants = [np.rot90(views, turns, axes=(1, 2)) for turns in range(4)]
    variants += [np.rot90(flipped, turns, axes=(1, 2)) for turns in range(4)]
    stacked = np.stack(variants, axis=1)
    return np.ascontiguousarray(stacked.reshape(len(views) * 8, 16, 16))


def classify_views(views: np.ndarray, chunk: int = 50_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify raw 0..255 16x16 views; returns class codes, mean, and p95-p05."""
    views = np.asarray(views).reshape(-1, 256)
    classes = np.zeros(len(views), dtype=np.uint8)
    means = np.empty(len(views), dtype=np.float32)
    spreads = np.empty(len(views), dtype=np.float32)
    for start in range(0, len(views), chunk):
        block = views[start : start + chunk].astype(np.float32)
        mean = block.mean(axis=1)
        std = block.std(axis=1)
        p05, p95 = np.percentile(block, [5.0, 95.0], axis=1)
        spread = p95 - p05
        dark = (mean < 60.0) & (std < 30.0)
        bright = (mean > 180.0) & (std < 32.0) & ~dark
        edge = (spread > 65.0) & ~dark & ~bright
        code = np.zeros(len(block), dtype=np.uint8)
        code[dark], code[bright], code[edge] = DARK, BRIGHT, EDGE
        classes[start : start + len(block)] = code
        means[start : start + len(block)] = mean
        spreads[start : start + len(block)] = spread
    return classes, means, spreads


def classify_tile(pixels: np.ndarray) -> str | None:
    code = int(classify_views(np.asarray(pixels).reshape(1, 256))[0][0])
    return CLASS_NAMES[code] if code else None


def _gray16(gray: Image.Image) -> np.ndarray:
    return np.asarray(gray.resize((16, 16), Image.Resampling.LANCZOS), dtype=np.uint8)


def extract_tile_views(data: bytes) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the full-tile view and, for tiles with useful extremes, nine shifted crops."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            gray = image.convert("L")
    except (OSError, ValueError):
        return None
    views = [_gray16(gray)]
    crops = [0]
    p05, p95 = np.percentile(views[0], [5.0, 95.0])
    if p05 < 70.0 or p95 > 165.0:
        for crop in range(1, 10):
            views.append(_gray16(gray.crop(crop_box(crop, gray.width))))
            crops.append(crop)
    return np.stack(views), np.asarray(crops, dtype=np.uint8)


def _tile_bytes(db: sqlite3.Connection, row: sqlite3.Row, data_dir: Path) -> bytes:
    path = data_dir / row["image_path"] if row["image_path"] else None
    if path is not None and path.is_file():
        return path.read_bytes()
    blob = db.execute("SELECT image_blob FROM tiles WHERE id=?", (row["id"],)).fetchone()[0]
    if blob is None:
        raise FileNotFoundError(f"tile {row['id']} has neither cached path nor JPEG BLOB")
    return bytes(blob)


def collect_views(
    data_dir: Path, workers: int | None = None
) -> tuple[list[sqlite3.Row], np.ndarray, np.ndarray, np.ndarray]:
    """Read every tile once and return rows plus raw views, view->row indices, and crop numbers."""
    db = sqlite3.connect(data_dir / "catalog.sqlite3")
    db.row_factory = sqlite3.Row
    rows = db.execute(
        """SELECT id, image_path, lon, lat, province, elevation_m
           FROM tiles WHERE status='downloaded' AND elevation_m IS NOT NULL ORDER BY id"""
    ).fetchall()
    if not rows:
        raise RuntimeError("no downloaded tiles with elevation; run scrape first")
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    valid_rows: list[sqlite3.Row] = []
    view_blocks: list[np.ndarray] = []
    row_blocks: list[np.ndarray] = []
    crop_blocks: list[np.ndarray] = []
    batch_size = 1000
    with ProcessPoolExecutor(max_workers=workers) as pool, tqdm(
        total=len(rows), desc="Extracting tile views", unit="tile", dynamic_ncols=True, mininterval=1.0
    ) as progress:
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            payloads = [_tile_bytes(db, row, data_dir) for row in batch]
            for row, extracted in zip(batch, pool.map(extract_tile_views, payloads, chunksize=25)):
                if extracted is None:
                    print(f"skip corrupt tile {row['id']}")
                    continue
                views, crops = extracted
                view_blocks.append(views)
                crop_blocks.append(crops)
                row_blocks.append(np.full(len(views), len(valid_rows), dtype=np.int32))
                valid_rows.append(row)
            progress.update(len(batch))
    db.close()
    return (
        valid_rows,
        np.concatenate(view_blocks),
        np.concatenate(row_blocks),
        np.concatenate(crop_blocks),
    )


def _diverse_pick(views: np.ndarray, indices: np.ndarray, count: int, order: np.ndarray, rng) -> np.ndarray:
    """Round-robin across coarse 4x4 shape signatures so a shape family cannot dominate."""
    if count >= len(indices):
        return indices
    blocks = views[indices].reshape(len(indices), 4, 4, 4, 4).astype(np.float32).mean(axis=(2, 4))
    levels = np.clip((blocks // 64).astype(np.int64), 0, 3).reshape(len(indices), 16)
    keys = levels @ (4 ** np.arange(16, dtype=np.int64))
    by_group = np.lexsort((order, keys))
    sorted_keys = keys[by_group]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_keys)) + 1]
    group_of = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(sorted_keys)]))
    rank = np.arange(len(sorted_keys)) - starts[group_of]
    tiebreak = rng.random(len(rank))
    chosen = np.lexsort((tiebreak, rank))[:count]
    return indices[by_group[chosen]]


def select_views(
    views: np.ndarray,
    classes: np.ndarray,
    means: np.ndarray,
    spreads: np.ndarray,
    budget: int,
    seed: int = 2025,
) -> np.ndarray:
    """Cap the base-view count while preserving bright tiles and edge-shape diversity."""
    rng = np.random.default_rng(seed)
    pools = {code: np.flatnonzero(classes == code) for code in (DARK, BRIGHT, EDGE)}
    take = {
        BRIGHT: min(len(pools[BRIGHT]), int(budget * 0.25)),
        DARK: min(len(pools[DARK]), int(budget * 0.15)),
    }
    take[EDGE] = min(len(pools[EDGE]), budget - take[BRIGHT] - take[DARK])
    leftover = budget - sum(take.values())
    for code in (BRIGHT, DARK, EDGE):
        extra = min(leftover, len(pools[code]) - take[code])
        take[code] += extra
        leftover -= extra
    orders = {
        BRIGHT: -means[pools[BRIGHT]],
        DARK: rng.random(len(pools[DARK])),
        EDGE: -spreads[pools[EDGE]],
    }
    selected = [
        _diverse_pick(views, pools[code], take[code], orders[code], rng) for code in (DARK, BRIGHT, EDGE)
    ]
    return np.sort(np.concatenate(selected))


def write_feature_bundle(
    output: Path,
    views: np.ndarray,
    metadata: dict[str, np.ndarray],
    augment_d4: bool,
    physical_tiles: int,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        views=np.asarray(views, dtype=np.uint8).reshape(len(views), 256),
        augment_d4=np.asarray([augment_d4], dtype=np.bool_),
        contrast=np.asarray([LUMINANCE_LOW, LUMINANCE_HIGH], dtype=np.float32),
        base_tile_count=np.asarray([physical_tiles], dtype=np.int64),
        schema_version=np.asarray([SCHEMA_VERSION], dtype=np.int64),
        **metadata,
    )


def _print_pool(title: str, classes: np.ndarray, total_views: int, tiles: int) -> dict[str, int]:
    counts = {name: int(np.sum(classes == code)) for code, name in enumerate(CLASS_NAMES)}
    print(f"{title}: tiles={tiles:,} views={total_views:,}")
    for name in ("solid_dark", "solid_bright", "edge", "rejected"):
        print(f"  {name}={counts[name]:,}")
    return counts


def diagnose_catalog(data_dir: Path) -> dict[str, int]:
    rows, views, _, _ = collect_views(data_dir)
    classes, _, _ = classify_views(views)
    return _print_pool("candidate view pool", classes, len(views), len(rows))


def build_features(
    data_dir: Path,
    output: Path,
    augment_d4: bool = True,
    max_descriptors: int = 500_000,
) -> Path:
    rows, views, view_rows, view_crops = collect_views(data_dir)
    classes, means, spreads = classify_views(views)
    _print_pool("candidate view pool", classes, len(views), len(rows))
    multiplier = 8 if augment_d4 else 1
    selected = select_views(views, classes, means, spreads, max(1, max_descriptors // multiplier))
    if len(selected) == 0:
        raise RuntimeError("strict view filter rejected every downloaded tile")
    selected_rows = view_rows[selected]

    def column(name: str, dtype=None) -> np.ndarray:
        return np.asarray([row[name] for row in rows], dtype=dtype)[selected_rows]

    metadata = {
        "tile_ids": column("id", np.int64),
        "paths": column("image_path"),
        "lons": column("lon", np.float64),
        "lats": column("lat", np.float64),
        "provinces": column("province"),
        "elevations": column("elevation_m", np.float32),
        "crops": view_crops[selected],
        "tile_classes": np.asarray(CLASS_NAMES)[classes[selected]],
    }
    physical = len(set(metadata["tile_ids"].tolist()))
    write_feature_bundle(output, views[selected], metadata, augment_d4, physical)
    _print_pool("selected base views", classes[selected], len(selected), physical)
    print(
        f"indexed {len(selected) * multiplier:,} descriptors from {physical:,} physical tiles "
        f"(D4={'on' if augment_d4 else 'off'}); luminance {LUMINANCE_LOW:.0f}..{LUMINANCE_HIGH:.0f}; {output}"
    )
    return output
