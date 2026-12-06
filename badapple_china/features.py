from __future__ import annotations

import io
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

LUMINANCE_LOW = 0.0
LUMINANCE_HIGH = 255.0
CROP_SIZE = 160
CROP_OFFSETS = (0, 48, 96)
SCHEMA_VERSION = 6
CLASS_NAMES = ("rejected", "solid_dark", "solid_bright", "edge")
DARK, BRIGHT, EDGE = 1, 2, 3
CHROMA_CAP = 22.0
DEFAULT_BINARY_THRESHOLD = 128.0
MIN_TEXTURE_STD = 4.0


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
        bright = (mean > 178.0) & (std < 32.0) & ~dark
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


def extract_tile_views(data: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Return the full view plus nine shifted crops for tiles with useful extremes.

    Besides the 16x16 views and crop numbers, returns each view's chroma
    (max - min of its mean R, G, B on 0..255) and native-resolution grayscale texture std.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            rgb = image.convert("RGB")
    except (OSError, ValueError):
        return None
    gray = rgb.convert("L")

    def chroma(box: tuple[int, int, int, int]) -> float:
        small = np.asarray(rgb.crop(box).resize((16, 16), Image.Resampling.BOX), dtype=np.float32)
        channel_means = small.reshape(-1, 3).mean(axis=0)
        return float(channel_means.max() - channel_means.min())

    def texture(box: tuple[int, int, int, int]) -> float:
        return float(np.asarray(gray.crop(box), dtype=np.float32).std())

    views = [_gray16(gray)]
    chromas = [chroma(crop_box(0, rgb.width))]
    textures = [texture(crop_box(0, rgb.width))]
    crops = [0]
    p05, p95 = np.percentile(views[0], [5.0, 95.0])
    if p05 < 70.0 or p95 > 165.0:
        for crop in range(1, 10):
            box = crop_box(crop, rgb.width)
            views.append(_gray16(gray.crop(box)))
            chromas.append(chroma(box))
            textures.append(texture(box))
            crops.append(crop)
    return (
        np.stack(views),
        np.asarray(crops, dtype=np.uint8),
        np.asarray(chromas, dtype=np.float32),
        np.asarray(textures, dtype=np.float32),
    )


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
) -> tuple[list[sqlite3.Row], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read every tile once; return rows, views, view->row, crops, chroma, and texture std."""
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
    chroma_blocks: list[np.ndarray] = []
    texture_blocks: list[np.ndarray] = []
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
                views, crops, chroma, texture = extracted
                view_blocks.append(views)
                crop_blocks.append(crops)
                chroma_blocks.append(chroma)
                texture_blocks.append(texture)
                row_blocks.append(np.full(len(views), len(valid_rows), dtype=np.int32))
                valid_rows.append(row)
            progress.update(len(batch))
    db.close()
    return (
        valid_rows,
        np.concatenate(view_blocks),
        np.concatenate(row_blocks),
        np.concatenate(crop_blocks),
        np.concatenate(chroma_blocks),
        np.concatenate(texture_blocks),
    )


def select_neutral_bright(
    candidates: np.ndarray,
    means: np.ndarray,
    chroma: np.ndarray,
    cap: float = CHROMA_CAP,
    maximum: int = 800,
) -> tuple[np.ndarray, int]:
    """Keep neutral-white solid views whose RGB channel spread is below ``cap``.

    Returns the selected indices (whitest first, trimmed to ``maximum``) and the number
    of views that passed the chroma filter. There is no relaxation: a tinted tile is
    never admitted just because the library is small.
    """
    if len(candidates) == 0:
        return candidates, 0
    passing = candidates[chroma[candidates] < cap]
    score = means[passing] - 2.0 * chroma[passing]
    ranked = passing[np.argsort(-score, kind="stable")]
    return np.sort(ranked[:maximum]), len(passing)


def select_views(
    classes: np.ndarray,
    means: np.ndarray,
    chroma: np.ndarray,
    texture: np.ndarray,
    dark_views: int = 1500,
    bright_views: int = 800,
    min_texture: float = MIN_TEXTURE_STD,
) -> tuple[np.ndarray, dict[str, float]]:
    """Keep the darkest dark views, neutral-white bright views, and every edge view.

    Solid views whose native texture std is below ``min_texture`` (blank cloud or
    missing-imagery tiles) are excluded before any ranking.
    """
    textured = texture >= min_texture
    dark_all = np.flatnonzero(classes == DARK)
    bright_all = np.flatnonzero(classes == BRIGHT)
    dark_pool = dark_all[textured[dark_all]]
    bright_pool = bright_all[textured[bright_all]]
    darkest = dark_pool[np.argsort(means[dark_pool], kind="stable")[:dark_views]]
    bright, strict = select_neutral_bright(bright_pool, means, chroma, maximum=bright_views)
    edge = np.flatnonzero(classes == EDGE)
    info = {
        "bright_chroma_passes": float(strict),
        "textureless_dark_excluded": float(len(dark_all) - len(dark_pool)),
        "textureless_bright_excluded": float(len(bright_all) - len(bright_pool)),
    }
    return np.sort(np.concatenate([darkest, bright, edge])), info


def write_feature_bundle(
    output: Path,
    views: np.ndarray,
    kinds: np.ndarray,
    metadata: dict[str, np.ndarray],
    physical_tiles: int,
    augment_d4: bool = True,
    binary_threshold: float = DEFAULT_BINARY_THRESHOLD,
) -> None:
    """Persist base views. Edge views expand 8x at load; solid views remain 1x."""
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        views=np.asarray(views, dtype=np.uint8).reshape(len(views), 256),
        kinds=np.asarray(kinds, dtype=np.uint8),
        augment_d4=np.asarray([augment_d4], dtype=np.bool_),
        contrast=np.asarray([LUMINANCE_LOW, LUMINANCE_HIGH], dtype=np.float32),
        base_tile_count=np.asarray([physical_tiles], dtype=np.int64),
        binary_threshold=np.asarray([binary_threshold], dtype=np.float32),
        schema_version=np.asarray([SCHEMA_VERSION], dtype=np.int64),
        **metadata,
    )


def _print_pool(title: str, classes: np.ndarray, total_views: int, tiles: int) -> dict[str, int]:
    counts = {name: int(np.sum(classes == code)) for code, name in enumerate(CLASS_NAMES)}
    print(f"{title}: tiles={tiles:,} views={total_views:,}")
    for name in ("solid_dark", "solid_bright", "edge", "rejected"):
        print(f"  {name}={counts[name]:,}")
    return counts


def _print_chroma(classes: np.ndarray, chroma: np.ndarray) -> None:
    bright = np.flatnonzero(classes == BRIGHT)
    if len(bright) == 0:
        print("chroma: no solid-bright candidates")
        return
    values = chroma[bright]
    quantiles = np.percentile(values, [5, 25, 50, 75, 95])
    print(
        "solid-bright RGB-spread (max-min of mean R,G,B) percentiles (5/25/50/75/95): "
        + " / ".join(f"{value:.1f}" for value in quantiles)
    )
    for cap in (8.0, 12.0, 16.0, 22.0, 30.0):
        print(f"  chroma < {cap:>4.0f}: {int(np.sum(values < cap)):,} of {len(values):,}")


def _print_selection_info(info: dict[str, float]) -> None:
    print(
        f"neutral-bright (chroma<{CHROMA_CAP:.0f}) passes={int(info['bright_chroma_passes']):,}; "
        f"textureless (std<{MIN_TEXTURE_STD:.0f}) excluded: dark={int(info['textureless_dark_excluded']):,}, "
        f"bright={int(info['textureless_bright_excluded']):,}"
    )


def diagnose_catalog(data_dir: Path) -> dict[str, int]:
    rows, views, _, _, chroma, texture = collect_views(data_dir)
    classes, means, _ = classify_views(views)
    counts = _print_pool("candidate view pool", classes, len(views), len(rows))
    _print_chroma(classes, chroma)
    selected, info = select_views(classes, means, chroma, texture)
    _print_selection_info(info)
    return counts


def build_features(
    data_dir: Path,
    output: Path,
    augment_d4: bool = True,
    dark_views: int = 1500,
    bright_views: int = 800,
) -> Path:
    rows, views, view_rows, view_crops, chroma, texture = collect_views(data_dir)
    classes, means, _ = classify_views(views)
    _print_pool("candidate view pool", classes, len(views), len(rows))
    _print_chroma(classes, chroma)
    selected, info = select_views(classes, means, chroma, texture, dark_views, bright_views)
    if len(selected) == 0:
        raise RuntimeError("strict view filter rejected every downloaded tile")
    _print_selection_info(info)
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
        "chroma": chroma[selected],
        "texture": texture[selected],
    }
    physical = len(set(metadata["tile_ids"].tolist()))
    selected_classes, selected_means = classes[selected], means[selected]
    if np.any(selected_classes == DARK) and np.any(selected_classes == BRIGHT):
        dark_mean = float(selected_means[selected_classes == DARK].mean())
        bright_mean = float(selected_means[selected_classes == BRIGHT].mean())
        threshold = (dark_mean + bright_mean) / 2.0
        print(
            f"binary threshold: mean solid_dark {dark_mean:.1f}, mean solid_bright {bright_mean:.1f} "
            f"-> midpoint {threshold:.1f}"
        )
    else:
        threshold = DEFAULT_BINARY_THRESHOLD
        print(f"binary threshold: default {threshold:.1f} (needs both solid classes)")
    write_feature_bundle(output, views[selected], classes[selected], metadata, physical, augment_d4, threshold)
    selected_counts = _print_pool("selected base views", classes[selected], len(selected), physical)
    multiplier = 8 if augment_d4 else 1
    descriptors = selected_counts["solid_dark"] + selected_counts["solid_bright"] + selected_counts["edge"] * multiplier
    print(
        f"indexed {descriptors:,} descriptors from {physical:,} physical tiles "
        f"(solids 1x, edges D4={'on' if augment_d4 else 'off'}); luminance {LUMINANCE_LOW:.0f}..{LUMINANCE_HIGH:.0f}; {output}"
    )
    return output
