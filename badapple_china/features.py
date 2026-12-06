from __future__ import annotations

import io
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

LUMINANCE_LOW = 35.0
LUMINANCE_HIGH = 195.0
CROP_SIZE = 160
CROP_OFFSETS = (0, 48, 96)
SCHEMA_VERSION = 5
CLASS_NAMES = ("rejected", "solid_dark", "solid_bright", "edge")
DARK, BRIGHT, EDGE = 1, 2, 3
WARMTH_CAP = 16.0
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

    Besides the 16x16 views and crop numbers, returns each view's warmth
    (mean(R) - mean(B), 0..255) and native-resolution grayscale texture std.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            rgb = image.convert("RGB")
    except (OSError, ValueError):
        return None
    gray = rgb.convert("L")

    def warmth(box: tuple[int, int, int, int]) -> float:
        small = np.asarray(rgb.crop(box).resize((16, 16), Image.Resampling.BOX), dtype=np.float32)
        return float(small[..., 0].mean() - small[..., 2].mean())

    def texture(box: tuple[int, int, int, int]) -> float:
        return float(np.asarray(gray.crop(box), dtype=np.float32).std())

    views = [_gray16(gray)]
    warmths = [warmth(crop_box(0, rgb.width))]
    textures = [texture(crop_box(0, rgb.width))]
    crops = [0]
    p05, p95 = np.percentile(views[0], [5.0, 95.0])
    if p05 < 70.0 or p95 > 165.0:
        for crop in range(1, 10):
            box = crop_box(crop, rgb.width)
            views.append(_gray16(gray.crop(box)))
            warmths.append(warmth(box))
            textures.append(texture(box))
            crops.append(crop)
    return (
        np.stack(views),
        np.asarray(crops, dtype=np.uint8),
        np.asarray(warmths, dtype=np.float32),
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
    """Read every tile once; return rows, views, view->row, crops, warmth, and texture std."""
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
    warmth_blocks: list[np.ndarray] = []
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
                views, crops, warmth, texture = extracted
                view_blocks.append(views)
                crop_blocks.append(crops)
                warmth_blocks.append(warmth)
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
        np.concatenate(warmth_blocks),
        np.concatenate(texture_blocks),
    )


def select_neutral_bright(
    candidates: np.ndarray,
    means: np.ndarray,
    warmth: np.ndarray,
    cap: float = WARMTH_CAP,
    minimum: int = 400,
    relaxed_count: int = 600,
    maximum: int = 800,
) -> tuple[np.ndarray, float, int]:
    """Choose neutral-white solid views; returns indices, effective warmth cap, and strict passes.

    Views must satisfy warmth < cap. If fewer than ``minimum`` do, the cap is raised
    just far enough to admit ``relaxed_count`` views. Survivors are ranked by whiteness
    minus a warmth penalty and trimmed to ``maximum``.
    """
    if len(candidates) == 0:
        return candidates, cap, 0
    candidate_warmth = warmth[candidates]
    strict = int(np.sum(candidate_warmth < cap))
    effective_cap = cap
    if strict < minimum:
        take = min(relaxed_count, len(candidates))
        effective_cap = float(np.sort(candidate_warmth)[take - 1])
        keep = candidate_warmth <= effective_cap
    else:
        keep = candidate_warmth < cap
    kept = candidates[keep]
    score = means[kept] - 4.0 * np.abs(warmth[kept])
    ranked = kept[np.argsort(-score, kind="stable")]
    return np.sort(ranked[:maximum]), effective_cap, strict


def select_views(
    classes: np.ndarray,
    means: np.ndarray,
    warmth: np.ndarray,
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
    bright, cap, strict = select_neutral_bright(bright_pool, means, warmth, maximum=bright_views)
    edge = np.flatnonzero(classes == EDGE)
    info = {
        "warmth_cap": cap,
        "bright_strict_passes": float(strict),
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
        schema_version=np.asarray([SCHEMA_VERSION], dtype=np.int64),
        **metadata,
    )


def _print_pool(title: str, classes: np.ndarray, total_views: int, tiles: int) -> dict[str, int]:
    counts = {name: int(np.sum(classes == code)) for code, name in enumerate(CLASS_NAMES)}
    print(f"{title}: tiles={tiles:,} views={total_views:,}")
    for name in ("solid_dark", "solid_bright", "edge", "rejected"):
        print(f"  {name}={counts[name]:,}")
    return counts


def _print_warmth(classes: np.ndarray, warmth: np.ndarray, means: np.ndarray) -> None:
    bright = np.flatnonzero(classes == BRIGHT)
    if len(bright) == 0:
        print("warmth: no solid-bright candidates")
        return
    values = warmth[bright]
    quantiles = np.percentile(values, [5, 25, 50, 75, 95])
    print(
        "solid-bright R-B warmth percentiles (5/25/50/75/95): "
        + " / ".join(f"{value:.1f}" for value in quantiles)
    )
    for cap in (8.0, 12.0, 16.0, 20.0, 30.0):
        print(f"  warmth < {cap:>4.0f}: {int(np.sum(values < cap)):,} of {len(values):,}")


def _print_selection_info(info: dict[str, float]) -> None:
    print(
        f"neutral-bright strict passes={int(info['bright_strict_passes']):,}; effective warmth cap={info['warmth_cap']:.1f}; "
        f"textureless (std<{MIN_TEXTURE_STD:.0f}) excluded: dark={int(info['textureless_dark_excluded']):,}, "
        f"bright={int(info['textureless_bright_excluded']):,}"
    )


def diagnose_catalog(data_dir: Path) -> dict[str, int]:
    rows, views, _, _, warmth, texture = collect_views(data_dir)
    classes, means, _ = classify_views(views)
    counts = _print_pool("candidate view pool", classes, len(views), len(rows))
    _print_warmth(classes, warmth, means)
    selected, info = select_views(classes, means, warmth, texture)
    _print_selection_info(info)
    return counts


def build_features(
    data_dir: Path,
    output: Path,
    augment_d4: bool = True,
    dark_views: int = 1500,
    bright_views: int = 800,
) -> Path:
    rows, views, view_rows, view_crops, warmth, texture = collect_views(data_dir)
    classes, means, _ = classify_views(views)
    _print_pool("candidate view pool", classes, len(views), len(rows))
    _print_warmth(classes, warmth, means)
    selected, info = select_views(classes, means, warmth, texture, dark_views, bright_views)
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
        "warmth": warmth[selected],
        "texture": texture[selected],
    }
    physical = len(set(metadata["tile_ids"].tolist()))
    write_feature_bundle(output, views[selected], classes[selected], metadata, physical, augment_d4)
    selected_counts = _print_pool("selected base views", classes[selected], len(selected), physical)
    multiplier = 8 if augment_d4 else 1
    descriptors = selected_counts["solid_dark"] + selected_counts["solid_bright"] + selected_counts["edge"] * multiplier
    print(
        f"indexed {descriptors:,} descriptors from {physical:,} physical tiles "
        f"(solids 1x, edges D4={'on' if augment_d4 else 'off'}); luminance {LUMINANCE_LOW:.0f}..{LUMINANCE_HIGH:.0f}; {output}"
    )
    return output
