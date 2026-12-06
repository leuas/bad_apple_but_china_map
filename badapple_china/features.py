from __future__ import annotations

import io
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from math import cos, radians, sin
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

LUMINANCE_LOW = 0.0
LUMINANCE_HIGH = 255.0
CROP_SIZE = 160
CROP_OFFSETS = (0, 48, 96)
SCHEMA_VERSION = 9
CLASS_NAMES = ("rejected", "solid_dark", "solid_bright", "edge")
DARK, BRIGHT, EDGE = 1, 2, 3

# Realistic-Earth target range for the black/white silhouette, and the fixed binary threshold.
TARGET_LOW = 35.0
TARGET_HIGH = 205.0
BINARY_THRESHOLD = 120.0

# Solid-bright pool: neutral colour with a mean away from blown-out white.
BRIGHT_MEAN_RANGE = (170.0, 232.0)
CHROMA_CAP = 26.0
MIN_TEXTURE_STD = 4.0

# Source-artifact filters evaluated on each view's native-resolution grayscale crop.
CLIP_HIGH, CLIP_LOW = 248, 6
CLIP_FRACTION = 0.15
LAPLACIAN_MIN = 12.0
SEAM_JUMP = 10.0
SEAM_SPAN = 0.45  # a sharp straight step over this share of a row/column marks a seam
VOID_LINE_FRACTION = 0.9  # a row/column this black or white marks a nodata strip

# Stage-2 fine geometry. Windows are cut from the full 256 px parent tile, rotated about the
# view centre, and cached as 36x36 patches whose central 32x32 is the scored window; the
# 2 px pad lets the matcher slide the window by -2/0/+2 patch pixels (about +/-10 px).
FINE_ANGLES = tuple(float(a) for a in np.arange(-37.5, 37.6, 7.5))
FINE_PATCH = 32
FINE_PAD = 2
FINE_EXT = FINE_PATCH + 2 * FINE_PAD
FINE_SHIFTS = (-FINE_PAD, 0, FINE_PAD)
FINE_CAP = 180  # nominal central window side in tile pixels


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


def fine_window(crop: int, angle: float, tile_size: int = 256) -> int:
    """Side (tile px) of the extended window for a view rotated by ``angle``.

    Windows are cut from the full parent tile. The side is the largest square whose rotation
    never leaves the tile (capped so its central part is about 180 px, with a 3 px safety
    margin for interpolation), so there are no black corners at any angle; ``crop`` only
    decides where the window is centred (``fine_center``). The scored central window is
    ``side * 32 / 36``.
    """
    theta = radians(abs(angle))
    cap = FINE_CAP * FINE_EXT / FINE_PATCH * tile_size / 256.0
    return int(min(tile_size / (cos(theta) + sin(theta)) - 3.0, cap)) // 2 * 2


def fine_center(crop: int, angle: float, tile_size: int = 256) -> tuple[float, float]:
    """The crop centre, nudged inward just enough that the rotated window stays inside the tile."""
    left, top, right, bottom = crop_box(crop, tile_size)
    theta = radians(abs(angle))
    half = fine_window(crop, angle, tile_size) / 2.0 * (cos(theta) + sin(theta)) + 1.5
    centre_x, centre_y = (left + right) / 2.0, (top + bottom) / 2.0
    return min(max(centre_x, half), tile_size - half), min(max(centre_y, half), tile_size - half)


def _rotated_window(image: Image.Image, crop: int, angle: float, side: int, shift_px=(0.0, 0.0), out: int | None = None):
    cx, cy = fine_center(crop, angle, image.width)
    if angle:
        image = image.rotate(angle, resample=Image.Resampling.BICUBIC, center=(cx, cy))
    x0, y0 = round(cx + shift_px[0] - side / 2), round(cy + shift_px[1] - side / 2)
    window = image.crop((x0, y0, x0 + side, y0 + side))
    return window if out is None else window.resize((out, out), Image.Resampling.LANCZOS)


def fine_image(image: Image.Image, crop: int, angle: float, shift: tuple[int, int] = (0, 0)) -> Image.Image:
    """The scored central window (native pixels), rotated about the view centre and slid.

    ``shift`` is in patch pixels (``FINE_SHIFTS``); it is the same window the matcher scored.
    """
    side = fine_window(crop, angle, image.width)
    scale = side / FINE_EXT
    central = round(FINE_PATCH * scale)
    return _rotated_window(image, crop, angle, central, (shift[0] * scale, shift[1] * scale))


def fine_window_seam_span(gray: np.ndarray, crop: int, angle: float) -> float:
    """Seam coverage of the tile-frame square under a stage-2 window.

    A straight mosaic seam in the source is axis-aligned in the tile (or the 45 degree case the
    detector also checks), so it is measured before the window is rotated; rotating it
    would turn the seam oblique, which the detector cannot see, yet it would still show.
    """
    side = fine_window(crop, angle, gray.shape[1])
    cx, cy = fine_center(crop, angle, gray.shape[1])
    x0, y0 = round(cx - side / 2), round(cy - side / 2)
    return seam_span(gray[y0 : y0 + side, x0 : x0 + side])


def fine_extended_patch(gray: Image.Image, crop: int, angle: float) -> np.ndarray:
    """The 36x36 uint8 patch cached for stage 2."""
    side = fine_window(crop, angle, gray.width)
    window = _rotated_window(gray, crop, angle, side, out=FINE_EXT)
    return np.asarray(window, dtype=np.uint8)


def apply_d4(array: np.ndarray, transform: int) -> np.ndarray:
    """D4 transform ``t`` of the trailing two axes (same convention as d4_variants)."""
    if transform >= 4:
        array = np.flip(array, axis=-1)
    return np.rot90(array, transform % 4, axes=(-2, -1))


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
        bright = (mean >= BRIGHT_MEAN_RANGE[0]) & (mean <= BRIGHT_MEAN_RANGE[1]) & (std < 32.0) & ~dark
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


def laplacian_variance(gray: np.ndarray) -> float:
    centre = gray[1:-1, 1:-1]
    laplacian = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * centre
    return float(laplacian.var())


def _seam_share_across_columns(
    gray: np.ndarray, jump: float, valid: np.ndarray | None = None, min_length: int = 0
) -> float:
    """Largest share of a column's pixels with a sharp 1-2 px step of one sign at that column.

    ``valid`` marks real pixels when the columns are sheared diagonals (so they have different
    lengths); columns shorter than ``min_length`` are ignored.
    """
    width = gray.shape[1]
    if width < 12:
        return 0.0
    step = gray[:, 4 : width - 2] - gray[:, 2 : width - 4]
    left = np.abs(gray[:, 2 : width - 4] - gray[:, 0 : width - 6])
    right = np.abs(gray[:, 6:width] - gray[:, 4 : width - 2])
    magnitude = np.abs(step)
    sharp = (magnitude >= jump) & (left <= 0.4 * magnitude) & (right <= 0.4 * magnitude)
    if valid is None:
        length = np.full(width - 6, gray.shape[0])
    else:
        sharp &= valid[:, 0 : width - 6] & valid[:, 2 : width - 4] & valid[:, 4 : width - 2] & valid[:, 6:width]
        length = valid[:, 3 : width - 3].sum(axis=0)
    long_enough = length >= max(min_length, 1)
    share = np.maximum((sharp & (step > 0)).sum(axis=0), (sharp & (step < 0)).sum(axis=0)) / np.maximum(length, 1)
    return float(np.max(np.where(long_enough, share, 0.0), initial=0.0))


def _shear(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shear rows so each 45-degree diagonal (x - y = const) becomes one column."""
    height, width = gray.shape
    columns = np.arange(-(height - 1), width)[None, :] + np.arange(height)[:, None]
    valid = (columns >= 0) & (columns < width)
    return gray[np.arange(height)[:, None], np.clip(columns, 0, width - 1)], valid


def seam_span(gray: np.ndarray, jump: float = SEAM_JUMP) -> float:
    """How much of a line the strongest straight seam covers (0..1).

    Checks columns, rows, and both 45-degree diagonal directions. A diagonal counts only if
    it is at least half the tile side long, so corner stubs cannot register as seams.
    """
    gray = np.asarray(gray, dtype=np.float32)
    best = max(_seam_share_across_columns(gray, jump), _seam_share_across_columns(gray.T, jump))
    for oriented in (gray, gray[:, ::-1]):
        sheared, valid = _shear(oriented)
        best = max(best, _seam_share_across_columns(sheared, jump, valid, min_length=min(gray.shape) // 2))
    return best


def has_mosaic_seam(gray: np.ndarray, jump: float = SEAM_JUMP, span: float = SEAM_SPAN) -> bool:
    return seam_span(gray, jump) >= span


def has_void_strip(gray: np.ndarray) -> bool:
    """True when any row or column is almost entirely pure black/white (Esri nodata border)."""
    gray = np.asarray(gray)
    for mask in (gray <= CLIP_LOW, gray >= 250):
        if (mask.mean(axis=0) >= VOID_LINE_FRACTION).any() or (mask.mean(axis=1) >= VOID_LINE_FRACTION).any():
            return True
    return False


@dataclass
class ViewTable:
    """Every candidate 16x16 view with the per-view quality measurements."""

    rows: list[sqlite3.Row]
    views: np.ndarray
    view_rows: np.ndarray
    crops: np.ndarray
    chroma: np.ndarray
    texture: np.ndarray
    laplacian: np.ndarray
    clip_high: np.ndarray
    clip_low: np.ndarray
    seam_span: np.ndarray
    void: np.ndarray


def _gray16(gray: Image.Image) -> np.ndarray:
    return np.asarray(gray.resize((16, 16), Image.Resampling.LANCZOS), dtype=np.uint8)


def extract_tile_views(data: bytes) -> dict[str, np.ndarray] | None:
    """Return the full view plus nine shifted crops for tiles with useful extremes.

    Besides the 16x16 views and crop numbers this measures, per view: chroma (max - min
    of its mean R, G, B), native grayscale texture std and Laplacian variance, the clipped
    high/low pixel fractions, and whether a straight mosaic seam crosses the crop.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            rgb = image.convert("RGB")
    except (OSError, ValueError):
        return None
    gray = rgb.convert("L")
    boxes = [crop_box(0, rgb.width)]
    first = _gray16(gray)
    p05, p95 = np.percentile(first, [5.0, 95.0])
    if p05 < 70.0 or p95 > 165.0:
        boxes += [crop_box(crop, rgb.width) for crop in range(1, 10)]
    out: dict[str, list] = {key: [] for key in ("views", "crops", "chroma", "texture", "laplacian", "clip_high", "clip_low", "seam_span")}
    # A nodata strip anywhere in the tile taints every view of it: stage-2 windows and
    # rotations read pixels beyond the 160 px crop.
    tile_void = has_void_strip(np.asarray(gray))
    for crop, box in enumerate(boxes):
        view = first if crop == 0 else _gray16(gray.crop(box))
        out["views"].append(view)
        out["crops"].append(crop)
        if classify_views(view.reshape(1, 256))[0][0] == 0:
            # A view that no class would index needs no quality measurements.
            for key in ("chroma", "texture", "laplacian", "clip_high", "clip_low"):
                out[key].append(0.0)
            out["seam_span"].append(0.0)
            continue
        native = np.asarray(gray.crop(box), dtype=np.float32)
        small = np.asarray(rgb.crop(box).resize((16, 16), Image.Resampling.BOX), dtype=np.float32)
        means = small.reshape(-1, 3).mean(axis=0)
        out["chroma"].append(float(means.max() - means.min()))
        out["texture"].append(float(native.std()))
        out["laplacian"].append(laplacian_variance(native))
        out["clip_high"].append(float((native >= CLIP_HIGH).mean()))
        out["clip_low"].append(float((native <= CLIP_LOW).mean()))
        out["seam_span"].append(seam_span(native))
    dtypes = {"views": np.uint8, "crops": np.uint8}
    result = {key: np.asarray(value, dtype=dtypes.get(key, np.float32)) for key, value in out.items()}
    result["void"] = np.full(len(boxes), tile_void, dtype=np.bool_)
    return result


def _tile_bytes(db: sqlite3.Connection, row: sqlite3.Row, data_dir: Path) -> bytes:
    path = data_dir / row["image_path"] if row["image_path"] else None
    if path is not None and path.is_file():
        return path.read_bytes()
    blob = db.execute("SELECT image_blob FROM tiles WHERE id=?", (row["id"],)).fetchone()[0]
    if blob is None:
        raise FileNotFoundError(f"tile {row['id']} has neither cached path nor JPEG BLOB")
    return bytes(blob)


def _select_rows(db: sqlite3.Connection, since_id: int = 0, until_id: int | None = None) -> list[sqlite3.Row]:
    rows = db.execute(
        """SELECT id, image_path, lon, lat, province, elevation_m
           FROM tiles WHERE status='downloaded' AND elevation_m IS NOT NULL AND id > ? AND id <= ? ORDER BY id""",
        (since_id, 2**62 if until_id is None else until_id),
    ).fetchall()
    if not rows:
        raise RuntimeError("no downloaded tiles with elevation; run scrape first")
    return rows


VIEW_CACHE = "views_cache.npz"
VIEW_FIELDS = ("views", "crops", "chroma", "texture", "laplacian", "clip_high", "clip_low", "seam_span", "void")


def _load_view_cache(data_dir: Path, rows: list[sqlite3.Row]) -> ViewTable | None:
    path = data_dir / VIEW_CACHE
    if not path.is_file():
        return None
    cached = np.load(path)
    if any(field not in cached for field in VIEW_FIELDS):
        return None  # written before a newer measurement existed
    ids = cached["ids"]
    if len(ids) != len(rows) or not np.array_equal(ids, np.asarray([row["id"] for row in rows])):
        return None  # the catalog changed since the cache was written
    return ViewTable(
        rows=rows,
        views=cached["views"],
        view_rows=cached["view_rows"],
        **{field: cached[field] for field in VIEW_FIELDS if field != "views"},
    )


def _save_view_cache(data_dir: Path, table: ViewTable) -> None:
    np.savez(
        data_dir / VIEW_CACHE,
        ids=np.asarray([row["id"] for row in table.rows]),
        view_rows=table.view_rows,
        **{field: getattr(table, field) for field in VIEW_FIELDS},
    )


def collect_views(
    data_dir: Path,
    workers: int | None = None,
    use_cache: bool = True,
    since_id: int = 0,
    until_id: int | None = None,
) -> ViewTable:
    """Read every tile once and measure all of its candidate views (cached on disk).

    ``since_id``/``until_id`` restrict the catalog to a slice of tile ids; a slice never
    reads or writes the full-catalog cache.
    """
    db = sqlite3.connect(data_dir / "catalog.sqlite3")
    db.row_factory = sqlite3.Row
    rows = _select_rows(db, since_id, until_id)
    use_cache = use_cache and since_id == 0 and until_id is None
    if use_cache:
        cached = _load_view_cache(data_dir, rows)
        if cached is not None:
            print(f"view table loaded from {data_dir / VIEW_CACHE} ({len(cached.views):,} views)")
            db.close()
            return cached
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    valid_rows: list[sqlite3.Row] = []
    blocks: dict[str, list[np.ndarray]] = {
        key: [] for key in (*VIEW_FIELDS, "rows")
    }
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
                for key, value in extracted.items():
                    blocks[key].append(value)
                blocks["rows"].append(np.full(len(extracted["views"]), len(valid_rows), dtype=np.int32))
                valid_rows.append(row)
            progress.update(len(batch))
    db.close()
    merged = {key: np.concatenate(value) for key, value in blocks.items()}
    table = ViewTable(
        rows=valid_rows,
        views=merged["views"],
        view_rows=merged["rows"],
        crops=merged["crops"],
        chroma=merged["chroma"],
        texture=merged["texture"],
        laplacian=merged["laplacian"],
        clip_high=merged["clip_high"],
        clip_low=merged["clip_low"],
        seam_span=merged["seam_span"],
        void=merged["void"],
    )
    if use_cache and len(valid_rows) == len(rows):
        _save_view_cache(data_dir, table)
    return table


def artifact_flags(table: ViewTable, laplacian_min: float = LAPLACIAN_MIN) -> dict[str, np.ndarray]:
    return {
        "clipped": (table.clip_high > CLIP_FRACTION) | (table.clip_low > CLIP_FRACTION) | table.void,
        "blurry": table.laplacian < laplacian_min,
        "seam": table.seam_span >= SEAM_SPAN,
    }


def select_neutral_bright(
    candidates: np.ndarray,
    means: np.ndarray,
    chroma: np.ndarray,
    cap: float = CHROMA_CAP,
    maximum: int = 2500,
    target: float = TARGET_HIGH,
) -> tuple[np.ndarray, int]:
    """Keep neutral solid-bright views (chroma < cap), ranked by closeness to the white target.

    Returns the selected indices and the number that passed the chroma filter. There is
    no relaxation: a tinted tile is never admitted just because the library is small.
    """
    if len(candidates) == 0:
        return candidates, 0
    passing = candidates[chroma[candidates] < cap]
    score = -np.abs(means[passing] - target) - chroma[passing]
    ranked = passing[np.argsort(-score, kind="stable")]
    return np.sort(ranked[:maximum]), len(passing)


def select_views(
    classes: np.ndarray,
    means: np.ndarray,
    chroma: np.ndarray,
    texture: np.ndarray,
    usable: np.ndarray | None = None,
    dark_views: int = 1500,
    bright_views: int = 2500,
    min_texture: float = MIN_TEXTURE_STD,
) -> tuple[np.ndarray, dict[str, float]]:
    """Choose the indexed views from the artifact-free pool.

    Solid views must also show native texture (``std >= min_texture``). Dark views are
    ranked by closeness to the dark target, neutral-white views to the white target, and
    every artifact-free edge view is kept.
    """
    if usable is None:
        usable = np.ones(len(classes), dtype=bool)
    textured = texture >= min_texture
    dark_all = np.flatnonzero((classes == DARK) & usable)
    bright_all = np.flatnonzero((classes == BRIGHT) & usable)
    dark_pool = dark_all[textured[dark_all]]
    bright_pool = bright_all[textured[bright_all]]
    nearest_dark = dark_pool[np.argsort(np.abs(means[dark_pool] - TARGET_LOW), kind="stable")[:dark_views]]
    bright, passing = select_neutral_bright(bright_pool, means, chroma, maximum=bright_views)
    edge = np.flatnonzero((classes == EDGE) & usable)
    info = {
        "bright_chroma_passes": float(passing),
        "textureless_dark_excluded": float(len(dark_all) - len(dark_pool)),
        "textureless_bright_excluded": float(len(bright_all) - len(bright_pool)),
    }
    return np.sort(np.concatenate([nearest_dark, bright, edge])), info


# -- stage-2 fine patches ---------------------------------------------------------------


def _fine_patches_for_tile(args: tuple[bytes, tuple[int, ...]]) -> tuple[np.ndarray, np.ndarray]:
    data, crops = args
    patches = np.zeros((len(crops), len(FINE_ANGLES), FINE_EXT, FINE_EXT), dtype=np.uint8)
    valid = np.zeros((len(crops), len(FINE_ANGLES)), dtype=np.bool_)
    with Image.open(io.BytesIO(data)) as image:
        gray = image.convert("L")
    pixels = np.asarray(gray, dtype=np.float32)
    seams: dict[tuple[int, int, int], float] = {}  # windows that share a tile-frame square share a seam reading
    for row, crop in enumerate(crops):
        for slot, angle in enumerate(FINE_ANGLES):
            patches[row, slot] = fine_extended_patch(gray, crop, angle)
            cx, cy = fine_center(crop, angle, gray.width)
            key = (round(cx), round(cy), fine_window(crop, angle, gray.width))
            if key not in seams:
                seams[key] = fine_window_seam_span(pixels, crop, angle)
            valid[row, slot] = seams[key] < SEAM_SPAN  # a seam-crossed window would show a straight stitch line
    return patches, valid


def build_fine_patches(
    data_dir: Path, rows: list[sqlite3.Row], view_rows: np.ndarray, crops: np.ndarray, workers: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """36x36 raw luminance patches for each given (tile row, crop) at every fine angle."""
    db = sqlite3.connect(data_dir / "catalog.sqlite3")
    db.row_factory = sqlite3.Row
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    patches = np.zeros((len(view_rows), len(FINE_ANGLES), FINE_EXT, FINE_EXT), dtype=np.uint8)
    valid = np.zeros((len(view_rows), len(FINE_ANGLES)), dtype=np.bool_)
    by_row: dict[int, list[int]] = {}
    for position, row in enumerate(view_rows.tolist()):
        by_row.setdefault(row, []).append(position)
    tile_rows = list(by_row)
    with ProcessPoolExecutor(max_workers=workers) as pool, tqdm(
        total=len(tile_rows), desc="Stage-2 patches", unit="tile", dynamic_ncols=True, mininterval=1.0
    ) as progress:
        for start in range(0, len(tile_rows), 500):
            batch = tile_rows[start : start + 500]
            payloads = [
                (_tile_bytes(db, rows[row], data_dir), tuple(int(crops[p]) for p in by_row[row])) for row in batch
            ]
            for row, (tile_patches, tile_valid) in zip(batch, pool.map(_fine_patches_for_tile, payloads, chunksize=10)):
                positions = by_row[row]
                patches[positions] = tile_patches
                valid[positions] = tile_valid
            progress.update(len(batch))
    db.close()
    return patches, valid


# -- bundle / reporting -----------------------------------------------------------------


def write_feature_bundle(
    output: Path,
    views: np.ndarray,
    kinds: np.ndarray,
    metadata: dict[str, np.ndarray],
    physical_tiles: int,
    augment_d4: bool = True,
    binary_threshold: float = BINARY_THRESHOLD,
    fine_patches: np.ndarray | None = None,
    fine_valid: np.ndarray | None = None,
) -> None:
    """Persist base views. Edge views expand 8x at load; solid views remain 1x.

    ``fine_patches``/``fine_valid`` hold one row per EDGE base view, in base order.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if fine_patches is not None:
        extra = {"fine_patches": fine_patches, "fine_valid": fine_valid}
    np.savez(
        output,
        views=np.asarray(views, dtype=np.uint8).reshape(len(views), 256),
        kinds=np.asarray(kinds, dtype=np.uint8),
        augment_d4=np.asarray([augment_d4], dtype=np.bool_),
        contrast=np.asarray([LUMINANCE_LOW, LUMINANCE_HIGH], dtype=np.float32),
        base_tile_count=np.asarray([physical_tiles], dtype=np.int64),
        binary_threshold=np.asarray([binary_threshold], dtype=np.float32),
        schema_version=np.asarray([SCHEMA_VERSION], dtype=np.int64),
        **extra,
        **metadata,
    )


def _print_pool(title: str, classes: np.ndarray, total_views: int, tiles: int) -> dict[str, int]:
    counts = {name: int(np.sum(classes == code)) for code, name in enumerate(CLASS_NAMES)}
    print(f"{title}: tiles={tiles:,} views={total_views:,}")
    for name in ("solid_dark", "solid_bright", "edge", "rejected"):
        print(f"  {name}={counts[name]:,}")
    return counts


def _report_artifacts(classes: np.ndarray, flags: dict[str, np.ndarray]) -> dict[str, int]:
    """Count views (that would otherwise be indexed) removed by each artifact filter."""
    candidate = classes > 0
    clipped = flags["clipped"] & candidate
    blurry = flags["blurry"] & candidate & ~clipped
    seam = flags["seam"] & candidate & ~clipped & ~blurry
    report = {
        "candidates": int(candidate.sum()),
        "clipped": int(clipped.sum()),
        "blurry": int(blurry.sum()),
        "seam": int(seam.sum()),
        "removed": int((clipped | blurry | seam).sum()),
        "clipped_any": int((flags["clipped"] & candidate).sum()),
        "blurry_any": int((flags["blurry"] & candidate).sum()),
        "seam_any": int((flags["seam"] & candidate).sum()),
    }
    print(
        f"artifact filters on {report['candidates']:,} candidate views (exclusive attribution): "
        f"clipped/void={report['clipped']:,} (>{CLIP_FRACTION:.0%} of pixels >={CLIP_HIGH} or <={CLIP_LOW}, or a pure black/white nodata strip), "
        f"blurry={report['blurry']:,} (Laplacian var <{LAPLACIAN_MIN:g}), seam={report['seam']:,}; "
        f"total removed={report['removed']:,}"
    )
    print(
        f"  independent counts: clipped={report['clipped_any']:,} blurry={report['blurry_any']:,} seam={report['seam_any']:,}"
    )
    for code, name in enumerate(CLASS_NAMES[1:], 1):
        in_class = classes == code
        print(
            f"  {name}: removed clipped={int((flags['clipped'] & in_class).sum()):,} "
            f"blurry={int((flags['blurry'] & in_class & ~flags['clipped']).sum()):,} "
            f"seam={int((flags['seam'] & in_class & ~flags['clipped'] & ~flags['blurry']).sum()):,}"
        )
    return report


def diagnose_catalog(data_dir: Path) -> dict[str, int]:
    table = collect_views(data_dir)
    classes, means, _ = classify_views(table.views)
    counts = _print_pool("candidate view pool", classes, len(table.views), len(table.rows))
    _report_artifacts(classes, artifact_flags(table))
    return counts


def _view_metadata(table: ViewTable, selected: np.ndarray) -> dict[str, np.ndarray]:
    """Per-base-view catalog columns and measurements for the selected views."""
    selected_rows = table.view_rows[selected]

    def column(name: str, dtype=None) -> np.ndarray:
        return np.asarray([row[name] for row in table.rows], dtype=dtype)[selected_rows]

    return {
        "tile_ids": column("id", np.int64),
        "paths": column("image_path"),
        "lons": column("lon", np.float64),
        "lats": column("lat", np.float64),
        "provinces": column("province"),
        "elevations": column("elevation_m", np.float32),
        "crops": table.crops[selected],
        "chroma": table.chroma[selected],
        "texture": table.texture[selected],
        "laplacian": table.laplacian[selected],
    }


METADATA_FIELDS = ("tile_ids", "paths", "lons", "lats", "provinces", "elevations", "crops", "chroma", "texture", "laplacian")


def append_features(
    data_dir: Path, features_path: Path, since_id: int, until_id: int | None = None, bright_views: int = 2500
) -> int:
    """Add the views of tiles ``since_id < id <= until_id`` to an existing index (seconds, not a rebuild).

    The new tiles go through the same classification, artifact filters and stage-2 patch
    build as a full build. Every artifact-free edge view and neutral-white solid view is
    appended (up to the bright cap); solid-dark views are not, because that pool is a
    fixed-size ranking of the whole library. Tiles already in the index are skipped, so a
    rerun changes nothing. Returns the number of appended base views.
    """
    bundle = {key: np.asarray(value) for key, value in np.load(features_path).items()}
    if int(bundle["schema_version"][0]) != SCHEMA_VERSION:
        raise RuntimeError("feature index schema is obsolete; rebuild it with the index command")
    table = collect_views(data_dir, use_cache=False, since_id=since_id, until_id=until_id)
    classes, means, _ = classify_views(table.views)
    flags = artifact_flags(table)
    usable = ~(flags["clipped"] | flags["blurry"] | flags["seam"])
    room = max(0, bright_views - int(np.sum(bundle["kinds"] == BRIGHT)))
    selected, _ = select_views(classes, means, table.chroma, table.texture, usable, 0, room)
    new_tiles = np.asarray([table.rows[row]["id"] for row in table.view_rows[selected]])
    selected = selected[~np.isin(new_tiles, bundle["tile_ids"])]
    if len(selected) == 0:
        print("nothing to append: the new tiles are already indexed or produced no usable views")
        return 0
    selected_classes = classes[selected]
    metadata = _view_metadata(table, selected)
    edge_positions = np.flatnonzero(selected_classes == EDGE)
    fine_patches, fine_valid = build_fine_patches(
        data_dir, table.rows, table.view_rows[selected][edge_positions], table.crops[selected][edge_positions]
    )
    merged = {field: np.concatenate([bundle[field], metadata[field]]) for field in METADATA_FIELDS}
    physical = len(set(merged["tile_ids"].tolist()))
    temporary = features_path.with_name(features_path.stem + ".appending.npz")
    write_feature_bundle(
        temporary,
        np.concatenate([bundle["views"].reshape(-1, 256), table.views[selected].reshape(-1, 256)]),
        np.concatenate([bundle["kinds"], selected_classes.astype(np.uint8)]),
        merged,
        physical,
        bool(bundle["augment_d4"][0]),
        float(bundle["binary_threshold"][0]),
        np.concatenate([bundle["fine_patches"], fine_patches]),
        np.concatenate([bundle["fine_valid"], fine_valid]),
    )
    temporary.replace(features_path)
    counts = {name: int(np.sum(selected_classes == code)) for code, name in enumerate(CLASS_NAMES) if code}
    print(
        f"appended {len(selected):,} base views from {len(set(metadata['tile_ids'].tolist())):,} tiles {counts}; "
        f"index now {physical:,} physical tiles; {features_path}"
    )
    return len(selected)


def build_features(
    data_dir: Path,
    output: Path,
    augment_d4: bool = True,
    dark_views: int = 1500,
    bright_views: int = 2500,
    use_cache: bool = True,
) -> Path:
    table = collect_views(data_dir, use_cache=use_cache)
    classes, means, _ = classify_views(table.views)
    _print_pool("candidate view pool", classes, len(table.views), len(table.rows))
    flags = artifact_flags(table)
    _report_artifacts(classes, flags)
    usable = ~(flags["clipped"] | flags["blurry"] | flags["seam"])
    selected, info = select_views(classes, means, table.chroma, table.texture, usable, dark_views, bright_views)
    if len(selected) == 0:
        raise RuntimeError("strict view filter rejected every downloaded tile")
    print(
        f"neutral-bright (chroma<{CHROMA_CAP:.0f}, mean {BRIGHT_MEAN_RANGE[0]:.0f}-{BRIGHT_MEAN_RANGE[1]:.0f}) "
        f"passes={int(info['bright_chroma_passes']):,}; textureless (std<{MIN_TEXTURE_STD:.0f}) excluded: "
        f"dark={int(info['textureless_dark_excluded']):,}, bright={int(info['textureless_bright_excluded']):,}"
    )
    selected_rows = table.view_rows[selected]
    metadata = _view_metadata(table, selected)
    physical = len(set(metadata["tile_ids"].tolist()))
    selected_classes = classes[selected]
    edge_positions = np.flatnonzero(selected_classes == EDGE)
    fine_patches, fine_valid = build_fine_patches(
        data_dir, table.rows, selected_rows[edge_positions], table.crops[selected][edge_positions]
    )
    write_feature_bundle(
        output, table.views[selected], selected_classes, metadata, physical, augment_d4,
        BINARY_THRESHOLD, fine_patches, fine_valid,
    )
    selected_counts = _print_pool("selected base views", selected_classes, len(selected), physical)
    multiplier = 8 if augment_d4 else 1
    descriptors = selected_counts["solid_dark"] + selected_counts["solid_bright"] + selected_counts["edge"] * multiplier
    print(
        f"indexed {descriptors:,} descriptors from {physical:,} physical tiles "
        f"(solids 1x, edges D4={'on' if augment_d4 else 'off'}); stage-2 patches "
        f"{fine_patches.nbytes / 1e6:,.0f} MB, valid {int(fine_valid.sum()):,}/{fine_valid.size:,}; {output}"
    )
    return output
