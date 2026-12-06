from __future__ import annotations

import asyncio
import io
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import aiohttp
import numpy as np
from PIL import Image
from tqdm import tqdm

from .geo import ChinaProvinces, lonlat_to_tile, sample_tiles
from .targeted import PRESETS, Preset, sample_targeted

ESRI_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
TERRARIUM_URL = "https://elevation-tiles-prod.s3.amazonaws.com/terrarium/{z}/{x}/{y}.png"

SCHEMA = """
CREATE TABLE IF NOT EXISTS tiles (
  id INTEGER PRIMARY KEY,
  z INTEGER NOT NULL,
  x INTEGER NOT NULL,
  y INTEGER NOT NULL,
  lon REAL NOT NULL,
  lat REAL NOT NULL,
  province TEXT NOT NULL,
  province_code TEXT NOT NULL,
  sample_zone TEXT NOT NULL,
  image_path TEXT,
  image_bytes INTEGER,
  image_blob BLOB,
  elevation_m REAL,
  status TEXT NOT NULL DEFAULT 'queued',
  attempts INTEGER NOT NULL DEFAULT 0,
  error TEXT,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(z, x, y)
);
CREATE INDEX IF NOT EXISTS idx_tiles_status ON tiles(status);
CREATE INDEX IF NOT EXISTS idx_tiles_province ON tiles(province);
CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    columns = {row[1] for row in db.execute("PRAGMA table_info(tiles)")}
    if "image_blob" not in columns:
        db.execute("ALTER TABLE tiles ADD COLUMN image_blob BLOB")
    db.execute("PRAGMA journal_mode=WAL")
    return db


class RateLimiter:
    def __init__(self, requests_per_second: float):
        self.interval = 1.0 / requests_per_second
        self.lock = asyncio.Lock()
        self.next_time = 0.0

    async def wait(self) -> None:
        async with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_time - now)
            self.next_time = max(now, self.next_time) + self.interval
        if delay:
            await asyncio.sleep(delay)


@dataclass
class DownloadResult:
    tile_id: int
    path: str | None
    size: int | None
    blob: bytes | None
    error: str | None


async def _fetch(
    session: aiohttp.ClientSession,
    limiter: RateLimiter,
    url: str,
    retries: int = 4,
) -> bytes:
    for attempt in range(retries):
        await limiter.wait()
        try:
            async with session.get(url) as response:
                if response.status in {429, 500, 502, 503, 504}:
                    raise RuntimeError(f"HTTP {response.status}")
                response.raise_for_status()
                return await response.read()
        except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError):
            if attempt + 1 == retries:
                raise
            await asyncio.sleep(0.75 * 2**attempt)
    raise AssertionError("unreachable")


async def _download_image(
    row: sqlite3.Row,
    root: Path,
    session: aiohttp.ClientSession,
    limiter: RateLimiter,
) -> DownloadResult:
    tile_id, z, x, y = row["id"], row["z"], row["x"], row["y"]
    relative = Path("tiles") / str(z) / str(x) / f"{y}.jpg"
    destination = root / relative
    try:
        data = await _fetch(session, limiter, ESRI_URL.format(z=z, x=x, y=y))
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(destination)
        return DownloadResult(tile_id, str(relative), len(data), data, None)
    except Exception as exc:  # each failure is persisted and can be resumed
        return DownloadResult(tile_id, None, None, None, f"{type(exc).__name__}: {exc}")


def backfill_image_blobs(db: sqlite3.Connection, data_dir: Path, target_count: int) -> None:
    rows = db.execute(
        """SELECT id, image_path FROM tiles WHERE status='downloaded' AND image_blob IS NULL
           AND id IN (SELECT id FROM tiles ORDER BY id LIMIT ?) ORDER BY id""",
        (target_count,),
    ).fetchall()
    if not rows:
        return
    for number, row in enumerate(tqdm(rows, desc="JPEG BLOB migration", unit="tile", dynamic_ncols=True, mininterval=1.0), 1):
        path = data_dir / row["image_path"]
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        db.execute(
            "UPDATE tiles SET image_blob=?, image_bytes=? WHERE id=?",
            (data, len(data), row["id"]),
        )
        if number % 250 == 0 or number == len(rows):
            db.commit()


async def download_imagery(
    db: sqlite3.Connection,
    data_dir: Path,
    target_count: int,
    concurrency: int = 16,
    rate: float = 8.0,
    since_id: int = 0,
) -> None:
    """Download imagery for rows with ``id > since_id`` among the first ``target_count`` rows."""
    rows = db.execute(
        """SELECT * FROM tiles WHERE status != 'downloaded' AND id > ?
           AND id IN (SELECT id FROM tiles ORDER BY id LIMIT ?)
           ORDER BY id""",
        (since_id, target_count),
    ).fetchall()
    if not rows:
        return
    scope = db.execute(
        "SELECT COUNT(*) FROM tiles WHERE id > ? AND id IN (SELECT id FROM tiles ORDER BY id LIMIT ?)",
        (since_id, target_count),
    ).fetchone()[0]
    already_done = scope - len(rows)
    failures = 0
    progress = tqdm(
        total=scope,
        initial=already_done,
        desc="Esri imagery",
        unit="tile",
        dynamic_ncols=True,
        smoothing=0.05,
        mininterval=1.0,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]{postfix}",
    )
    timeout = aiohttp.ClientTimeout(total=45)
    headers = {"User-Agent": "badapple-china-research/0.1"}
    limiter = RateLimiter(rate)
    semaphore = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency)
    # trust_env lets an exported HTTP(S)_PROXY carry the downloads.
    async with aiohttp.ClientSession(timeout=timeout, headers=headers, connector=connector, trust_env=True) as session:
        async def bounded(row: sqlite3.Row) -> DownloadResult:
            async with semaphore:
                return await _download_image(row, data_dir, session, limiter)

        completed = 0
        # Batches prevent tens of thousands of completed Tasks from retaining
        # all JPEG byte results in memory until the full scrape ends.
        for batch_start in range(0, len(rows), 500):
            batch = rows[batch_start : batch_start + 500]
            tasks = [asyncio.create_task(bounded(row)) for row in batch]
            for task in asyncio.as_completed(tasks):
                result = await task
                completed += 1
                progress.update(1)
                if result.error:
                    failures += 1
                    progress.set_postfix(errors=failures)
                    db.execute(
                        "UPDATE tiles SET status='error', attempts=attempts+1, error=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                        (result.error, result.tile_id),
                    )
                else:
                    db.execute(
                        """UPDATE tiles SET status='downloaded', image_path=?, image_bytes=?, image_blob=?,
                           attempts=attempts+1, error=NULL, updated_at=CURRENT_TIMESTAMP WHERE id=?""",
                        (result.path, result.size, result.blob, result.tile_id),
                    )
                if completed % 100 == 0 or completed == len(rows):
                    db.commit()
            del tasks
    progress.close()
    db.commit()


async def download_elevations(
    db: sqlite3.Connection,
    data_dir: Path,
    target_count: int,
    elevation_zoom: int = 8,
    concurrency: int = 12,
    rate: float = 10.0,
) -> None:
    rows = db.execute(
        """SELECT id, lon, lat FROM tiles
           WHERE status='downloaded' AND elevation_m IS NULL
           AND id IN (SELECT id FROM tiles ORDER BY id LIMIT ?)""",
        (target_count,),
    ).fetchall()
    if not rows:
        return
    grouped: dict[tuple[int, int], list[sqlite3.Row]] = {}
    for row in rows:
        key = lonlat_to_tile(row["lon"], row["lat"], elevation_zoom)
        grouped.setdefault(key, []).append(row)

    limiter = RateLimiter(rate)
    semaphore = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=45)
    headers = {"User-Agent": "badapple-china-research/0.1"}
    connector = aiohttp.TCPConnector(limit=concurrency)
    cache = data_dir / "elevation" / str(elevation_zoom)

    async with aiohttp.ClientSession(timeout=timeout, headers=headers, connector=connector, trust_env=True) as session:
        async def get_tile(x: int, y: int) -> tuple[tuple[int, int], bytes | Exception]:
            destination = cache / str(x) / f"{y}.png"
            if destination.exists():
                try:
                    data = destination.read_bytes()
                    with Image.open(io.BytesIO(data)) as image:
                        image.verify()
                    return (x, y), data
                except (OSError, ValueError):
                    destination.unlink(missing_ok=True)
            try:
                async with semaphore:
                    data = await _fetch(
                        session, limiter, TERRARIUM_URL.format(z=elevation_zoom, x=x, y=y)
                    )
                with Image.open(io.BytesIO(data)) as image:
                    image.verify()
                destination.parent.mkdir(parents=True, exist_ok=True)
                tmp = destination.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(destination)
                return (x, y), data
            except Exception as exc:
                return (x, y), exc

        tasks = [asyncio.create_task(get_tile(x, y)) for x, y in grouped]
        completed = 0
        progress = tqdm(total=len(tasks), desc="AWS elevation", unit="source tile", dynamic_ncols=True, mininterval=1.0)
        for task in asyncio.as_completed(tasks):
            (x, y), result = await task
            completed += 1
            progress.update(1)
            if not isinstance(result, Exception):
                rgb = np.asarray(Image.open(io.BytesIO(result)).convert("RGB"), dtype=np.float32)
                for row in grouped[(x, y)]:
                    # Fractional Web-Mercator coordinates select the exact point in this tile.
                    n = 2**elevation_zoom
                    xf = (row["lon"] + 180.0) / 360.0 * n
                    lat_rad = np.radians(np.clip(row["lat"], -85.05112878, 85.05112878))
                    yf = (1.0 - np.arcsinh(np.tan(lat_rad)) / np.pi) / 2.0 * n
                    px = min(255, max(0, int((xf - x) * 256)))
                    py = min(255, max(0, int((yf - y) * 256)))
                    r, g, b = rgb[py, px]
                    elevation = float(r * 256.0 + g + b / 256.0 - 32768.0)
                    db.execute("UPDATE tiles SET elevation_m=? WHERE id=?", (elevation, row["id"]))
            if completed % 20 == 0 or completed == len(tasks):
                db.commit()
        progress.close()
    db.commit()


async def build_catalog(
    data_dir: Path,
    geojson_path: Path,
    count: int,
    seed: int,
    concurrency: int,
    rate: float,
) -> None:
    db = connect(data_dir / "catalog.sqlite3")
    provinces = ChinaProvinces(geojson_path)
    existing = db.execute("SELECT COUNT(*) FROM tiles").fetchone()[0]
    round_number = 0
    while existing < count:
        needed = count - existing
        # A small remainder can collide with the already dense catalog. Generate
        # a reserve batch, then stop inserts exactly at the requested row count.
        candidates = sample_tiles(provinces, max(needed, 1000), seed + round_number)
        before = existing
        for candidate in candidates:
            cursor = db.execute(
                """INSERT OR IGNORE INTO tiles
                   (z,x,y,lon,lat,province,province_code,sample_zone)
                   VALUES (?,?,?,?,?,?,?,?)""",
                candidate,
            )
            if cursor.rowcount:
                existing += 1
                if existing == count:
                    break
        db.commit()
        round_number += 1
        if existing == before and round_number >= 20:
            raise RuntimeError("targeted sampler could not produce a new unique tile after 20 reserve batches")
    total = db.execute("SELECT COUNT(*) FROM tiles").fetchone()[0]
    if total < count:
        raise RuntimeError(f"catalog has {total} tiles but {count} were requested")
    backfill_image_blobs(db, data_dir, count)
    await download_imagery(db, data_dir, count, concurrency, rate)
    backfill_image_blobs(db, data_dir, count)
    await download_elevations(db, data_dir, count, concurrency=min(12, concurrency), rate=rate)
    good = db.execute(
        """SELECT COUNT(*) FROM tiles WHERE status='downloaded' AND elevation_m IS NOT NULL
           AND id IN (SELECT id FROM tiles ORDER BY id LIMIT ?)""",
        (count,),
    ).fetchone()[0]
    failed = count - good
    print(f"catalog complete: {good:,} usable, {failed:,} incomplete, SQLite={data_dir / 'catalog.sqlite3'}")
    db.close()
    if good != count:
        raise RuntimeError(
            f"requested {count:,} usable tiles but only {good:,} have imagery and elevation; "
            "rerun the same scrape command to retry incomplete downloads"
        )


def plan_range(db: sqlite3.Connection, preset: Preset) -> tuple[int, int]:
    """Tile ids (since, until] added by a preset's recorded plan."""
    recorded = db.execute("SELECT value FROM metadata WHERE key=?", (preset.plan_key,)).fetchone()
    if not recorded:
        raise RuntimeError(f"no recorded plan for this preset ({preset.plan_key}); run scrape-targeted first")
    plan = json.loads(recorded[0])
    return plan["first_new_id"], plan["first_new_id"] + plan["inserted"]


def plan_targeted(
    db: sqlite3.Connection,
    provinces: ChinaProvinces,
    edge_tiles: int,
    province_tiles: int,
    seed: int,
    preset: Preset | None = None,
) -> dict:
    """Append the targeted tiles as queued rows (existing rows are untouched).

    The plan is recorded in ``metadata`` so re-running the command resumes the same rows
    instead of planning another batch.
    """
    preset = PRESETS["main"] if preset is None else preset
    recorded = db.execute("SELECT value FROM metadata WHERE key=?", (preset.plan_key,)).fetchone()
    if recorded:
        return json.loads(recorded[0])
    existing = {(z, x, y) for z, x, y in db.execute("SELECT z, x, y FROM tiles WHERE z >= 13")}
    first_new_id = db.execute("SELECT COALESCE(MAX(id), 0) FROM tiles").fetchone()[0]
    rows = sample_targeted(
        provinces, existing, edge_tiles, province_tiles, seed, preset.edge_features, preset.province_features
    )
    inserted = 0
    for row in rows:
        inserted += db.execute(
            "INSERT OR IGNORE INTO tiles (z,x,y,lon,lat,province,province_code,sample_zone) VALUES (?,?,?,?,?,?,?,?)",
            row,
        ).rowcount
    plan = {
        "first_new_id": first_new_id,
        "inserted": inserted,
        "edge_tiles": edge_tiles,
        "province_tiles": province_tiles,
        "seed": seed,
    }
    db.execute("INSERT INTO metadata (key, value) VALUES (?, ?)", (preset.plan_key, json.dumps(plan)))
    db.commit()
    return plan


async def build_targeted_catalog(
    data_dir: Path,
    geojson_path: Path,
    edge_tiles: int,
    province_tiles: int,
    seed: int,
    concurrency: int,
    rate: float,
    preset: Preset | None = None,
) -> None:
    """Plan (once) and download the targeted tiles; rerun the same command to resume."""
    db = connect(data_dir / "catalog.sqlite3")
    plan = plan_targeted(db, ChinaProvinces(geojson_path), edge_tiles, province_tiles, seed, preset)
    total = db.execute("SELECT COUNT(*) FROM tiles").fetchone()[0]
    since = plan["first_new_id"]
    print(f"targeted plan: {plan['inserted']:,} new tiles (ids > {since}); catalog now {total:,} rows")
    await download_imagery(db, data_dir, total, concurrency, rate, since_id=since)
    await download_elevations(db, data_dir, total, concurrency=min(12, concurrency), rate=rate)
    done = db.execute(
        "SELECT COUNT(*) FROM tiles WHERE id > ? AND status='downloaded' AND elevation_m IS NOT NULL", (since,)
    ).fetchone()[0]
    print(f"targeted tiles complete: {done:,}/{plan['inserted']:,} usable")
    summary = db.execute(
        "SELECT province, COUNT(*) FROM tiles WHERE id > ? AND status='downloaded' GROUP BY province ORDER BY 2 DESC",
        (since,),
    ).fetchall()
    print("downloaded by province:", {name: count for name, count in summary})
    db.close()
    if done != plan["inserted"]:
        raise RuntimeError(f"{plan['inserted'] - done:,} tiles are incomplete; rerun the same command to retry them")
