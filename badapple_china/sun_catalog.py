"""One small, time-ordered Helioviewer SDO/AIA 171 Å observing run."""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from PIL import Image

API = "https://api.helioviewer.org/v2"
START, END = "2024-05-10T12:00:00Z", "2024-05-10T14:00:00Z"
WIDTH = 1024
RUN = "aia171_20240510_1200_1400"


def utc(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def endpoint(action, **params):
    return f"{API}/{action}/?{urlencode(params)}"


class Download:
    """Checkpoint each validated observation separately, never a partial JPEG."""

    def __init__(self):
        self.lock = threading.Lock()
        self.next_request = 0

    def get(self, url, path, validate):
        if path.exists():
            return validate(path)
        tmp = path.with_suffix(".part")
        for attempt in range(5):
            with self.lock:
                time.sleep(max(0, self.next_request - time.monotonic()))
                self.next_request = time.monotonic() + 0.4
            try:
                subprocess.run(["curl", "-fsSL", "--connect-timeout", "12", "--max-time", "50",
                                "-o", str(tmp), url], check=True)
                result = validate(tmp)
                tmp.replace(path)
                return result
            except (subprocess.CalledProcessError, OSError, ValueError):
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)


def read_rgb(path):
    with Image.open(path) as image:
        if image.size != (WIDTH, WIDTH) or image.format != "JPEG":
            raise ValueError(f"Unexpected AIA image: {path}")
        return image.convert("RGB")


def acquire(root: Path, limit: int | None = None):
    directory = root / RUN
    directory.mkdir(parents=True, exist_ok=True)
    download = Download()
    listing = endpoint("getJPX", startTime=START, endTime=END, sourceId=10, linked="true", verbose="true")
    times = download.get(listing, directory / "times.json", lambda p: json.loads(p.read_text())["frames"])
    if not times or len(times) > 610 or any(not 0 < b - a <= 36 for a, b in zip(times, times[1:])):
        raise ValueError("Unexpected 171 Å cadence, gap or duplicate: inspect times.json")

    return fetch_observations(directory, times[:limit], download, listing, complete=len(times[:limit]) == len(times))


def fetch_observations(directory, times, download, listing, *, complete=True):
    def fetch(epoch):
        meta_url = endpoint("getClosestImage", date=utc(epoch), sourceId=10)

        def check(path):
            row = json.loads(path.read_text())
            if row["name"] != "AIA 171" or row["date"] != utc(epoch)[:-1].replace("T", " "):
                raise ValueError(f"Wrong band or nearest observation drifted at {utc(epoch)}")
            return row

        meta = download.get(meta_url, directory / f"{epoch}.json", check)
        url = endpoint("downloadImage", id=meta["id"], width=WIDTH, type="jpg")
        path = directory / f"{epoch}.jpg"
        image = download.get(url, path, read_rgb)
        return dict(epoch=epoch, utc=utc(epoch), id=meta["id"], url=url, file=path.name,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest())

    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(fetch, times):
            rows.append(row)
            if len(rows) % 20 == 0:
                print(f"Validated {len(rows)} observations through {row['utc']}", flush=True)
    for key in ("id", "rgb_sha256"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Repeated AIA observation ({key})")
    catalog = dict(source="NASA / SDO / AIA 171 Å via Helioviewer", listing=listing,
                   width=WIDTH, observations=rows)
    if complete:
        path = directory / "catalog.json"
        if path.exists() and json.loads(path.read_text()) != catalog:
            raise ValueError("Observation cache differs from catalog.json")
        path.write_text(json.dumps(catalog, indent=2))
    return directory, rows


def sequence(directory, rows):
    """File-backed RGB; key the derived cache by the ordered source checksums."""
    key = hashlib.sha256("".join(r["sha256"] for r in rows).encode()).hexdigest()[:16]
    cache = directory / f"{key}.npy"
    if not cache.exists():
        tmp = cache.with_suffix(".part")
        rgb = np.lib.format.open_memmap(tmp, "w+", np.uint8, (len(rows), WIDTH, WIDTH, 3))
        for frame, row in zip(rgb, rows):
            frame[:] = read_rgb(directory / row["file"])
        rgb.flush()
        tmp.replace(cache)
    return np.load(cache, mmap_mode="r")
