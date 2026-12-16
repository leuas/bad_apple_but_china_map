"""Bounded, restartable AIA 171 Å archive for the E / V4 experiments."""

import hashlib
import json
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from .sun_catalog import endpoint, utc

ROOT = Path("data/sun/events")
E = Path("output/sun_v3_e")
V = Path("output/sun_v4")
D = Path("output/sun_v3_cd/d")
# UTC event reference, first exposure (Unix seconds), nominal cadence and
# fixed survey ROI in 1024 coordinates. Never interpolate over an outage.
EVENTS = {
    "201208312036": (1346442515, 72, (64, 510, 256)),
    "201709061202": (1504696053, 144, (640, 512, 256)),
    "202405100654": (1715320773, 144, (600, 510, 256)),
    "202405141651": (1715702589, 72, (744, 515, 256)),
    "202410031218": (1727954673, 144, (410, 544, 256)),
}
COUNT = 168
LIMIT = 5_000_000_000
SEED = 171


def clock(times, start, step, count=COUNT):
    available = np.asarray(times)
    if not len(available) or np.any(np.diff(available) <= 0):
        raise ValueError("Unordered or missing timestamps")
    ticks = start + step*np.arange(count)
    nearest = available[np.abs(ticks[:, None] - available).argmin(1)]
    if (abs(nearest - ticks).max() > 18 or np.any(np.abs(np.diff(nearest)-step) > min(24, step/4))
            or np.any(np.diff(nearest) <= 0)):
        raise ValueError("Cadence break; select a different uninterrupted sequence")
    return nearest.tolist()


class Archive:
    def __init__(self):
        ROOT.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.next = 0.
        self.used = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        self.existing = {row["epoch"]: row for row in json.loads((D / "catalog.json").read_text())["observations"]}

    def download(self, url, path, maximum):
        if path.is_file():
            return
        if shutil.disk_usage(ROOT).free < LIMIT + maximum:
            raise OSError("Less than 5 GB free; stop before collecting more")
        tmp = path.with_suffix(".part")
        for attempt in range(5):
            with self.lock:
                if self.used + maximum > 3_600_000_000:
                    raise OSError("Archive cap reached; reserve 1.4 GB for previews and analysis")
                self.used += maximum
                time.sleep(max(0., self.next-time.monotonic()))
                self.next = time.monotonic()+.30
            try:
                subprocess.run(["curl", "-fsSL", "--max-filesize", str(maximum), "--max-time", "75",
                                "--connect-timeout", "12", "-o", str(tmp), url], check=True)
                tmp.replace(path)
                return
            except subprocess.CalledProcessError:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
            finally:
                with self.lock:
                    self.used -= maximum
                    self.used += path.stat().st_size if path.exists() else 0

    def listing(self, date):
        peak = int(datetime.strptime(date, "%Y%m%d%H%M").replace(tzinfo=timezone.utc).timestamp())
        url = endpoint("getJPX", startTime=utc(peak-3600), endTime=utc(peak+7*3600),
                       sourceId=10, linked="true", verbose="true")
        path = ROOT / f"{date}.json"
        self.download(url, path, 100_000)
        data = json.loads(path.read_text())
        if data["message"]:
            raise ValueError(data["message"])
        return data["frames"]

    def fetch(self, epoch, width=2048):
        if epoch in self.existing:
            image_id = self.existing[epoch]["id"]
        else:
            meta = ROOT / f"{epoch}.json"
            self.download(endpoint("getClosestImage", date=utc(epoch), sourceId=10), meta, 100_000)
            info = json.loads(meta.read_text())
            if (info["name"] != "AIA 171" or info["date"] != utc(epoch)[:-1].replace("T", " ")
                    or min(info["width"], info["height"]) < width):
                raise ValueError(f"Unexpected exposure: {info}")
            image_id = info["id"]
        url = endpoint("downloadImage", id=image_id, width=width, type="jpg")
        path = ROOT / f"{image_id}_{width}.jpg"
        self.download(url, path, 1_500_000)
        with Image.open(path) as im:
            if im.size != (width, width) or im.format != "JPEG":
                raise ValueError(f"Unexpected image {path}")
            im.draft("L", (width//4, width//4))
            view = np.asarray(im.convert("L"))
            if view.std() < 10:
                raise ValueError(f"Blank observation {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        check = path.with_suffix(".sha256")
        if check.exists() and check.read_text() != digest:
            raise ValueError(f"Cache hash mismatch: {path}")
        if not check.exists():
            check.write_text(digest)
        return dict(epoch=epoch, utc=utc(epoch), id=image_id, url=url, file=path.name, width=width,
                    sha256=digest, bytes=path.stat().st_size, mean=float(view.mean()),
                    saturation=float((view>=245).mean()))

    def collect(self):
        sequences = {date[:8]: clock(self.listing(date), start, step)
                     for date, (start, step, _) in EVENTS.items()}
        # E1 replays the exact D manifest at 932:956. Only fetch used timestamps.
        frames = [json.loads(s) for s in (D/"frames.jsonl").read_text().splitlines()][32:56]
        ids = [crop[7] for frame in frames for crop in frame["crops"]]
        sequences["control"] = list(self.existing)[min(ids):max(ids)+1]
        times = list(dict.fromkeys(sequences["control"] + [t for group in zip(
            *(sequences[date[:8]] for date in EVENTS)) for t in group]))
        print("Planned unique HD exposures:", len(times), flush=True)
        rows = {}
        with ThreadPoolExecutor(max_workers=6) as pool:
            for row in pool.map(self.fetch, times):
                rows[row["epoch"]] = row
                if len(rows) % 50 == 0:
                    print(len(rows), "validated; cached bytes", self.used, flush=True)
        data = {k: [rows[t] for t in group] for k, group in sequences.items()}
        for key, series in data.items():
            if len({row["sha256"] for row in series}) != len(series):
                raise ValueError(f"Repeated image in {key}")
        (ROOT/"catalog.json").write_text(json.dumps(data, indent=2))
        print("HD JPEG bytes", sum(r["bytes"] for r in rows.values()))
