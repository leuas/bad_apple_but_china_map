"""GOES-16 ABI mesoscale C02, Hurricane Milton, 9 October 2024."""
from __future__ import annotations

import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
from pyproj import Proj

AWS = "https://noaa-goes16.s3.amazonaws.com/"
MIRROR = "https://storage.googleapis.com/gcp-public-data-goes-16/"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson"
LAND_SHA = "9e0729ee253ca7d7a5c4ae9395fb1902264c5377c52e224d13dd85010e2835d9"
COUNT = 180
DISPLAY = "gray = round(clip(340 * (CMI * scale_factor + add_offset), 0, 255))"


def _download(url: str, path: Path, limit: int, checksum: str = ""):
    def valid(file):
        if not file.is_file():
            return False
        if not checksum:
            return True
        algorithm = "md5" if len(checksum) == 32 else "sha256"
        return hashlib.new(algorithm, file.read_bytes()).hexdigest() == checksum

    if valid(path):
        return
    part = path.with_suffix(".part")
    subprocess.run(["curl", "-fsSL", "--max-time", "120", "--max-filesize", str(limit),
                    url, "-o", str(part)], check=True)
    if not valid(part):
        raise ValueError(f"Checksum mismatch: {url}")
    part.replace(path)


def catalog(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    for hour in (16, 17):
        listing = root / f"{hour}.xml"
        prefix = f"ABI-L2-CMIPM/2024/283/{hour}/OR_ABI-L2-CMIPM1-M6C02"
        _download(f"{AWS}?list-type=2&prefix={prefix}", listing, 250_000)
        for row in ET.parse(listing).findall("{*}Contents"):
            key = row.findtext("{*}Key")
            if not key.startswith(prefix + "_G16_") or not key.endswith(".nc"):
                raise ValueError(key)
            entries.append((key, int(row.findtext("{*}Size")), row.findtext("{*}ETag").strip('"')))
    entries = sorted(entries)[:COUNT]
    # Even if both mirrors are tried for every scan, leave room for metadata and dependencies.
    if len(entries) != COUNT or 2 * sum(size for _, size, _ in entries) > 2_500_000_000:
        raise ValueError("Unexpected NOAA listing size or download budget exceeded")
    return entries


def acquire(root: Path, count: int):
    entries = catalog(root)[:count]

    def fetch(entry):
        key, size, md5 = entry
        dest = root / Path(key).name
        try:
            _download(MIRROR + key, dest, size, md5)
        except (subprocess.CalledProcessError, ValueError):
            _download(AWS + key, dest, size, md5)
        return dest

    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(fetch, entries))


@dataclass
class Observations:
    images: np.ndarray
    scans: list[dict]
    seconds: np.ndarray
    grid: dict

    def coordinates(self, x, y):
        g = self.grid
        projection = Proj(proj="geos", h=g["h"], a=g["a"], b=g["b"], lon_0=g["lon"], sweep="x")
        return projection((x * g["dx"] + g["x0"]) * g["h"],
                          (y * g["dy"] + g["y0"]) * g["h"], inverse=True)

    def write_manifest(self, output: Path):
        (output / "sources.json").write_text(json.dumps({
            "source": "NOAA GOES-16 ABI-L2-CMIPM1 C02", "display": DISPLAY,
            "alternate_mirror": MIRROR, "grid": self.grid, "scans": self.scans,
            "time": "UTC scan start; not per-pixel time", "hud_land": LAND,
            "event": "https://www.nhc.noaa.gov/data/tcr/AL142024_Milton.pdf",
        }, indent=2))


def _grid(f):
    p = f["goes_imager_projection"].attrs
    if p["sweep_angle_axis"] != b"x":
        raise ValueError("Unexpected ABI projection")
    return dict(h=p["perspective_point_height"].item(), a=p["semi_major_axis"].item(),
                b=p["semi_minor_axis"].item(), lon=p["longitude_of_projection_origin"].item(),
                x0=f["x"].attrs["add_offset"].item(), y0=f["y"].attrs["add_offset"].item(),
                dx=f["x"].attrs["scale_factor"].item(), dy=f["y"].attrs["scale_factor"].item())


def load(root: Path, count=COUNT) -> Observations:
    files = acquire(root, count)
    scans = []
    images = np.empty((len(files), 2000, 2000), np.uint8)
    for i, file in enumerate(files):
        with h5py.File(file) as f:
            if i == 0:
                grid = _grid(f)
            if _grid(f) != grid or not all(np.array_equal(f[k][:], np.arange(2000)) for k in ("x", "y")):
                raise ValueError(f"ABI sector moved: {file}")
            cmi = f["CMI"]
            raw = cmi[:]
            flags = f["DQF"][:]
            # Keep measured out-of-range reflectances under the same display clamp.
            if np.any(raw == cmi.attrs["_FillValue"]) or flags.min() < 0 or flags.max() > 2:
                raise ValueError(f"Missing or unusable pixels: {file}")
            factor, offset = (cmi.attrs[k].item() for k in ("scale_factor", "add_offset"))
            images[i] = np.rint(np.clip(340 * (raw.astype(np.float32) * factor + offset), 0, 255))
            utc = f.attrs["time_coverage_start"].decode()
            scans.append(dict(utc=utc, end=f.attrs["time_coverage_end"].decode(),
                              url=f"{AWS}ABI-L2-CMIPM/2024/283/{utc[11:13]}/{file.name}",
                              sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                              bytes=file.stat().st_size, scale_factor=factor, add_offset=offset,
                              dqf_counts=np.bincount(flags.ravel()).tolist()))
    seconds = np.array([datetime.fromisoformat(s["utc"]).timestamp() for s in scans])
    if not np.all((np.diff(seconds) >= 27) & (np.diff(seconds) <= 33)):
        raise ValueError("Discontinuous GOES-16 time series")
    return Observations(images, scans, seconds, grid)


def land(root: Path):
    path = root / "land.json"
    _download(LAND, path, 250_000, LAND_SHA)
    return json.loads(path.read_text())["features"]
