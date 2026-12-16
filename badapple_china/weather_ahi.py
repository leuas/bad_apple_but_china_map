"""Himawari-9 HSD 1.3, three measured visible bands on a common 1 km grid."""
from __future__ import annotations

import bz2
import hashlib
import json
import struct
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from pyproj import Proj

from .weather_data import LAND, _download

AWS = "https://s3.us-east-1.amazonaws.com/noaa-himawari9/"
TRACKS = "https://www.jma.go.jp/jma/jma-eng/jma-center/rsmc-hp-pub-eg/Besttracks/bst_all.zip"
FRONT = "https://www.jma.go.jp/jma/kishou/know/jirei/senjoukousuitai/R060621.pdf"
SIDE = 896
MJD = datetime(1858, 11, 17, tzinfo=timezone.utc)
DISPLAY = "RGB = round(255 * clip((DN * gain + bias) * albedo / 0.95, 0, 1) ** 0.8); B03,B02,B01"


@dataclass(frozen=True)
class Event:
    date: str
    label: str
    count: int
    # One-based HSD column/line of the sub-satellite point relative to our fixed window.
    coff: float
    loff: float
    evidence: str | None = None
    area: str = "Target"


EVENTS = (
    Event("20230525", "TYPHOON MAWAR", 52, 218.5, 2008.5, TRACKS),
    Event("20240905", "TYPHOON YAGI", 52, 2958.5, 2448.5, TRACKS),
    Event("20240714", "PACIFIC CLOUD FIELD", 52, 308.5, 3228.5),
    Event("20240621", "BAIU FRONT", 24, 950.5, 3420.5, FRONT, "Japan"),
)

# Two additional, contiguous fields of view in the *same* Japan files, plus
# three more dates. Keep the original event table immutable for V2 replays.
FLOW_EVENTS = (
    replace(EVENTS[0], count=76, coff=238.5),
    EVENTS[1],
    replace(EVENTS[2], count=76),
    EVENTS[3],
    replace(EVENTS[3], label="BAIU / WEST", coff=1815.5, loff=3305.5),
    replace(EVENTS[3], label="NORTH PACIFIC", coff=350.5, loff=4355.5),
    Event("20240604", "OCEAN CLOUD BAND", 24, 308.5, 3228.5),
    Event("20240928", "TROPICAL STORM JEBI", 24, 188.5, 2588.5, TRACKS),
    Event("20250311", "BROKEN CLOUD FIELD", 24, 308.5, 3228.5),
)


def catalog(root, event):
    area = event.area
    day = event.date
    prefix = f"AHI-L1b-{area}/{day[:4]}/{day[4:6]}/{day[6:]}/"
    listing = {}
    for hour in range(3, 3 + (event.count + 23)//24):
        path = root / f"{area}_{day}_{hour:02}.xml"
        _download(f"{AWS}?list-type=2&prefix={prefix}{hour:02}", path, 400_000)
        for row in ET.parse(path).findall("{*}Contents"):
            listing[row.findtext("{*}Key")] = (int(row.findtext("{*}Size")), row.findtext("{*}ETag").strip('"'))
    region = "JP" if area == "Japan" else "R3"
    for n in range(event.count):
        time = f"{3+n//24:02}{(n//4)%6}0"
        for band in (3, 2, 1):
            name = f"HS_H09_{day}_{time}_B0{band}_{region}0{n%4+1}_R{5 if band==3 else 10:02}_S0101.DAT.bz2"
            key = prefix + time + "/" + name
            yield key, *listing[key]


def etag(data, multipart):
    if not multipart:
        return hashlib.md5(data).hexdigest()
    # The Japan B03 objects were uploaded in 8 MiB parts (S3 partNumber=1).
    size = 8 << 20
    parts = [hashlib.md5(data[i:i+size]).digest() for i in range(0, len(data), size)]
    return hashlib.md5(b"".join(parts)).hexdigest() + f"-{len(parts)}"


def fetch(root, entry):
    key, size, checksum = entry
    dest = root / Path(key).name

    def valid(path):
        return (path.is_file() and path.stat().st_size == size
                and etag(path.read_bytes(), "-" in checksum) == checksum)

    if not valid(dest):
        part = dest.with_suffix(".part")
        if part.exists() and part.stat().st_size >= size:
            part.unlink()
        subprocess.run(["curl", "-fsSL", "-C", "-", "--max-time", "320", "--max-filesize", str(size),
                        AWS + key, "-o", str(part)], check=True)
        if not valid(part):
            raise ValueError(f"HSD checksum mismatch: {key}")
        part.replace(dest)
    return dest


def read_band(path, event, band):
    """Read HSD blocks 1, 2, 3 and 5. Reject fill values before any averaging."""
    compressed = path.read_bytes()
    raw = bz2.decompress(compressed)
    if raw[5] != 0 or raw[6:16] != b"Himawari-9":
        raise ValueError(f"Expected little-endian Himawari-9 data: {path}")
    offsets = {}
    pos = 0
    for block in range(1, 6):
        number, length = struct.unpack_from("<BH", raw, pos)
        if number != block:
            raise ValueError(f"Bad HSD header: {path}")
        offsets[block] = pos + 3
        pos += length
    start, end, _, header, data_size = struct.unpack_from("<3d2I", raw, 46)
    bits, width, height, coding = struct.unpack_from("<3HB", raw, offsets[2])
    lon, cf, lf, cx, cy, distance, a, b = struct.unpack_from("<dIIffddd", raw, offsets[3])
    number, wavelength, valid_bits, _, _, gain, bias, albedo = struct.unpack_from("<Hd3H3d", raw, offsets[5])
    if (number != band or bits != 16 or coding or data_size != width*height*2
            or len(raw) != header + data_size or not (0 < gain and 0 < albedo)):
        raise ValueError(f"Unexpected HSD layout: {path}")
    # AHI target windows move in integer grid steps. Undo that motion by selecting
    # the same Earth rectangle in each file, without resampling or warping.
    factor = 2 if band == 3 else 1
    x = cx - .5 - factor * (event.coff - .5)
    y = cy - .5 - factor * (event.loff - .5)
    side = SIDE * factor
    if not (x.is_integer() and y.is_integer() and 0 <= x <= width-side and 0 <= y <= height-side):
        raise ValueError(f"Observation no longer covers the registered window: {path}")
    x, y = int(x), int(y)
    counts = np.frombuffer(raw, "<u2", offset=header).reshape(height, width)[y:y+side, x:x+side]
    if counts.max() >= 2**valid_bits:
        raise ValueError(f"Missing HSD pixels in window: {path}")
    signal = counts.astype(np.float32)
    if factor == 2:
        signal = cv2.resize(signal, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    reflectance = (signal * gain + bias) * albedo
    values = np.rint(255 * np.clip(reflectance / .95, 0, 1)**.8).astype(np.uint8)
    grid = dict(lon=lon, h=(distance-a)*1000, a=a*1000, b=b*1000,
                dx=np.deg2rad(65536 * factor / cf), dy=-np.deg2rad(65536 * factor / lf),
                coff=event.coff, loff=event.loff, sweep="y")
    meta = dict(band=band, wavelength=wavelength, gain=gain, bias=bias, albedo=albedo,
                start_mjd=start, end_mjd=end, origin=[x, y], size=side, bytes=len(compressed),
                sha256=hashlib.sha256(compressed).hexdigest())
    return values, grid, meta


def decode(event, entries, files):
    rgb, bands = [], []
    grid = None
    for band, entry, path in zip((3, 2, 1), entries, files, strict=True):
        values, g, meta = read_band(path, event, band)
        if grid is not None and any(not np.isclose(g[k], grid[k], atol=0, rtol=1e-7)
                                    for k in g if k != "sweep"):
            raise ValueError("Misregistered RGB bands")
        grid = g
        rgb.append(values)
        bands.append(dict(**meta, url=AWS+entry[0], etag=entry[2]))
    starts = [b["start_mjd"] for b in bands]
    utc = MJD + timedelta(days=min(starts))
    if (max(starts)-min(starts))*86400 > 2 or utc.strftime("%Y%m%d") != event.date:
        raise ValueError(f"Unexpected HSD observation time: {files}")
    scan = dict(utc=utc.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                bytes=sum(b["bytes"] for b in bands), bands=bands, event=event.label, grid=grid)
    return np.stack(rgb, axis=-1), scan


@dataclass
class Pacific:
    images: np.ndarray
    scans: list[dict]
    seconds: np.ndarray
    events: tuple[Event, ...] = EVENTS

    @property
    def payload_bytes(self):
        return sum({b["url"]: b["bytes"] for s in self.scans for b in s["bands"]}.values())

    def coordinates(self, x, y, indices):
        lon, lat = np.empty_like(x, dtype=float), np.empty_like(y, dtype=float)
        for event, start in zip(self.events, offsets(self.events)):
            mask = (indices >= start) & (indices < start+event.count)
            g = self.scans[start]["grid"]
            projection = Proj(proj="geos", lon_0=g["lon"], h=g["h"], a=g["a"], b=g["b"], sweep="y")
            lon[mask], lat[mask] = projection((x[mask]+1-g["coff"])*g["dx"]*g["h"],
                                             (y[mask]+1-g["loff"])*g["dy"]*g["h"], inverse=True)
        return lon, lat

    def write_manifest(self, out):
        (out / "sources.json").write_text(json.dumps(dict(
            source="JMA Himawari-9 AHI HSD via NOAA Open Data", display=DISPLAY,
            time="earliest RGB band scan start UTC, not per-pixel time", hud_land=LAND,
            events=[vars(e) for e in self.events], scans=self.scans), indent=2))


def offsets(events=EVENTS):
    return np.cumsum([0] + [e.count for e in events[:-1]]).tolist()


def load_pacific(root, events=EVENTS):
    root = root / "ahi"
    root.mkdir(parents=True, exist_ok=True)
    entries = [entry for event in events for entry in catalog(root, event)]
    unique = list(dict.fromkeys(entries))
    if sum(size for _, size, _ in unique) > 1_900_000_000:
        raise ValueError("AHI preview exceeds 1.9 GB download limit")
    with ThreadPoolExecutor(8) as pool:
        files = dict(zip(unique, pool.map(lambda e: fetch(root, e), unique)))
    images = np.empty((len(entries)//3, SIDE, SIDE, 3), np.uint8)
    scans = []

    def read(index):
        group = entries[index*3:index*3+3]
        images[index], scan = decode(event, group, [files[e] for e in group])
        return scan

    for event, start in zip(events, offsets(events)):
        print(f"Decoding {event.label}: {event.count} scans", flush=True)
        with ThreadPoolExecutor(3) as pool:
            scans.extend(pool.map(read, range(start, start+event.count)))
        if any(scan["grid"] != scans[start]["grid"] for scan in scans[start:]):
            raise ValueError("Changing projection within a sequence")
    seconds = np.array([datetime.fromisoformat(s["utc"]).timestamp() for s in scans])
    for event, start in zip(events, offsets(events)):
        if np.any(np.abs(np.diff(seconds[start:start+event.count])-150) > 10):
            raise ValueError(f"Discontinuous time series: {event.label}")
    return Pacific(images, scans, seconds, events)
