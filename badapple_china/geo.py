from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from urllib.request import urlopen

CHINA_GEOJSON_URL = "https://geo.datav.aliyun.com/areas_v3/bound/100000_full.json"

# Regions where water/land, ice/rock, or desert/mountain boundaries produce useful contrast.
# (name, longitude, latitude, longitude sigma, latitude sigma, weight)
HOTSPOTS = (
    ("east coast", 121.2, 30.8, 2.8, 3.8, 2.0),
    ("bohai coast", 119.1, 39.1, 2.2, 1.8, 1.5),
    ("pearl river", 113.4, 22.6, 1.8, 1.4, 1.4),
    ("qinghai lake", 100.2, 36.9, 1.2, 0.8, 2.1),
    ("namtso", 90.7, 30.7, 1.0, 0.6, 1.8),
    ("poyang lake", 116.3, 29.1, 0.9, 0.8, 1.9),
    ("taklamakan edge", 82.5, 39.5, 4.5, 2.0, 2.1),
    ("tianshan glaciers", 84.5, 43.1, 4.0, 1.4, 2.0),
    ("tibet glaciers", 88.5, 29.5, 5.0, 2.0, 2.2),
)


def download_geojson(path: Path, url: str = CHINA_GEOJSON_URL) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 100_000:
        return path
    tmp = path.with_suffix(path.suffix + ".part")
    with urlopen(url, timeout=60) as response, tmp.open("wb") as out:
        out.write(response.read())
    json.loads(tmp.read_text("utf-8"))  # fail before replacing a valid cache
    tmp.replace(path)
    return path


def _rings(geometry: dict) -> Iterator[list[list[float]]]:
    if geometry["type"] == "Polygon":
        yield from geometry["coordinates"]
    elif geometry["type"] == "MultiPolygon":
        for polygon in geometry["coordinates"]:
            yield from polygon


def _point_in_ring(lon: float, lat: float, ring: list[list[float]]) -> bool:
    inside = False
    previous = ring[-1]
    for current in ring:
        x1, y1 = previous[:2]
        x2, y2 = current[:2]
        if (y1 > lat) != (y2 > lat):
            crossing_x = (x2 - x1) * (lat - y1) / (y2 - y1) + x1
            if lon < crossing_x:
                inside = not inside
        previous = current
    return inside


def point_in_geometry(lon: float, lat: float, geometry: dict) -> bool:
    if geometry["type"] == "Polygon":
        polygons = [geometry["coordinates"]]
    else:
        polygons = geometry["coordinates"]
    for polygon in polygons:
        if _point_in_ring(lon, lat, polygon[0]) and not any(
            _point_in_ring(lon, lat, hole) for hole in polygon[1:]
        ):
            return True
    return False


def geometry_bounds(geometry: dict) -> tuple[float, float, float, float]:
    points = [point for ring in _rings(geometry) for point in ring]
    return (
        min(point[0] for point in points),
        min(point[1] for point in points),
        max(point[0] for point in points),
        max(point[1] for point in points),
    )


@dataclass(frozen=True)
class Province:
    name: str
    adcode: str
    geometry: dict
    bounds: tuple[float, float, float, float]


class ChinaProvinces:
    def __init__(self, path: Path):
        data = json.loads(path.read_text("utf-8"))
        self.geojson = data
        self.provinces = [
            Province(
                str(feature.get("properties", {}).get("name")),
                str(feature.get("properties", {}).get("adcode", "")),
                feature["geometry"],
                geometry_bounds(feature["geometry"]),
            )
            for feature in data["features"]
            # DataV includes a 35th, unnamed maritime-boundary drawing feature.
            if feature.get("properties", {}).get("name")
        ]

    def locate(self, lon: float, lat: float) -> Province | None:
        for province in self.provinces:
            min_lon, min_lat, max_lon, max_lat = province.bounds
            if min_lon <= lon <= max_lon and min_lat <= lat <= max_lat and point_in_geometry(lon, lat, province.geometry):
                return province
        return None


def lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    n = 2**zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(max(-85.05112878, min(85.05112878, lat)))
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return max(0, min(n - 1, x)), max(0, min(n - 1, y))


def tile_center(x: int, y: int, zoom: int) -> tuple[float, float]:
    n = 2**zoom
    lon = (x + 0.5) / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 0.5) / n))))
    return lon, lat


def sample_tiles(
    provinces: ChinaProvinces, count: int, seed: int = 2025
) -> list[tuple[int, int, int, float, float, str, str, str]]:
    """Return unique biased XYZ tiles whose centers lie in a Chinese province."""
    rng = random.Random(seed)
    hotspot_names = [h[0] for h in HOTSPOTS]
    hotspot_weights = [h[5] for h in HOTSPOTS]
    zooms = (10, 11, 12)
    zoom_weights = (0.25, 0.45, 0.30)
    found: dict[tuple[int, int, int], tuple[int, int, int, float, float, str, str, str]] = {}
    attempts = 0
    max_attempts = count * 100
    while len(found) < count and attempts < max_attempts:
        attempts += 1
        if rng.random() < 0.72:
            h = rng.choices(HOTSPOTS, weights=hotspot_weights, k=1)[0]
            lon, lat = rng.gauss(h[1], h[3]), rng.gauss(h[2], h[4])
            zone = h[0]
        else:
            lon, lat = rng.uniform(73.5, 134.8), rng.uniform(18.0, 53.6)
            zone = "china uniform"
        zoom = rng.choices(zooms, weights=zoom_weights, k=1)[0]
        x, y = lonlat_to_tile(lon, lat, zoom)
        center_lon, center_lat = tile_center(x, y, zoom)
        province = provinces.locate(center_lon, center_lat)
        if province is None:
            continue
        key = (zoom, x, y)
        found[key] = (
            zoom,
            x,
            y,
            center_lon,
            center_lat,
            province.name,
            province.adcode,
            zone if zone in hotspot_names else "china uniform",
        )
    if len(found) != count:
        raise RuntimeError(f"only found {len(found):,} in-China tiles after {attempts:,} attempts")
    return list(found.values())


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lon1, lat1 = map(math.radians, a)
    lon2, lat2 = map(math.radians, b)
    dlon, dlat = lon2 - lon1, lat2 - lat1
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371.0088 * 2 * math.asin(min(1.0, math.sqrt(value)))
