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
# Target points sit on real coast/lake boundaries rather than broad regional boxes.
# (name, longitude, latitude, Gaussian longitude sigma, Gaussian latitude sigma)
SHORE_POINTS = (
    ("liaodong coast", 121.7, 39.2, 0.22, 0.16),
    ("bohai rim", 119.1, 39.1, 0.25, 0.18),
    ("yellow river delta", 118.9, 37.7, 0.20, 0.16),
    ("shandong coast", 121.3, 37.3, 0.30, 0.18),
    ("jiangsu tidal coast", 120.8, 33.0, 0.18, 0.45),
    ("yangtze estuary", 121.8, 31.3, 0.20, 0.16),
    ("hangzhou bay", 121.4, 30.3, 0.22, 0.15),
    ("zhoushan islands", 122.2, 30.0, 0.30, 0.24),
    ("fujian islands", 119.8, 25.8, 0.25, 0.45),
    ("pearl river delta", 113.8, 22.4, 0.30, 0.18),
    ("guangdong coast", 116.5, 22.8, 0.45, 0.20),
    ("leizhou coast", 110.2, 21.1, 0.22, 0.25),
    ("guangxi coast", 108.6, 21.6, 0.35, 0.18),
    ("hainan coast", 110.3, 19.2, 0.45, 0.40),
    ("taiwan west coast", 120.4, 23.8, 0.16, 0.55),
    ("taiwan east coast", 121.5, 23.8, 0.13, 0.55),
    ("qinghai lake west", 99.7, 36.9, 0.14, 0.18),
    ("qinghai lake east", 100.7, 36.9, 0.14, 0.18),
    ("namtso shore", 90.7, 30.7, 0.25, 0.10),
    ("poyang lake", 116.3, 29.1, 0.14, 0.25),
    ("dongting lake", 112.9, 29.3, 0.18, 0.14),
    ("taihu lake", 120.2, 31.2, 0.14, 0.14),
    ("hongze lake", 118.7, 33.3, 0.14, 0.14),
    ("hulun lake", 117.4, 48.9, 0.20, 0.16),
    ("bosten lake", 87.0, 42.0, 0.18, 0.13),
    ("chaohu lake", 117.5, 31.6, 0.10, 0.09),
    ("dianchi lake", 102.7, 24.8, 0.08, 0.10),
)

DARK_POINTS = (
    ("qinghai deep water", 100.15, 36.95, 0.25, 0.18),
    ("namtso deep water", 90.65, 30.72, 0.24, 0.10),
    ("poyang deep water", 116.25, 29.15, 0.12, 0.20),
    ("daxinganling forest", 122.0, 50.0, 1.8, 1.5),
    ("changbai forest", 128.0, 42.3, 1.0, 0.8),
    ("sichuan forest", 103.5, 30.0, 2.0, 1.8),
    ("yunnan forest", 100.8, 23.5, 1.8, 1.8),
    ("tibet canyon forest", 95.0, 29.5, 1.4, 1.0),
    ("wuyi forest", 117.7, 27.3, 1.2, 1.3),
)

BRIGHT_POINTS = (
    ("taklamakan bright desert", 82.5, 39.0, 3.8, 1.5),
    ("kumtag desert", 92.5, 40.2, 2.0, 1.0),
    ("badain jaran desert", 102.0, 40.5, 2.3, 1.4),
    ("qaidam salt flats", 94.0, 37.2, 2.2, 1.2),
    ("tibet salt flats", 85.0, 32.5, 3.5, 1.6),
    ("tibet snow", 89.0, 29.5, 3.0, 1.3),
    ("tianshan snow", 84.5, 43.1, 3.2, 1.0),
    ("kunlun snow", 80.5, 36.0, 3.0, 1.0),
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
    """Sample exact 60/20/20 shore, dark, and bright tile targets at z11..13."""
    rng = random.Random(seed)
    zooms = (11, 12, 13)
    # z13 supplies enough unique shoreline cells for the 60k catalog while
    # retaining multi-scale z11/z12 context.
    zoom_weights = (0.05, 0.20, 0.75)
    targets = {
        "shore_edge": round(count * 0.60),
        "dark": round(count * 0.20),
    }
    targets["bright"] = count - targets["shore_edge"] - targets["dark"]
    category_counts = {category: 0 for category in targets}
    found: dict[tuple[int, int, int], tuple[int, int, int, float, float, str, str, str]] = {}

    def add(lon: float, lat: float, zoom: int, category: str, zone: str, required_adcode: str | None = None) -> bool:
        x, y = lonlat_to_tile(lon, lat, zoom)
        center_lon, center_lat = tile_center(x, y, zoom)
        key = (zoom, x, y)
        if key in found or category_counts[category] >= targets[category]:
            return False
        province = provinces.locate(center_lon, center_lat)
        if (
            province is None
            or category_counts[category] >= targets[category]
            or (required_adcode is not None and province.adcode != required_adcode)
        ):
            return False
        found[key] = (
            zoom,
            x,
            y,
            center_lon,
            center_lat,
            province.name,
            province.adcode,
            f"{category}:{zone}",
        )
        category_counts[category] += 1
        return True

    # Guarantee every province-level geometry appears, including tiny Hong Kong
    # and Macau, before applying the visual-content bias to the remaining slots.
    coverage_provinces = provinces.provinces if count >= len(provinces.provinces) else []
    coverage_categories = (
        ["shore_edge"] * round(len(coverage_provinces) * 0.60)
        + ["dark"] * round(len(coverage_provinces) * 0.20)
    )
    coverage_categories += ["bright"] * (len(coverage_provinces) - len(coverage_categories))
    rng.shuffle(coverage_categories)
    for province, category in zip(coverage_provinces, coverage_categories):
        min_lon, min_lat, max_lon, max_lat = province.bounds
        for _ in range(10_000):
            lon = rng.uniform(min_lon, max_lon)
            lat = rng.uniform(min_lat, max_lat)
            zoom = rng.choices(zooms, weights=zoom_weights, k=1)[0]
            if add(lon, lat, zoom, category, "province coverage", province.adcode):
                break
        else:
            raise RuntimeError(f"could not sample province {province.name}")

    attempts = 0
    max_attempts = count * 200
    sources = {"shore_edge": SHORE_POINTS, "dark": DARK_POINTS, "bright": BRIGHT_POINTS}
    while len(found) < count and attempts < max_attempts:
        attempts += 1
        remaining = {category: targets[category] - category_counts[category] for category in targets}
        categories = [category for category, left in remaining.items() if left > 0]
        category = rng.choices(categories, weights=[remaining[c] for c in categories], k=1)[0]
        point = rng.choice(sources[category])
        # A wider coastal band supplies enough unique z11..13 cells for 60k;
        # one third remain tightly concentrated on the actual named shore.
        spread_scale = 1.0 if category != "shore_edge" or rng.random() < 0.33 else 3.0
        lon = rng.gauss(point[1], point[3] * spread_scale)
        lat = rng.gauss(point[2], point[4] * spread_scale)
        zoom = rng.choices(zooms, weights=zoom_weights, k=1)[0]
        add(lon, lat, zoom, category, point[0])
    if len(found) != count:
        raise RuntimeError(
            f"only found {len(found):,}/{count:,} targeted in-China tiles after {attempts:,} attempts; "
            f"categories={category_counts}"
        )
    return list(found.values())


def haversine_km(a: tuple[float, float], b: tuple[float, float], radius_km: float = 6371.0088) -> float:
    lon1, lat1 = map(math.radians, a)
    lon2, lat2 = map(math.radians, b)
    dlon, dlat = lon2 - lon1, lat2 - lat1
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return radius_km * 2 * math.asin(min(1.0, math.sqrt(value)))
