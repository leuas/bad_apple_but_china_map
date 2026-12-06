"""Targeted tile sampler: high-contrast complex edges plus the provinces the main scrape missed."""
from __future__ import annotations

import random
from dataclasses import dataclass

from .geo import ChinaProvinces, lonlat_to_tile, tile_center

TileRow = tuple[int, int, int, float, float, str, str, str]


@dataclass(frozen=True)
class Feature:
    """A Gaussian cloud of sample points around a real-world feature (degrees)."""

    name: str
    lon: float
    lat: float
    sigma_lon: float
    sigma_lat: float
    weight: float = 1.0
    zooms: tuple[int, ...] = (13, 14, 15)
    zoom_weights: tuple[float, ...] = (0.30, 0.40, 0.30)


# ~5,000 tiles: lakes, glaciated ridges, islands and thin filaments with strong dark/bright boundaries.
EDGE_FEATURES = (
    # Tibetan Plateau and Qinghai lakes
    Feature("yamdrok lake", 90.70, 28.95, 0.16, 0.12),
    Feature("pumoyongcuo lake", 90.30, 28.62, 0.09, 0.07),
    Feature("namtso shore", 90.55, 30.72, 0.26, 0.12),
    Feature("siling co", 89.00, 31.80, 0.45, 0.20),
    Feature("tangra yumco", 86.60, 31.00, 0.26, 0.20),
    Feature("qinghai lake west peninsulas", 99.85, 36.90, 0.16, 0.14),
    Feature("qinghai lake south shore", 100.45, 36.60, 0.18, 0.08),
    # Glaciated, high-contrast ridges
    Feature("tianshan bogda", 88.30, 43.80, 0.22, 0.10),
    Feature("tianshan tomur", 80.20, 41.90, 0.30, 0.12),
    Feature("tianshan urumqi glacier", 86.80, 43.10, 0.12, 0.08),
    Feature("kunlun muztagh ata", 75.10, 38.30, 0.20, 0.10),
    Feature("kunlun ulugh muztagh", 87.40, 36.40, 0.30, 0.10),
    Feature("kunlun animaqing", 99.40, 34.70, 0.20, 0.10),
    Feature("qilian lenglong", 99.90, 38.20, 0.30, 0.12),
    Feature("qilian shule", 97.50, 39.00, 0.30, 0.10),
    Feature("hengduan gongga", 101.88, 29.60, 0.15, 0.12),
    Feature("hengduan meili", 98.65, 28.40, 0.12, 0.12),
    Feature("hengduan siguniang", 102.90, 31.10, 0.12, 0.10),
    # Complex islands, braided channels, salt pans and tidal flats
    Feature("qiandao lake islands", 119.00, 29.60, 0.18, 0.12, 1.2),
    Feature("zhoushan archipelago", 122.20, 30.00, 0.25, 0.20, 1.2),
    Feature("yarlung tsangpo lhasa-shigatse", 89.60, 29.25, 0.40, 0.05, 1.2),
    Feature("yarlung tsangpo lhasa-nedong", 91.10, 29.30, 0.30, 0.05, 1.2),
    Feature("qarhan salt pans", 95.00, 36.80, 0.30, 0.12),
    Feature("chaka salt pans", 99.10, 36.80, 0.10, 0.05),
    Feature("xiapu tidal flats", 120.00, 26.90, 0.15, 0.10, 1.2),
    Feature("rudong tidal flats", 121.20, 32.40, 0.20, 0.15, 1.2),
)

# ~400 tiles per province the 60k scrape never matched, centred on water/coast/ridge contrast.
PROVINCE_FEATURES: dict[str, tuple[Feature, ...]] = {
    "北京市": (
        Feature("miyun reservoir", 116.95, 40.50, 0.12, 0.08),
        Feature("guanting reservoir", 115.65, 40.20, 0.08, 0.06),
        Feature("haituo mountain", 115.50, 40.00, 0.12, 0.10),
        Feature("western hills", 116.05, 39.95, 0.10, 0.08),
    ),
    "天津市": (
        Feature("binhai salt pans", 117.65, 38.95, 0.15, 0.12),
        Feature("bohai port shoreline", 117.80, 39.00, 0.08, 0.06),
        Feature("yuqiao reservoir", 117.55, 40.03, 0.06, 0.04),
    ),
    "宁夏回族自治区": (
        Feature("shahu lake", 106.37, 38.84, 0.05, 0.04),
        Feature("yellow river yinchuan", 106.20, 38.20, 0.15, 0.30),
        Feature("yellow river zhongwei", 105.20, 37.50, 0.20, 0.10),
        Feature("helan mountain", 106.00, 38.80, 0.10, 0.25),
    ),
    "河南省": (
        Feature("xiaolangdi reservoir", 112.35, 35.15, 0.15, 0.08),
        Feature("danjiangkou henan shore", 111.45, 33.10, 0.10, 0.10),
    ),
    "澳门特别行政区": (
        Feature("pearl river estuary seawall", 113.55, 22.15, 0.03, 0.03, 1.0, (15, 16), (0.4, 0.6)),
        Feature("taipa coloane coast", 113.565, 22.14, 0.02, 0.02, 1.0, (15, 16), (0.4, 0.6)),
    ),
}


# Shanxi never won a cell in the video: only 6 of its 22 tiles were clean, so add water/salt/ridge edges.
SHANXI_FEATURES: dict[str, tuple[Feature, ...]] = {
    "山西省": (
        Feature("yuncheng salt lake xiechi", 110.99, 34.98, 0.12, 0.05, 1.5),
        Feature("fenhe reservoir", 111.93, 38.05, 0.07, 0.07),
        Feature("wanjiazhai reservoir", 111.25, 39.57, 0.06, 0.06),
        Feature("yellow river hequ-baode canyon", 111.10, 39.10, 0.08, 0.20),
        Feature("yellow river linxian-shilou canyon", 110.90, 37.50, 0.08, 0.40),
        Feature("yellow river hukou-jixian canyon", 110.45, 36.10, 0.06, 0.25),
        Feature("yellow river hejin gorge", 110.70, 35.40, 0.08, 0.20),
    )
}


@dataclass(frozen=True)
class Preset:
    """A named batch of targeted tiles; its plan is recorded once under ``plan_key``."""

    plan_key: str
    edge_tiles: int
    province_tiles: int
    seed: int
    edge_features: tuple[Feature, ...]
    province_features: dict[str, tuple[Feature, ...]]


PRESETS = {
    "main": Preset("targeted_plan", 5000, 400, 2026, EDGE_FEATURES, PROVINCE_FEATURES),
    "shanxi": Preset("targeted_plan:shanxi", 0, 380, 2027, EDGE_FEATURES, SHANXI_FEATURES),
}


def _fill(
    provinces: ChinaProvinces,
    features: tuple[Feature, ...],
    quota: int,
    rng: random.Random,
    taken: set[tuple[int, int, int]],
    category: str,
    required_name: str | None = None,
) -> list[TileRow]:
    """Draw up to ``quota`` new in-China tiles spread over ``features`` by weight.

    Each feature gets its weighted share; a feature whose Gaussian pool saturates widens its
    spread slowly, and any quota it still cannot fill is offered to the other features.
    """
    if quota <= 0:
        return []
    total = sum(feature.weight for feature in features)
    shares = {feature.name: round(quota * feature.weight / total) for feature in features}
    shares[features[0].name] += quota - sum(shares.values())
    rows: list[TileRow] = []

    def draw(feature: Feature, want: int) -> int:
        got = misses = 0
        while got < want and misses < 4000:
            widen = 1.0 + misses / 250.0
            lon = rng.gauss(feature.lon, feature.sigma_lon * widen)
            lat = rng.gauss(feature.lat, feature.sigma_lat * widen)
            zoom = rng.choices(feature.zooms, weights=feature.zoom_weights, k=1)[0]
            x, y = lonlat_to_tile(lon, lat, zoom)
            key = (zoom, x, y)
            if key in taken:
                misses += 1
                continue
            center_lon, center_lat = tile_center(x, y, zoom)
            province = provinces.locate(center_lon, center_lat)
            if province is None or (required_name is not None and province.name != required_name):
                misses += 1
                continue
            taken.add(key)
            rows.append((zoom, x, y, center_lon, center_lat, province.name, province.adcode, f"{category}:{feature.name}"))
            got += 1
        return got

    short = 0
    for feature in features:
        short += shares[feature.name] - draw(feature, shares[feature.name])
    for _ in range(2):  # offer the unfilled remainder to the features that still have room
        if short <= 0:
            break
        for feature in features:
            short -= draw(feature, max(0, short))
            if short <= 0:
                break
    return rows


def sample_targeted(
    provinces: ChinaProvinces,
    existing: set[tuple[int, int, int]],
    edge_tiles: int = 5000,
    province_tiles: int = 400,
    seed: int = 2026,
    edge_features: tuple[Feature, ...] = EDGE_FEATURES,
    province_features: dict[str, tuple[Feature, ...]] | None = None,
) -> list[TileRow]:
    """Plan new tiles: ``edge_tiles`` over the edge features and ``province_tiles`` per target province.

    ``existing`` holds (z, x, y) keys already in the catalog; they are never proposed again.
    A province whose polygon cannot supply its quota (tiny Macau) returns fewer tiles.
    """
    province_features = PROVINCE_FEATURES if province_features is None else province_features
    rng = random.Random(seed)
    taken = set(existing)
    rows = _fill(provinces, edge_features, edge_tiles, rng, taken, "target_edge")
    for name, features in province_features.items():
        rows += _fill(provinces, features, province_tiles, rng, taken, "target_province", required_name=name)
    return rows


def summarize_plan(rows: list[TileRow]) -> str:
    """Human-readable counts by group, zoom and province for a planned batch."""
    from collections import Counter

    groups = Counter(row[7].split(":")[0] for row in rows)
    zooms = Counter(row[0] for row in rows)
    provinces = Counter(row[5] for row in rows if row[7].startswith("target_province"))
    lines = [f"planned {len(rows):,} new tiles: {dict(groups)}", f"zoom: {dict(sorted(zooms.items()))}"]
    lines += [f"  {name}: {count:,}" for name, count in provinces.items()]
    return "\n".join(lines)
