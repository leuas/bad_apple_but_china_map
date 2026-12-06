import math

from badapple_china.geo import haversine_km, lonlat_to_tile, point_in_geometry, tile_center


def test_tile_center_round_trip():
    for zoom in (10, 11, 12):
        x, y = lonlat_to_tile(116.4, 39.9, zoom)
        lon, lat = tile_center(x, y, zoom)
        assert lonlat_to_tile(lon, lat, zoom) == (x, y)


def test_polygon_hole_is_excluded():
    geometry = {
        "type": "Polygon",
        "coordinates": [
            [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]],
            [[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]],
        ],
    }
    assert point_in_geometry(2, 2, geometry)
    assert not point_in_geometry(5, 5, geometry)
    assert not point_in_geometry(12, 2, geometry)


def test_haversine_known_distance():
    assert math.isclose(haversine_km((0, 0), (1, 0)), 111.195, rel_tol=1e-4)
