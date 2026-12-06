import json

import pytest

from badapple_china.catalog import connect, plan_range, plan_targeted
from badapple_china.geo import ChinaProvinces, lonlat_to_tile
from badapple_china.targeted import PRESETS, Feature, Preset, sample_targeted, summarize_plan


def square(name, code, west, south, east, north):
    ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    return {"type": "Feature", "properties": {"name": name, "adcode": code}, "geometry": {"type": "Polygon", "coordinates": [ring]}}


@pytest.fixture
def provinces(tmp_path):
    path = tmp_path / "china.json"
    features = [square("甲省", "100000", 100.0, 30.0, 102.0, 32.0), square("乙市", "200000", 110.0, 20.0, 110.3, 20.3)]
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}), "utf-8")
    return ChinaProvinces(path)


EDGE = (Feature("lake", 101.0, 31.0, 0.2, 0.2), Feature("ridge", 100.5, 30.5, 0.2, 0.2, 2.0), Feature("sea", 105.0, 25.0, 0.2, 0.2))
SMALL = {"乙市": (Feature("seawall", 110.15, 20.15, 0.02, 0.02, 1.0, (15, 16), (0.4, 0.6)),)}


def test_plan_hits_quotas_stays_inside_china_and_is_unique(provinces):
    rows = sample_targeted(provinces, set(), 300, 50, seed=1, edge_features=EDGE, province_features=SMALL)
    edge = [row for row in rows if row[7].startswith("target_edge")]
    assert len(edge) == 300  # points over the open sea are rejected, not counted
    assert all(row[5] == "甲省" for row in edge)
    assert {row[0] for row in edge} <= {13, 14, 15}
    assert len({row[:3] for row in rows}) == len(rows)
    city = [row for row in rows if row[5] == "乙市"]
    assert 0 < len(city) <= 50 and {row[0] for row in city} <= {15, 16}
    assert "乙市: " in summarize_plan(rows)


def test_plan_never_repeats_existing_tiles(provinces):
    first = sample_targeted(provinces, set(), 200, 0, seed=2, edge_features=EDGE, province_features={})
    taken = {row[:3] for row in first}
    second = sample_targeted(provinces, taken, 200, 0, seed=2, edge_features=EDGE, province_features={})
    assert not taken & {row[:3] for row in second}


def test_province_quota_is_capped_by_what_the_polygon_can_hold(provinces):
    rows = sample_targeted(provinces, set(), 0, 5000, seed=3, edge_features=EDGE[:1], province_features=SMALL)
    city = [row for row in rows if row[5] == "乙市"]
    assert 0 < len(city) < 5000  # a tiny province supplies fewer tiles than its quota


def test_targeted_plan_appends_rows_once_and_resumes(provinces, tmp_path, monkeypatch):
    import badapple_china.catalog as catalog

    monkeypatch.setattr(
        catalog,
        "sample_targeted",
        lambda p, e, n, k, s, *_: sample_targeted(p, e, n, k, s, edge_features=EDGE, province_features=SMALL),
    )
    db = connect(tmp_path / "catalog.sqlite3")
    x, y = lonlat_to_tile(101.0, 31.0, 13)
    db.execute(
        "INSERT INTO tiles (z,x,y,lon,lat,province,province_code,sample_zone) VALUES (13,?,?,101,31,'甲省','100000','old')", (x, y)
    )
    db.commit()
    plan = plan_targeted(db, provinces, 120, 20, seed=4)
    count = db.execute("SELECT COUNT(*) FROM tiles").fetchone()[0]
    assert plan["first_new_id"] == 1 and count == 1 + plan["inserted"]
    assert db.execute("SELECT sample_zone FROM tiles WHERE id=1").fetchone()[0] == "old"  # existing row untouched
    assert db.execute("SELECT COUNT(*) FROM tiles WHERE id > 1 AND status='queued'").fetchone()[0] == plan["inserted"]
    again = plan_targeted(db, provinces, 120, 20, seed=4)  # a rerun resumes, it never plans a second batch
    assert again == plan and db.execute("SELECT COUNT(*) FROM tiles").fetchone()[0] == count


def test_province_only_preset_plans_a_separate_batch_and_reports_its_id_range(provinces, tmp_path):
    db = connect(tmp_path / "catalog.sqlite3")
    main = Preset("targeted_plan", 100, 10, 1, EDGE, SMALL)
    top_up = Preset("targeted_plan:top_up", 0, 30, 2, EDGE, {"甲省": (Feature("reservoir", 101.0, 31.0, 0.2, 0.2),)})
    first = plan_targeted(db, provinces, 100, 10, 1, main)
    second = plan_targeted(db, provinces, 0, 30, 2, top_up)
    assert second["first_new_id"] == first["first_new_id"] + first["inserted"]  # a second batch, not a replay
    assert second["inserted"] == 30
    since, until = plan_range(db, top_up)
    assert db.execute("SELECT COUNT(*), MIN(province), MAX(province) FROM tiles WHERE id > ? AND id <= ?", (since, until)).fetchone()[:] == (30, "甲省", "甲省")
    assert plan_targeted(db, provinces, 0, 30, 2, top_up) == second
    with pytest.raises(RuntimeError):
        plan_range(db, Preset("targeted_plan:none", 0, 1, 1, EDGE, SMALL))


def test_shipped_presets_cover_the_missing_provinces():
    assert set(PRESETS["main"].province_features) == {"北京市", "天津市", "宁夏回族自治区", "河南省", "澳门特别行政区"}
    assert set(PRESETS["shanxi"].province_features) == {"山西省"} and PRESETS["shanxi"].edge_tiles == 0
    assert all(f.zooms == (13, 14, 15) for f in PRESETS["shanxi"].province_features["山西省"])
