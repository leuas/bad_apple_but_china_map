from types import SimpleNamespace

import numpy as np
import pytest

from badapple_china import sun_library as lib
from badapple_china.sun_fronts import Proposal, select
from badapple_china.sun_matcher import Clip


def test_inward_outward_and_dim_are_not_the_same_property():
    # Positive x is outward in the western half of the detector.
    sweep = np.broadcast_to(np.arange(16)[None,None,:] < 3*np.arange(7)[:,None,None], (7,12,16))
    views = np.stack([sweep, sweep[:,:,::-1], ~sweep, np.ones_like(sweep)])*110
    sites = np.tile([910,500,32,30,0],(4,1))
    masks, _, _, radial = lib.front_masks("20110607-rise", sites, views)
    assert radial[0] > .9 and radial[1] < -.9 and radial[3] == 0
    assert masks["outflow"].tolist() == [True,False,True,False]
    assert masks["return"].tolist() == [False,True,False,False]
    assert masks["dimming"].tolist() == [False,False,True,False]
    assert not lib.front_masks("20170906",sites,views)[0]["return"].any()


def test_resolve_preserves_bounds_and_never_wraps():
    clip = dict(event="a", start=1, frames=3, x=10, y=20, width=48)
    catalog = {"a":[dict(epoch=i) for i in (10,82,154,226)]}
    rows, box = lib.resolve(clip,catalog)
    assert [r["epoch"] for r in rows] == [82,154,226]
    assert box == (10,20,58,56)
    for bad in (dict(start=-1),dict(frames=4),dict(x=2030),dict(width=47)):
        with pytest.raises(ValueError):
            lib.resolve(clip | bad,catalog)
    catalog["a"][2]["epoch"] = 82
    with pytest.raises(ValueError):
        lib.resolve(clip,catalog)


def test_index_query_rejects_catalog_drift_and_bad_tags(tmp_path,monkeypatch):
    monkeypatch.setattr(lib,"LIBRARY",tmp_path)
    (tmp_path/"catalog.json").write_text("{}")
    with lib.sqlite3.connect(tmp_path/"clips.sqlite") as db:
        db.execute("create table metadata(catalog_sha256 text)")
        db.execute("insert into metadata values ('wrong digest')")
    with pytest.raises(ValueError,match="catalog"):
        list(lib.clips("loops"))
    with pytest.raises(ValueError,match="category"):
        list(lib.clips("wrong"))


def test_new_search_reserves_prior_front_sources():
    disks = SimpleNamespace(keys=["a"]*10)
    candidate = Proposal((0,0,40,30), 1, 6, 1, Clip(120,60,32,0), .1, 1)
    assert not select([candidate],disks,overrides=[("a",136,72,0,4)])
    assert select([candidate],disks,overrides=[("a",136,72,6,8)]) == [candidate]
