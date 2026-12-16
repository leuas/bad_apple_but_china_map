"""Motion-oriented, source-addressed AIA 171 Å clip library. No RGB duplicates."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np

from .sun_catalog import endpoint, utc
from .sun_event_bank import Disks, timelines
from .sun_events import Archive, ROOT, clock
from .sun_flow import solar_flow
from .sun_fronts import front_fit, scan
from .sun_regions import sample, valid_sites

LIBRARY = ROOT / "motion_library"
OUT = Path("output/sun_motion_library")
CATEGORIES = {
    "filament": ("Filament eruption", "appearance / sweep"),
    "outflow": ("Limb outflow", "hair / skirt"),
    "return": ("Inward motion", "retraction / descent"),
    "dimming": ("Rapid dimming", "fade out"),
    "expansion": ("Expanding arcs", "expansion / turn"),
    "loops": ("Steady loops", "figure interior"),
    "corona": ("Faint corona", "space background"),
}

# Short listings avoid the server's automatic decimation. A sequence ends
# before the next starts: never bridge the 2011 gap or change cadence mid-clip.
# listing start, first observation, nominal step seconds, number of exposures
EXTRA = {
    "20110607-rise": (1307426400, 1307426436, 96, 60),
    "20110607-return": (1307433600, 1307433648, 96, 60),
    "20120831-fast": (1346439600, 1346441255, 36, 120),
    "20170910-limb": (1505056500, 1505058117, 36, 150),
}


def collect():
    archive = Archive()
    LIBRARY.mkdir(exist_ok=True)
    groups = timelines("c")
    cached = {r["epoch"]: r for group in groups.values() for r in group}
    for event, (start, first, step, count) in EXTRA.items():
        path = ROOT / f"short_{start}.json"
        url = endpoint("getJPX", startTime=utc(start), endTime=utc(start+7200),
                       sourceId=10, linked="true", verbose="true")
        archive.download(url, path, 100_000)
        listing = json.loads(path.read_text())
        if listing["message"]:
            raise ValueError(listing["message"])
        times = clock(listing["frames"], first, step, count)
        with ThreadPoolExecutor(max_workers=5) as pool:
            for row in pool.map(archive.fetch, [t for t in times if t not in cached]):
                cached[row["epoch"]] = row
        series = [cached[t] for t in times]
        if len({r["sha256"] for r in series}) != count or len({r["id"] for r in series}) != count:
            raise ValueError(f"Duplicate exposure in {event}")
        groups[event] = series
        print(event, len(series), series[0]["utc"], series[-1]["utc"],
              Counter(np.diff(times).tolist()), flush=True)
    path = LIBRARY/"catalog.json"
    if path.exists() and json.loads(path.read_text()) != groups:
        raise ValueError("Archive changed; preserve the original clip references")
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(groups, indent=2))
    tmp.replace(path)
    print(len(cached), "unique observations")


def front_masks(event, sites, views):
    """Visual search tags, not a physical identification of individual parcels."""
    fit, spread, normal = front_fit(views, direction=True)
    x,y,w,start,_ = sites.T
    centers = np.column_stack((x+w/2-512, y+3*w/8-512))
    radius = np.linalg.norm(centers, axis=1)
    norm = np.linalg.norm(normal, axis=1)
    radial = (centers*normal).sum(1) / np.maximum(radius*norm, 1e-6)
    delta = views[:, -1].mean((1,2)) - views[:, 0].mean((1,2))
    # Restrict event-specific names to the observed time and sector.
    filament = event.startswith("20120831") & (x < 470) & (y > 490)
    fallback = ((event == "20110607-return") | ((event == "20110607-rise") & (start >= 27)))
    masks = {"filament": filament, "outflow": (radius > 380) & (radial > .55),
             "return": fallback & (x>512) & (radial < -.55), "dimming": delta < -30}
    return masks, fit, spread, radial


def front_rows(disks, banks):
    for length, all_sites in banks.items():
        for event, section in disks.slices.items():
            group = all_sites[(all_sites[:,3]>=section.start) & (all_sites[:,3]<section.stop)]
            for lo in range(0,len(group),512):
                sites = group[lo:lo+512].copy()
                sites[:,3] -= section.start
                views = sample(disks.gray[section],sites,np.arange(length),2)
                masks, fit, spread, radial = front_masks(event,sites,views)
                means = views.mean((2,3))
                change = means[:,-1]-means[:,0]
                for tag, match in masks.items():
                    score = fit * np.minimum(1, spread/2) * np.minimum(1, abs(change)/90)
                    if tag in ("outflow","return"):
                        score *= abs(radial)
                    for i in np.flatnonzero(match):
                        x,y,w,index,_ = sites[i]
                        yield (tag,event,int(index),length,int(x*2),int(y*2),int(w*2),
                               float(means[i].mean()),float(change[i]),float(radial[i]),
                               float(fit[i]),None,float(score[i]))


def field_rows(disks):
    """Longer windows: reliable outward divergence, stable textured bright fields, faint limb."""
    for event, section in disks.slices.items():
        gray = disks.gray[section]
        for w in (64,96,128):
            y,x = np.mgrid[12:1013-3*w//4:20,12:1013-w:20].reshape(2,-1)
            sites = np.column_stack((x,y,np.full(len(x),w),np.zeros((len(x),2),int)))
            sites = sites[valid_sites(disks.invalid[event],sites)]
            x,y = sites[:,:2].T
            radius = np.hypot(np.maximum(0,abs(x+w/2-512)-w/2),
                              np.maximum(0,abs(y+3*w/8-512)-3*w/8))
            for length in (24,60,150):
                for start in range(0,len(gray)-length+1, max(8,length//2)):
                    # Inspect the full time range; only store references and summaries.
                    views = sample(gray,sites,start+np.arange(length),2)
                    means = views.mean((2,3))
                    level = means.mean(1)
                    drift = means.std(1)
                    texture = views[:,::4].std((2,3)).mean(1)
                    masks = {
                        "loops": (level>95) & (level<160) & (texture>19) & (drift<9)
                                 & (means.min(1)>78) & ((views[:,::4]>=245).mean((1,2,3))<.025),
                        "corona": (radius>405) & (level>3) & (level<17) & (texture>1)
                                  & (means.max(1)<21) & (drift<3),
                    }
                    divergence = np.zeros(len(sites))
                    if length==24:
                        indices = np.where((texture>16) & (level>45) & (level<165) & (drift<25))[0]
                        if len(indices):
                            triples = np.stack([views[indices,i:i+3] for i in range(0,22,3)],axis=1)
                            patches = triples.reshape(-1,3,12,16)
                            _, detail = solar_flow(patches,np.full(len(patches),w),details=True)
                            div = detail["divergence"].reshape(len(indices),-1)
                            support = detail["divergence_confidence"].reshape(div.shape)>.15
                            expanding = ((div>.004)&support).sum(1)>=3
                            divergence[indices] = np.where(expanding, (div*support).sum(1)/support.sum(1).clip(1),0)
                            masks["expansion"] = divergence>.004
                    for tag,match in masks.items():
                        if tag=="expansion":
                            score = divergence
                        elif tag=="loops":
                            score = texture/(1+drift) * np.minimum(1,drift/2)
                        else:
                            score = 1/(1+abs(level-7)+drift)
                        for i in np.flatnonzero(match):
                            yield (tag,event,start,length,int(x[i]*2),int(y[i]*2),w*2,float(level[i]),
                                   float(means[i,-1]-means[i,0]),None,None,
                                   float(divergence[i]) if tag=="expansion" else None,float(score[i]))


def index():
    catalog = LIBRARY/"catalog.json"
    disks = Disks(json.loads(catalog.read_text()),2048)
    banks,_ = scan(disks)
    tmp = LIBRARY/"clips.partial"
    with sqlite3.connect(tmp) as db:
        db.executescript("""
            DROP TABLE IF EXISTS clips;
            DROP TABLE IF EXISTS metadata;
            CREATE TABLE metadata (catalog_sha256 TEXT);
            CREATE TABLE clips (
                tag TEXT, event TEXT, start INTEGER, frames INTEGER,
                x INTEGER, y INTEGER, width INTEGER, mean_y REAL, delta_y REAL,
                radial_cosine REAL, crossing_r2 REAL, divergence REAL, score REAL,
                PRIMARY KEY(tag,event,start,frames,x,y,width)
            );
        """)
        db.execute("INSERT INTO metadata VALUES (?)",(hashlib.sha256(catalog.read_bytes()).hexdigest(),))
        for rows in (front_rows(disks,banks),field_rows(disks)):
            db.executemany("INSERT INTO clips VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",rows)
        db.execute("CREATE INDEX ranked ON clips(tag,score DESC)")
        print(db.execute("SELECT tag,count(*),count(distinct event) FROM clips GROUP BY tag").fetchall())
    db.close()
    tmp.replace(LIBRARY/"clips.sqlite")


def clips(tag=None, *, length=None, event=None, limit=None):
    """Query the seven pools in source coordinates, before reflection or rotation."""
    if tag is not None and tag not in CATEGORIES:
        raise ValueError(f"Unknown motion category: {tag}")
    db = sqlite3.connect(f"file:{LIBRARY/'clips.sqlite'}?mode=ro",uri=True)
    try:
        db.row_factory = sqlite3.Row
        digest = hashlib.sha256((LIBRARY/"catalog.json").read_bytes()).hexdigest()
        if db.execute("SELECT catalog_sha256 FROM metadata").fetchone()[0] != digest:
            raise ValueError("Rebuild the index for the new catalog")
        filters = {k:v for k,v in (("tag",tag),("frames",length),("event",event)) if v is not None}
        where = " AND ".join(f"{key}=?" for key in filters) or "1"
        for row in db.execute(f"SELECT * FROM clips WHERE {where} ORDER BY score DESC LIMIT ?",
                              (*filters.values(), -1 if limit is None else limit)):
            yield dict(row)
    finally:
        db.close()


def resolve(clip, catalog):
    """Return the exact JPEG sequence and untransformed full-resolution ROI."""
    start, length = clip["start"], clip["frames"]
    rows = catalog[clip["event"]][start:start+length]
    x, y, width = clip["x"], clip["y"], clip["width"]
    box = (x, y, x+width, y+width*3//4)
    if start < 0 or length < 2 or len(rows) != length or not all(
            a["epoch"] < b["epoch"] for a,b in zip(rows,rows[1:])):
        raise ValueError("Invalid or incomplete clip interval")
    if min(x,y)<0 or width<=0 or width%4 or max(box)>2048:
        raise ValueError("Invalid solar rectangle")
    return rows, box


def front_bank(disks):
    """Deduplicate multiple tags on the same observations before FAISS retrieval."""
    if disks.groups != json.loads((LIBRARY/"catalog.json").read_text()):
        raise ValueError("The index refers to a different timeline")
    counts = defaultdict(Counter)
    by_length = defaultdict(set)
    for row in clips():
        length = row["frames"]
        if length > 12:
            continue
        section = disks.slices[row["event"]]
        i = section.start + row["start"]
        if i < section.start or i+length > section.stop:
            raise ValueError("Clip crosses an event boundary")
        by_length[length].add((row["x"]//2,row["y"]//2,row["width"]//2,i,0))
        counts[row["event"]][row["tag"]] += 1
    return {k:np.array(sorted(v)) for k,v in by_length.items()}, counts
