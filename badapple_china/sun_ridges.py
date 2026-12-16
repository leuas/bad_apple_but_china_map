"""Second detail pass: search thin structures missed by limb-centric retrieval."""

from collections import Counter
import json
from pathlib import Path
import time

import faiss
import numpy as np

from .features import apply_d4
from .sun_camera import N, _grid, fit, stationary, targets, views
from .sun_detail import ROOT as D, evaluate_paths, references, thin
from .sun_ensemble import consensus, original
from .sun_event_bank import Disks
from .sun_events import SEED
from .sun_matcher import THRESHOLD, TURNS
from .sun_regions import sample, valid_sites

ROOT = Path("output/sun_v5d2")


def _vectors(levels):
    """Combine tone and signed center-surround response: dark gaps are negative."""
    padded = np.pad(levels,((0,0),(1,1),(1,1)),mode="edge")
    surround = (padded[:,1:-1,:-2]+padded[:,1:-1,2:]+padded[:,:-2,1:-1]+padded[:,2:,1:-1])/4
    return np.ascontiguousarray(np.stack([levels,1.6*(levels-surround)],1).reshape(len(levels),-1),"f")


class Ridges:
    """Scan the same observation cube, retaining multi-crossing windows only."""

    def __init__(self,disks):
        self.disks = disks
        self.index = faiss.IndexFlatL2(96)
        rng = np.random.default_rng(SEED)
        rows = []
        for event,bounds in disks.slices.items():
            for width in (64,96,144,208,288):
                for _ in range(4):
                    n = 24000
                    theta = rng.uniform(0,2*np.pi,n)
                    radius = 411+width*rng.uniform(-.63,.63,n)
                    radius[::4] = rng.uniform(120,425,n//4)
                    x = (512+radius*np.cos(theta)-width/2).astype(int)
                    y = (512+radius*np.sin(theta)-.375*width).astype(int)
                    t = rng.integers(bounds.start,bounds.stop-3,n)
                    sites = np.column_stack((x,y,np.full(n,width),t,np.zeros(n,int)))
                    sites = sites[valid_sites(disks.invalid[event],sites)]
                    lum = sample(disks.gray,sites,np.array([0]))[:,0].astype("f")
                    on = lum>=THRESHOLD
                    crossed = thin(on,1)|thin(on,2)
                    keep = (crossed.sum((1,2))>=2)&(lum.max((1,2))>90)&(lum.min((1,2))<45)
                    rows.append(sites[keep])
                    self.index.add(_vectors(np.clip((lum[keep]-THRESHOLD)/48+.5,0,1)))
        self.sites = np.concatenate(rows)
        self.bounds = disks.slices

    def recall(self,goal):
        n = len(goal)
        low = goal.reshape(n,6,4,8,4).mean((2,4))
        peak = int(thin(goal>=.5,3).sum((1,2)).argmax())
        times = sorted({peak,n//2,n//4,3*n//4})
        query = np.stack([apply_d4(low[times],t) for t in TURNS],1).reshape(-1,6,8)
        _,ids = self.index.search(_vectors(query),36)
        hits = []
        for k,indices in enumerate(ids):
            shift = times[k//4]
            for x,y,w,t,_ in self.sites[indices]:
                bounds = self.bounds[self.disks.keys[t]]
                if bounds.start<=t-shift<=bounds.stop-n:
                    hits.append((x,y,w,t-shift,TURNS[k%4]))
        return np.unique(hits,axis=0)


def feature_loss(luma,goal):
    """Reward actual bright strokes, but require the two flanking gaps too."""
    binary = goal>=.5
    narrow = thin(binary,5)
    soft = np.clip((luma-THRESHOLD)/46+.5,0,1)
    weight = 1+5*narrow
    shape = ((soft-goal)**2*weight).mean((2,3))
    level = np.abs((luma-(10+goal*115))/128).mean((2,3))
    return shape.mean(1)+.2*shape.max(1)+.13*level.mean(1)


def options(bank,shot,start,g,fine,flow,ref):
    disks = bank.disks
    n = len(g)
    sites = bank.recall(g)
    if not len(sites):
        return []
    base = original(disks,shot)
    base[3] += start-shot["start"]
    sites = np.vstack([base,sites])
    small = g.reshape(n,12,2,16,2).mean((2,4))
    fixed = np.repeat(stationary(n)[None],len(sites),axis=0)
    errors = []
    for offset in range(0,len(sites),64):
        span = slice(offset,offset+64)
        levels = views(disks.gray,sites[span],fixed[span],_grid(16))
        errors.append(feature_loss(levels,small))
    top = np.unique(np.r_[0,np.concatenate(errors).argsort()[:18]])
    sites = sites[top]
    linear = fit(disks.gray,sites,fixed[top],small,flow,"b1")
    tracked = fit(disks.gray,sites,linear,g,flow,"b3")
    rank = feature_loss(views(disks.gray,sites,tracked,_grid(32)),g)
    top = rank.argsort()[:6]
    sites,tracked = sites[top],tracked[top]
    refined = fit(disks.fine,sites,tracked,fine,flow,"d")
    return evaluate_paths(disks,np.tile(sites,(2,1)),np.concatenate([tracked,refined]),
                          g,fine,flow,ref,start,False)


def cut_points(g):
    """Only reopen long holds when a feature repeatedly enters and leaves."""
    n = len(g)
    if n<12:
        return [0,n]
    change = abs(np.diff(g,axis=0)).mean((1,2))
    points = [0,n]
    for k in change.argsort()[::-1]:
        if change[k]<.085 or len(points)>=6:
            break
        if min(abs(k+1-b) for b in points)>=4:
            points.append(int(k+1))
    return sorted(points)


def select(bank,shot,g,fine,flow,ref,occupied,weak):
    start = shot["start"]
    n = len(g)
    disks = bank.disks
    base = original(disks,shot)
    old = evaluate_paths(disks,base[None],np.array([shot["path"]]),g,fine,flow,ref,start,weak)[0]
    points = cut_points(g) if shot["loss"]>.095 else [0,n]
    paths = {0:(0,[])}
    for end in points[1:]:
        best = (np.inf,[])
        for begin in points:
            if begin>=end:
                break
            whole = begin==0 and end==n
            if not whole and end-begin>15:
                continue
            section = slice(begin,end)
            candidates = options(bank,shot,start+begin,g[section],fine[section],flow[section],ref[section])
            if whole:
                candidates.insert(0,old)
            for choice in candidates:
                if not occupied.isdisjoint(choice.keys):
                    continue
                level = views(disks.fine,choice.site[None],choice.path[None],_grid(64))
                detail = feature_loss(level,fine[section])[0]
                total = paths[begin][0]+(end-begin)*(.5*choice.energy+detail)+(.20 if begin else 0)
                if total<best[0]:
                    best = total,paths[begin][1]+[choice]
        paths[end] = best
    return paths[n][1]


def plan(video,root=ROOT):
    began = time.perf_counter()
    root.mkdir(exist_ok=True,parents=True)
    if (root/"plan.json").exists():
        raise FileExistsError("Already planned V5-D2")
    faiss.omp_set_num_threads(2)
    catalog = (D/"catalog.json").read_text()
    disks = Disks(json.loads(catalog)["events"],2048,fine=True)
    bank = Ridges(disks)
    print("Ridge sites",len(bank.sites),flush=True)
    goals,flow,fine = targets(video,fine=True)
    flow = consensus(flow)
    reference = references(D/"d.mp4",goals)
    previous = json.loads((D/"d/shots.json").read_text())
    audit = json.loads((D/"d/attribution.json").read_text())["shots"]
    occupied = set()
    def keys(shot):
        x,y,w,t,_ = original(disks,shot)
        return [(shot["start"]+j,disks.rows[t+j]["id"],x,y,w) for j in range(len(shot["path"]))]
    for shot in previous:
        occupied.update(keys(shot))
    plans = []
    stats = Counter()
    for shot,row in zip(previous,audit,strict=True):
        cell,a,b = shot["cell"],shot["start"],shot["stop"]
        region = np.s_[a:b,cell]
        g = goals[region]
        weak = row["mostly_static_texture"]
        if not weak and (b-a>44 or (shot["loss"]<.095 and thin(g>.5,3).mean()<.009)):
            plans.append(shot)
            continue
        occupied.difference_update(keys(shot))
        seq = select(bank,shot,g,fine[region],flow[region],reference[region],occupied,weak)
        stats["searched"] += 1
        stats["extra_cuts"] += len(seq)-1
        for c in seq:
            x,y,w,t,turn = map(int,c.site)
            plans.append(dict(cell=cell,start=c.start,stop=c.stop,x=x,y=y,width=w,turn=turn,
                              event=disks.keys[t],index=disks.local[t],loss=c.loss,path=c.path.tolist()))
            occupied.update(c.keys)
        if stats["searched"]%32==0:
            print(stats,round(time.perf_counter()-began,1),flush=True)
    if len(occupied)!=N*64:
        raise ValueError("Incomplete or duplicate wall")
    (root/"catalog.json").write_text(catalog)
    (root/"plan.json").write_text(json.dumps(dict(plans={"d2":plans},candidates=len(bank.sites),
        stats=stats,seconds=time.perf_counter()-began),allow_nan=False))
