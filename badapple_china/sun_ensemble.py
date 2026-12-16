"""V5-C: select whole takes jointly with adjacent co-moving contours."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import time

import faiss
import numpy as np

from .sun_camera import N, ROOT as B, Search, _grid, cost, fit, stationary, targets, valid, views
from .sun_event_bank import Disks
from .sun_flow import solar_flow
from .sun_joint import _active, _cos
from .sun_motion import structure

ROOT = Path("output/sun_v5c")


def neighbors(cell):
    for other in (cell-8,cell+8,cell-1,cell+1):
        if 0 <= other < 64 and abs(cell%8-other%8) <= 1:
            yield other


def shared(a,b):
    """Only borrow motion from reasonably parallel, supported target edges."""
    return (_active(a) & _active(b) & (_cos(a[...,:2],b[...,:2])>.7)
            & (np.linalg.norm(a[...,:2],axis=-1)>.2) & (np.linalg.norm(b[...,:2],axis=-1)>.2))


def consensus(flow):
    result = flow.copy()
    for cell in range(64):
        own = flow[:,cell]
        total = own[:,:2]*2
        weight = np.full(N,2.)
        for other in neighbors(cell):
            adj = flow[:,other]
            agree = shared(own,adj)
            total[agree] += adj[agree,:2]
            weight[agree] += 1
        result[:,cell,:2] = total/weight[:,None]
    return result


def neighbor_report(target,sources,support):
    """Measure a pair once, excluding cuts and comparing identical triples too."""
    pairs = [(i,j) for i in range(64) for j in neighbors(i) if j>i]
    left,right = np.array(pairs).T
    eligible = shared(target[:,left],target[:,right])
    supported = {k:eligible & ok[:,left] & ok[:,right] for k,ok in support.items()}
    common = np.logical_and.reduce(list(supported.values()))
    result = dict(eligible=int(eligible.sum()),common=int(common.sum()),
                  definition="Right/down neighbors with target confidence >=0.1, speed >0.2 and cosine >0.7. "
                             "Compare decoded uninterrupted triples with reliable flow in both cells. "
                             "Opposed means cosine <0; common uses identical pairs in both movies.")
    for mode,vectors in sources.items():
        cos = _cos(vectors[:,left,:2],vectors[:,right,:2])
        def describe(mask):
            return dict(pairs=int(mask.sum()),mean_cosine=float(cos[mask].mean()) if mask.any() else None,
                        opposed=int((cos[mask]<0).sum()))
        result[mode] = dict(valid=describe(supported[mode]),matched=describe(common))
    return result


def activity(luma,held):
    """H[t] = new exposure at the old pose. Do not credit pans or gain changes."""
    natural = structure(luma[:,:-1],held)
    # Median suppresses a single flash; a small floor avoids rewarding dim noise.
    detail = np.median(natural,axis=1)
    solar = np.abs(held-luma[:,:-1]).mean((1,2,3))
    camera = np.abs(luma[:,1:]-held).mean((1,2,3))
    excess = np.maximum(0,camera-1.6*solar)/(solar+camera+.5)
    return np.minimum(detail,6),excess


def predicted_flow(luma):
    """Same 16x12 flow estimator as the decoded review, no triples across cuts."""
    count,n = luma.shape[:2]
    pooled = luma.reshape(count,n,12,2,16,2).mean((3,5))
    triples = np.stack([pooled[:,:-2],pooled[:,1:-1],pooled[:,2:]],axis=2)
    return solar_flow(triples.reshape(-1,3,12,16),np.full(count*(n-2),160)).reshape(count,n-2,3)


@dataclass
class Choice:
    start: int
    site: np.ndarray
    path: np.ndarray
    flow: np.ndarray
    loss: float
    energy: float
    keys: tuple

    @property
    def stop(self):
        return self.start+len(self.path)


def score_paths(disks,sites,paths,goal,flow,start,limit):
    """Filter on fidelity before ranking motion. A quiet background stays locked."""
    loss = cost(disks.gray,sites,paths,goal)
    keep = np.flatnonzero(loss<=limit+1e-7)
    if not len(keep):
        return []
    sites,paths,loss = sites[keep],paths[keep],loss[keep]
    luma = views(disks.gray,sites,paths,_grid(32))
    advance = sites.copy()
    advance[:,3] += 1
    held = views(disks.gray,advance,paths[:,:-1],_grid(32))
    detail,excess = activity(luma,held)
    predicted = predicted_flow(luma)
    target = flow[None,:-2]
    match = np.where(_active(predicted),_cos(predicted[:,:,:2],target[:,:,:2]),0)
    alignment = (match*_active(target)).mean(1)
    # Keep bright texture, not clipped cores or an image-wide exposure spike.
    clipped = (luma>232).mean((1,2,3))
    jump = abs(np.diff(luma.mean((2,3)),axis=1)).max(1)
    energy = loss + .028*excess - .0038*detail - .013*alignment + .09*clipped + .00035*np.maximum(0,jump-26)
    options = []
    for k in energy.argsort():
        site,path = sites[k],paths[k]
        if not valid(disks,site,path):
            continue
        x,y,w,t,_ = site
        keys = tuple((start+i,disks.rows[t+i]["id"],x,y,w) for i in range(len(path)))
        options.append(Choice(start,site,path,predicted[k],float(loss[k]),float(energy[k]),keys))
        if len(options)==8:
            break
    return options


def original(disks,shot):
    t = disks.slices[shot["event"]].start+shot["index"]
    return np.array([shot["x"],shot["y"],shot["width"],t,shot["turn"]])


def alternatives(search,shots,goal,flow,start):
    disks = search.disks
    n = len(goal)
    seeds = []
    for shot in shots:
        site = original(disks,shot)
        site[3] -= shot["start"]-start
        section = disks.slices[shot["event"]]
        if section.start<=site[3]<=section.stop-n:
            seeds.append(site)
    limit = sum(s["loss"]*len(s["path"]) for s in shots)/n
    single = len(shots)==1
    options = []
    if single:
        options = score_paths(disks,np.array(seeds),np.array([shots[0]["path"]]),goal,flow,start,np.inf)
        if goal.mean()<.025 or n>65:
            return options
    sites = search.candidates(goal,seeds)
    if not len(sites):
        return options
    small = goal.reshape(n,12,2,16,2).mean((2,4))
    still = np.repeat(stationary(n)[None],len(sites),axis=0)
    data = views(disks.gray,sites,still,_grid(16))
    motion = np.median(structure(data[:,:-1],data[:,1:]),axis=1)
    error = cost(disks.gray,sites,still,small)
    # Include both the closest silhouettes and active alternatives.
    top = np.unique(np.r_[error.argsort()[:6],(error-.009*np.minimum(motion,6)).argsort()[:10]])
    sites,still = sites[top],still[top]
    if goal.mean()>.975:
        paths = still
    else:
        linear = fit(disks.gray,sites,still,small,flow,"b1")
        tracked = fit(disks.gray,sites,linear,goal,flow,"b3")
        if single:
            # Also re-use the exact B3 sequence with less camera travel.
            sites = np.vstack([sites,seeds[0]])
            tracked = np.concatenate([tracked,[shots[0]["path"]]])
        center = tracked.mean(1,keepdims=True)
        paths = np.concatenate([tracked,center+.65*(tracked-center),center+.3*(tracked-center)])
        sites = np.tile(sites,(3,1))
    budget = .012 if single else min(.045,.33/n)
    options.extend(score_paths(disks,sites,paths,goal,flow,start,limit+budget))
    return options


def best_sequence(edges,count,occupied,adjacent):
    """One coordinate-descent step: minimize the whole timeline, not frame votes."""
    scores = np.full(count+1,np.inf)
    scores[0] = 0
    back = {}
    for end in range(1,count+1):
        for begin,choice in edges[end]:
            if not occupied.isdisjoint(choice.keys):
                continue
            n = len(choice.path)
            # Joining must actually remove an edit. No boundary nudges/padding.
            total = scores[begin]+n*choice.energy+.18+(.13 if n==4 else 0)
            for mask,neighbor in adjacent:
                span = slice(choice.start,choice.stop-2)
                aligned = mask[span] & _active(neighbor[span]) & _active(choice.flow)
                cosine = _cos(choice.flow[:,:2],neighbor[span,:2])
                total -= .019*cosine[aligned].sum()
            if total<scores[end]:
                scores[end] = total
                back[end] = begin,choice
    selected = []
    while count:
        count,choice = back[count]
        selected.append(choice)
    return selected[::-1]


def coordinate(graphs,initial,flow):
    # Initialize with all B3 holds reserved. Updating one cell frees only its
    # own observations, so the previous path remains feasible at every step.
    selected = initial.copy()
    occupied = {key for seq in selected for c in seq for key in c.keys}
    if len(occupied)!=64*N:
        raise ValueError("Expected disjoint B3 exposures and base fields")
    vectors = np.zeros((N,64,3))
    def update(cell):
        vectors[:,cell] = 0
        for c in selected[cell]:
            vectors[c.start:c.stop-2,cell] = c.flow
            occupied.update(c.keys)
    for cell in range(64):
        update(cell)
    for order in (range(64),reversed(range(64)),range(64)):
        for cell in order:
            for c in selected[cell]:
                occupied.difference_update(c.keys)
            adjacent = [(shared(flow[:,cell],flow[:,j]),vectors[:,j]) for j in neighbors(cell)]
            selected[cell] = best_sequence(graphs[cell],len(initial[cell]),occupied,adjacent)
            update(cell)
    return selected


def plan(video,root=ROOT):
    began = time.perf_counter()
    root.mkdir(exist_ok=True,parents=True)
    if (root/"plan.json").exists():
        raise FileExistsError("Already planned V5-C")
    faiss.omp_set_num_threads(2)
    catalog = (B/"catalog.json").read_text()
    disks = Disks(json.loads(catalog)["events"],2048)
    search = Search(disks)
    goals,flow = targets(video)
    guides = consensus(flow)
    by_cell = defaultdict(list)
    for s in json.loads((B/"b3/shots.json").read_text()):
        by_cell[s["cell"]].append(s)
    graphs,initial = [],[]
    for cell in range(64):
        shots = by_cell[cell]
        edges = defaultdict(list)
        baseline = []
        for i,s in enumerate(shots):
            a = s["start"]
            for j in range(i+1,min(i+3,len(shots))+1):
                b = shots[j-1]["stop"]
                if j>i+1 and (b-a>36 or min(len(t["path"]) for t in shots[i:j])>7):
                    continue
                choices = alternatives(search,shots[i:j],goals[a:b,cell],guides[a:b,cell],a)
                if j==i+1:
                    baseline.append(choices[0])
                edges[j].extend((i,c) for c in choices)
        graphs.append(edges)
        initial.append(baseline)
        if cell%8==7:
            print("V5-C",cell+1,"cells",round(time.perf_counter()-began,1),"s",flush=True)
    plans = []
    for cell,sequence in enumerate(coordinate(graphs,initial,flow)):
        for choice in sequence:
            x,y,w,t,turn = map(int,choice.site)
            plans.append(dict(cell=cell,start=choice.start,stop=choice.stop,x=x,y=y,width=w,turn=turn,
                              event=disks.keys[t],index=disks.local[t],loss=choice.loss,path=choice.path.tolist()))
    print("Selected",len(plans),"shots;",sum(len(s["path"])==4 for s in plans),"four-frame shots",flush=True)
    (root/"catalog.json").write_text(catalog)
    (root/"plan.json").write_text(json.dumps(dict(plans={"c":plans},candidates=search.count,
                                                  seconds=time.perf_counter()-began),allow_nan=False))
