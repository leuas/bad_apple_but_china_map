"""V5-D. Recover thin strokes and gaps by selecting, not drawing, solar edges."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import faiss
import numpy as np

from .features import apply_d4
from .sun_camera import N, Search, _grid, cost, fit, stationary, targets, valid, views
from .sun_ensemble import (ROOT as C, Choice, activity, consensus, coordinate, neighbors,
                           original, predicted_flow)
from .sun_event_bank import Disks
from .sun_joint import _active, _cos
from .sun_matcher import THRESHOLD, TURNS
from .sun_regions import sample

ROOT = Path("output/sun_v5d")


def thin(mask, radius):
    """Pixels bracketed by the opposite class on either axis; no wraparound."""
    marked = np.zeros_like(mask,dtype=bool)
    for axis in (-1,-2):
        a = np.swapaxes(mask,axis,-1)
        out = np.swapaxes(marked,axis,-1)
        center = a[...,radius:-radius]
        out[...,radius:-radius] |= (center!=a[...,:-2*radius]) & (center!=a[...,2*radius:])
    return marked


def shape_error(luma,goal):
    """A narrow negative space matters as much as a narrow bright stroke."""
    mask = goal>=.5
    shape = np.clip((luma-THRESHOLD)/30+.5,0,1)
    gy,gx = np.gradient(goal,axis=(-2,-1))
    attention = 1+3*np.hypot(gx,gy)+2*thin(mask,5)
    wrong = (luma>=THRESHOLD)!=mask
    error = ((.55*wrong+.45*(shape-goal)**2)*attention).mean((-2,-1))
    return error.mean(1)+.12*error.max(1)


def appearance(luma,goal,reference):
    """Penalize bright islands and texture jumps only in like-tone interiors."""
    bright = goal>.85
    area = bright.sum((1,2)).clip(1)
    mean = (luma*bright).sum((2,3))/area
    contrast = np.sqrt(np.maximum(0,(luma**2*bright).sum((2,3))/area-mean**2))
    # Do not suppress texture at the limb, or tune brightness to each pixel.
    interior = goal.mean((1,2))>.82
    mismatch = np.maximum(0,abs(mean-reference)-10)+.5*np.maximum(0,abs(contrast-29)-9)
    hot = np.maximum(0,luma-184).mean((1,2,3))
    return .00055*(mismatch*interior).mean(1)+.003*hot


def field_reference(goals,rows):
    """Neighbor reference levels measured on the previous, unmodified wall."""
    means = np.asarray(rows)
    result = np.full_like(means,122.)
    pure = goals.mean((2,3))>.82
    for cell in range(64):
        adj = list(neighbors(cell))
        weight = pure[:,adj]
        result[:,cell] = (244+(means[:,adj]*weight).sum(1))/(2+weight.sum(1))
    return result.clip(108,134)


def _descriptor(pixels):
    v = pixels.reshape(len(pixels),-1)
    # A near-blank field should not beat a faint narrow arc by area alone.
    centered = v-v.mean(1,keepdims=True)
    return np.ascontiguousarray(v+.16*centered/np.maximum(.12,v.std(1,keepdims=True)),dtype="f")


class DetailIndex:
    def __init__(self,search):
        self.search = search
        self.sites = np.concatenate([sites for _,sites,_ in search.indices])
        self.room = np.concatenate([room for _,_,room in search.indices])
        self.index = faiss.IndexFlatL2(192)
        for offset in range(0,len(self.sites),8192):
            batch = self.sites[offset:offset+8192]
            pixels = sample(search.disks.gray,batch,np.array([1]),2)[:,0].astype("f")
            self.index.add(_descriptor(np.clip((pixels-THRESHOLD)/48+.5,0,1)))

    def recall(self,g,seeds,hard):
        n = len(g)
        mass = g.mean((1,2))
        key = int(np.argmin(abs(mass-.5)))
        # Include the most informative frame even if a finger or narrow gap
        # disappears before the midpoint.
        frames = sorted({key,n//2,n//4,3*n//4} if hard else {key,n//2})
        low = g[frames].reshape(len(frames),12,2,16,2).mean((2,4))
        queries = np.stack([apply_d4(low,t) for t in TURNS],1).reshape(-1,12,16)
        _,ids = self.index.search(_descriptor(queries),96)
        result = list(seeds)
        for k,group in enumerate(ids):
            for x,y,w,t,_ in self.sites[group[self.room[group]>=n][:8 if hard else 4]]:
                result.append((x,y,w,t,TURNS[k%4]))
        return np.unique(result,axis=0)


def evaluate_paths(disks,sites,paths,g,fine,flow,ref,start,weak):
    n = len(g)
    low = views(disks.gray,sites,paths,_grid(32))
    held_sites = sites.copy()
    held_sites[:,3] += 1
    held = views(disks.gray,held_sites,paths[:,:-1],_grid(32))
    detail,excess = activity(low,held)
    prediction = predicted_flow(low)
    target = flow[None,:-2]
    match = _cos(prediction[:,:,:2],target[:,:,:2])*_active(prediction)*_active(target)
    fidelity = cost(disks.gray,sites,paths,g)
    high = views(disks.fine,sites,paths,_grid(64))
    energy = (.48*fidelity+.72*shape_error(high,fine)+appearance(high,fine,ref)
              +(.058 if weak else .024)*excess-.0032*detail-.015*match.mean(1))
    result = []
    for k in energy.argsort():
        site,path = sites[k],paths[k]
        if not valid(disks,site,path):
            continue
        x,y,w,t,_ = site
        keys = tuple((start+i,disks.rows[t+i]["id"],x,y,w) for i in range(n))
        result.append(Choice(start,site,path,prediction[k],float(fidelity[k]),float(energy[k]),keys))
        if len(result)==6:
            break
    return result


def proposals(index,shots,start,g,fine,flow,ref,weak):
    disks = index.search.disks
    n = len(g)
    single = len(shots)==1
    seeds = []
    for shot in shots:
        site = original(disks,shot)
        site[3] += start-shot["start"]
        section = disks.slices[shot["event"]]
        if section.start<=site[3]<=section.stop-n:
            seeds.append(site)
    baseline = []
    if single:
        baseline = evaluate_paths(disks,np.array(seeds),np.array([shots[0]["path"]]),
                                  g,fine,flow,ref,start,weak)
        if g.max()<.5 or (g.mean()<.012 and g.mean((1,2)).max()<.07):
            return baseline
    hard = weak or (single and (shots[0]["loss"]>.07 or thin(g>.5,3).mean()>.006))
    sites = index.recall(g,seeds,hard) if single else index.search.candidates(g,seeds)
    if not len(sites):
        return baseline
    small = g.reshape(n,12,2,16,2).mean((2,4))
    field = g.mean()>.96 or g.mean()<.025
    fixed = np.repeat(stationary(n)[None],len(sites),axis=0)
    reduced = views(disks.gray,sites,fixed,_grid(16))
    # Cheap prescreen, reserving some slots for genuine structure change.
    motion = np.median(abs(np.diff(reduced,axis=1)).mean((2,3)),axis=1)
    error = cost(disks.gray,sites,fixed,small)
    count = 14 if hard else (6 if single else 4)
    top = np.unique(np.r_[error.argsort()[:count],(error-.006*np.minimum(motion,8)).argsort()[:count]])
    sites,fixed = sites[top],fixed[top]
    if field:
        tracked = fixed
    else:
        linear = fit(disks.gray,sites,fixed,small,flow,"b1")
        tracked = fit(disks.gray,sites,linear,g,flow,"b3")
    if single:
        sites = np.vstack([seeds[0],sites])
        tracked = np.concatenate([[shots[0]["path"]],tracked])
    scores = cost(disks.gray,sites,tracked,g)
    rough = sum(s["loss"]*len(s["path"]) for s in shots)/n
    if not single and scores.min()>rough+.06:
        return []
    top = np.unique(np.r_[[0],scores.argsort()[:(8 if hard else 4)]])
    sites,tracked = sites[top],tracked[top]
    if not field:
        refined = fit(disks.fine,sites,tracked,fine,flow,"d")
        paths = np.concatenate([tracked,refined])
        sites = np.tile(sites,(2,1))
    else:
        paths = tracked
    choices = evaluate_paths(disks,sites,paths,g,fine,flow,ref,start,weak)
    budget = .009 if single else min(.027,.27/n)
    return baseline+[c for c in choices if c.loss<=rough+budget]


def windows(shots):
    for i,s in enumerate(shots):
        yield i,i+1
        for j in range(i+2,min(len(shots),i+4)+1):
            duration = shots[j-1]["stop"]-s["start"]
            if duration>60:
                break
            if duration>=36 or min(len(t["path"]) for t in shots[i:j])<=6:
                yield i,j


def references(movie,goals):
    from .sun_diagnostics import _decode, PIXELS
    means = []
    with _decode(movie) as stream:
        for _ in range(N):
            y = np.frombuffer(stream.read(PIXELS),np.uint8).reshape(8,120,8,160)
            means.append((y[:,1:-1,:,1:-1].mean((1,3)).ravel()-16)*255/219)
    return field_reference(goals,means)


def plan(video,root=ROOT):
    began = time.perf_counter()
    root.mkdir(parents=True,exist_ok=True)
    if (root/"plan.json").exists():
        raise FileExistsError("Already planned V5-D")
    faiss.omp_set_num_threads(2)
    catalog = (C/"catalog.json").read_text()
    disks = Disks(json.loads(catalog)["events"],2048,fine=True)
    index = DetailIndex(Search(disks))
    goals,flow,fine = targets(video,fine=True)
    guides = consensus(flow)
    reference = references(C/"c.mp4",goals)
    old = json.loads((C/"c/shots.json").read_text())
    audit = json.loads((C/"c/attribution.json").read_text())["shots"]
    by_cell = defaultdict(list)
    for shot,row in zip(old,audit,strict=True):
        by_cell[shot["cell"]].append(dict(shot,weak=row["mostly_static_texture"]))
    graphs,initial = [],[]
    tried,feasible = Counter(),Counter()
    for cell in range(64):
        shots = by_cell[cell]
        edges,baseline = defaultdict(list),[]
        for i,j in windows(shots):
            a,b = shots[i]["start"],shots[j-1]["stop"]
            tried[b-a] += 1
            use = shots[i:j]
            options = proposals(index,use,a,goals[a:b,cell],fine[a:b,cell],guides[a:b,cell],
                                reference[a:b,cell],any(t["weak"] for t in use))
            if options:
                feasible[b-a] += 1
            if j==i+1:
                baseline.append(options[0])
            edges[j].extend((i,c) for c in options)
        graphs.append(edges)
        initial.append(baseline)
        if cell%8==7:
            print("V5-D",cell+1,"cells",round(time.perf_counter()-began,1),"s",flush=True)
    plans = []
    for cell,sequence in enumerate(coordinate(graphs,initial,flow)):
        for choice in sequence:
            x,y,w,t,turn = map(int,choice.site)
            plans.append(dict(cell=cell,start=choice.start,stop=choice.stop,x=x,y=y,width=w,turn=turn,
                              event=disks.keys[t],index=disks.local[t],loss=choice.loss,path=choice.path.tolist()))
    print("Selected",len(plans),"shots",flush=True)
    (root/"catalog.json").write_text(catalog)
    (root/"plan.json").write_text(json.dumps(dict(plans={"d":plans},candidates=index.search.count,
        windows=tried,feasible=feasible,seconds=time.perf_counter()-began),allow_nan=False))
