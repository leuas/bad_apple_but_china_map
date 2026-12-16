"""V5-B: optimize paths through real observations, never through target RGB."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import time

import faiss
import numpy as np
from PIL import Image

from .features import apply_d4
from .sun_eight import CELLS, EightBank, ROOT as BASE
from .sun_event_bank import Disks
from .sun_event_metrics import _target_pipe
from .sun_flow import target_flow
from .sun_matcher import THRESHOLD, TURNS
from .sun_regions import sample, valid_sites

ROOT = Path("output/sun_v5b")
MODES = ("b1", "b2", "b3")
N = 150
SIZE = (160, 120)
SIGNS = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])


def affine(site, path, output_width=160):
    """Inverse map from output pixel edges to native (2048) detector edges.

    site: 1024-space x/y/width, global exposure, fixed D4. path: screen-basis
    camera offset in base output pixels, angle in degrees, relative zoom.
    """
    x, y, width, _, turn = site
    dx, dy, angle, zoom = path
    sx, sy = SIGNS[int(turn)//2] * (width/80)
    c, s = np.cos(np.deg2rad(angle))/zoom, np.sin(np.deg2rad(angle))/zoom
    a, b, d, e = sx*c, -sx*s, sy*s, sy*c
    # Fit in the reference 160×120 coordinate system; serialize a direct
    # pixel-edge map for the actual destination. The detector center is fixed.
    factor = 160/output_width
    return (a*factor, b*factor, 2*x+width+sx*dx-80*a-60*b,
            d*factor, e*factor, 2*y+.75*width+sy*dy-80*d-60*e)


def corners(matrix,width=160):
    h = width*3//4
    return np.array([[0,0,1], [width,0,1], [width,h,1], [0,h,1]]) @ np.reshape(matrix, (2,3)).T


def valid(disks, site, path):
    """Conservative swept bounds, including bicubic support and archive mask."""
    event = disks.keys[site[3]]
    if site[3]+len(path) > disks.slices[event].stop:
        return False
    integral = disks.invalid[event]
    if np.array_equal(path,stationary(len(path))):
        # Exact V5-A crop followed by Lanczos; no samples outside that rectangle.
        return bool(valid_sites(integral,site[None])[0])
    for pose in path:
        xy = corners(affine(site, pose))/2
        x, y = np.floor(xy.min(0)).astype(int)-1
        r, b = np.ceil(xy.max(0)).astype(int)+1
        if min(x,y) < 12 or max(r,b) > 1012:
            return False
        if integral[b,r]+integral[y,x] != integral[b,x]+integral[y,r]:
            return False
    return True


def stationary(n):
    return np.tile([0., 0., 0., 1.], (n,1))


def constrain(path, widths, speed):
    """Scale the entire excursion, never clamp individual frames independently."""
    p = path.copy()
    center = p[:,:,:2].mean(1,keepdims=True)
    delta = p[:,:,:2]-center
    v = np.linalg.norm(np.diff(delta,axis=1),axis=2).max(1)
    a = np.linalg.norm(np.diff(delta,n=2,axis=1),axis=2).max(1)
    factor = np.maximum.reduce([np.ones_like(v), v/speed, a/1.25])
    p[:,:,:2] = center.clip(-18,18)+delta/factor[:,None,None]
    for k, origin, radius, rate in [(2,0,7.5,1), (3,1,.10,.012)]:
        values = p[:,:,k]-origin
        ratio = np.maximum(abs(values).max(1)/radius, abs(np.diff(values,axis=1)).max(1)/rate)
        p[:,:,k] = origin+values/np.maximum(1,ratio[:,None])
    # A 128px field cannot zoom in any further.
    p[:,:,3] -= np.maximum(0, p[:,:,3].max(1)-widths/64)[:,None]
    p[:,:,3] = np.maximum(.9, p[:,:,3])
    return p


def _grid(w):
    step = 160/w
    y, x = np.mgrid[:3*w//4, :w]
    return ((x+.5)*step-80).astype("f"), ((y+.5)*step-60).astype("f")


def views(gray, sites, paths, grid):
    """Bilinear luma descriptors only; displayed pixels always use native JPEGs."""
    x,y,w,start,turn = sites.T
    scale = gray.shape[-1]/1024
    sx,sy = SIGNS[turn//2].T * (w*scale/160)
    dx,dy,angle,zoom = paths.transpose(2,0,1)[:,:,:,None,None]
    c, s = np.cos(np.deg2rad(angle))/zoom, np.sin(np.deg2rad(angle))/zoom
    u,v = grid
    xx = ((x+w/2)*scale-.5)[:,None,None,None]+sx[:,None,None,None]*(dx+c*u-s*v)
    yy = ((y+w*.375)*scale-.5)[:,None,None,None]+sy[:,None,None,None]*(dy+s*u+c*v)
    # Exploratory poses may leave the image; valid() rejects them before selection.
    xx = xx.clip(0,gray.shape[-1]-1.01).astype("f")
    yy = yy.clip(0,gray.shape[-2]-1.01).astype("f")
    ix,iy = xx.astype("i"),yy.astype("i")
    xx -= ix
    yy -= iy
    t = start[:,None,None,None]+np.arange(paths.shape[1])[None,:,None,None]
    return ((1-yy)*((1-xx)*gray[t,iy,ix]+xx*gray[t,iy,ix+1])
            + yy*((1-xx)*gray[t,iy+1,ix]+xx*gray[t,iy+1,ix+1]))


def _basis(n, curved):
    t = np.linspace(-1,1,n)
    return np.stack([np.ones(n),t]+([t*t-1/3, t**3-.6*t] if curved else []),1)


def fit(gray, sites, initial, goal, flow, mode):
    """Gauss-Newton alignment, then joint regularized regression in time.

    Fit normal displacements of real brightness boundaries. For B3, anchor
    velocity to the measured target contour after subtracting solar drift.
    """
    n = len(goal)
    grid = _grid(goal.shape[2])
    step = 160/goal.shape[2]
    # V5-D regularizes the sampled trajectory directly. Unlike one cubic,
    # it can turn more than twice during a sustained 45–60 frame exposure run.
    basis = np.eye(n) if mode=="d" else _basis(n,mode=="b3")
    velocity = np.diff(basis,axis=0)
    accel = np.diff(velocity,axis=0)
    speed = 8 if abs(np.diff(goal,axis=0)).mean((1,2)).max() > .045 else 4
    path = initial.copy()
    moving = (flow[:-1,2] >= .1) & (np.linalg.norm(flow[:-1,:2],axis=1) > .2)
    weight = 2.5*moving*flow[:-1,2] if mode in ("b3","d") else np.zeros(n-1)
    normal = basis.T@basis + velocity.T@((.25+weight[:,None])*velocity) + 2*accel.T@accel
    project = basis @ np.linalg.inv(normal)
    for iteration in range(3 if mode in ("b2","d") else 5):
        lum = views(gray,sites,path,grid)
        shape = np.clip((lum-THRESHOLD)/65+.5,0,1)
        residual = goal-shape
        gy,gx = np.gradient(shape, step, axis=(2,3))
        columns = [gx,gy]
        if mode != "b1":
            u,v = grid
            columns.extend([(gy*u-gx*v)/70, -(gx*u+gy*v)/70])
        jac = np.stack(columns,axis=-1).reshape(len(sites),n,-1,len(columns))
        jt = jac.swapaxes(-1,-2)
        ridge = np.array([.008,.008,.027,.04][:len(columns)])*(20/step)**2/9
        rhs = jt @ residual.reshape(len(sites),n,-1,1)
        update = np.linalg.solve(jt@jac+np.diag(ridge),rhs)[...,0]
        proposed = path.copy()
        proposed[:,:,:2] += .88*update[:,:,:2].clip(-9,9)
        if mode != "b1":
            proposed[:,:,2] += .6*np.rad2deg(update[:,:,2]/70)
            proposed[:,:,3] += .6*update[:,:,3]/70
        data = basis.T@proposed
        if weight.any():
            # Current screen flow = natural flow minus camera velocity.
            grad = jac[:,:-1,:,:2]
            dt = np.diff(shape,axis=1).reshape(len(sites),n-1,-1,1)
            gt = grad.swapaxes(-1,-2)
            observed = np.linalg.solve(gt@grad+.01*np.eye(2), -gt@dt)[...,0]
            aim = np.diff(path[:,:,:2],axis=1)+observed-flow[None,:-1,:2]
            data[:,:,:2] += velocity.T @ (weight[None,:,None]*aim)
            data[:,:,2:] += velocity.T @ (weight[None,:,None]*np.diff(proposed[:,:,2:],axis=1))
        proposal = project@data
        if mode=="d":
            # Fit a small smooth correction rather than rescaling a good long
            # pan just because a single local edge produces a velocity spike.
            proposal = path+.55*(proposal-path)
        path = constrain(proposal,sites[:,2],speed)
        if mode=="b1":
            path[:,:,2:] = (0,1)
    return path


def cost(gray, sites, paths, goal):
    lum = views(gray,sites,paths,_grid(goal.shape[2]))
    shape = np.clip((lum-THRESHOLD)/38+.5,0,1)
    diff = shape-goal
    gx,gy = np.gradient(goal,axis=(1,2))
    edge = np.hypot(gx,gy)
    spatial = (diff**2*(1+1.5*edge)).mean((2,3))
    temporal = np.abs(np.diff(diff,axis=1)).mean((1,2,3))
    mse = np.square((lum-10-123*goal)/128).mean((1,2,3))
    velocity = np.diff(paths[:,:,:2],axis=1)
    acceleration = np.diff(velocity,axis=1)
    return (spatial.mean(1)+.1*spatial.max(1)+.10*temporal+.075*mse
            +.00007*np.square(velocity).mean((1,2))+.001*np.square(acceleration).mean((1,2))
            +.00002*np.square(paths[:,:,2]).mean(1)+.08*np.square(paths[:,:,3]-1).mean(1))


@dataclass
class Take:
    site: np.ndarray
    path: np.ndarray
    loss: float


class Search:
    """Re-index V5-A sites by observed limb shape and activity, no new data."""

    def __init__(self, disks):
        self.disks = disks
        self.used = defaultdict(set)
        self.exposures = defaultdict(set)
        bank = EightBank(disks)
        self.count = bank.count
        x,y,w,_,_ = bank.sites.T
        distance = np.hypot(x+w/2-512,y+3*w/8-512)
        limb = abs(distance-411) < .63*w
        self.indices = []
        for mask in (limb,~limb):
            ids = np.flatnonzero(mask & (bank.room>=4))
            sites = bank.sites[ids]
            data = sample(disks.gray,sites,np.array([1]))[:,0].astype("f")
            index = faiss.IndexFlatL2(48)
            index.add(np.clip((data.reshape(-1,48)-THRESHOLD)/65+.5,0,1))
            self.indices.append((index,sites,bank.room[ids]))

    def candidates(self, goal, seeds):
        # Pool around the midpoint rather than blurring an entire sweeping limb.
        n = len(goal)
        key = goal[n//2].reshape(6,4,8,4).mean((1,3))
        query = np.stack([apply_d4(key,t) for t in TURNS]).reshape(4,48)
        choices = list(seeds)
        for index,sites,room in self.indices:
            _, nearest = index.search(query,100)
            for turn, ids in zip(TURNS,nearest):
                for x,y,w,i,_ in sites[ids[room[ids]>=n][:6]]:
                    choices.append((x,y,w,i,turn))
        return np.unique(choices,axis=0)

    def winner(self, sites, paths, goal):
        scores = cost(self.disks.gray,sites,paths,goal)
        for k in scores.argsort():
            if valid(self.disks,sites[k],paths[k]):
                return Take(sites[k],paths[k],float(scores[k]))
        return None

    def solve(self, goal, flow, seeds, locked, start):
        n = len(goal)
        base = stationary(n)
        def conflict(site):
            x,y,w,t,_ = site
            return any((x,y,w,self.disks.rows[t+i]["id"]) in self.exposures[start+i] for i in range(n))

        if locked:
            x,y,w,t,turn = seeds[0]
            section = self.disks.slices[self.disks.keys[t]]
            for shift in (0,1,-1,2,-2):
                shifted = (x,y,w,t+shift,turn)
                if not section.start<=t+shift<=section.stop-n or conflict(shifted):
                    continue
                fixed = self.winner(np.array([shifted]),base[None],goal)
                if fixed:
                    return [fixed]*3
        sites = self.candidates(goal,seeds)
        if not len(sites):
            return None
        # Reserve simultaneous exposures across all variants, ignoring mirror.
        # Also discourage overlapping fields on the same observing sequence.
        penalty = np.zeros(len(sites))
        for k,(x,y,w,t,_) in enumerate(sites):
            occupied = self.used[start]
            for u,v,r,j in occupied:
                if self.disks.keys[t] != self.disks.keys[j]:
                    continue
                dist = np.hypot(x+w/2-u-r/2,y+.375*w-v-.375*r)
                penalty[k] = max(penalty[k],.018*max(0,1-2*dist/(w+r)))
            if conflict(sites[k]):
                penalty[k] = np.inf
        small = goal.reshape(n,12,2,16,2).mean((2,4))
        still = np.repeat(base[None],len(sites),axis=0)
        top = (cost(self.disks.gray,sites,still,small)+penalty).argsort()[:10]
        top = top[np.isfinite(penalty[top])]
        if not len(top):
            return None
        sites,still = sites[top],still[top]
        linear = fit(self.disks.gray,sites,still,small,flow,"b1")
        best = self.winner(np.tile(sites,(2,1)),np.concatenate([still,linear]),goal)
        if best is None:
            return None
        results = []
        for mode in MODES:
            use = best.site[None] if mode!="b3" else sites
            initial = best.path[None] if mode!="b3" else linear
            refined = fit(self.disks.gray,use,initial,goal,flow,mode)
            option = self.winner(use,refined,goal)
            if option and option.loss < best.loss:
                best = option
            results.append(best)
        return results


def timeline(options, count):
    """Minimum whole-cell cost over original edit points and merged takes."""
    scores, paths = [0.], [[]]
    for end in range(1,count+1):
        choices = []
        for start in range(max(0,end-3),end):
            take = options.get((start,end))
            if take:
                choices.append((scores[start]+len(take.path)*take.loss+.14,start,take))
        total,start,take = min(choices,key=lambda item:item[0])
        scores.append(total)
        paths.append(paths[start]+[take])
    return paths[-1]


def targets(video,*,fine=False):
    with _target_pipe(video,900,1050) as stream:
        raw = np.frombuffer(stream.read(),np.uint8).reshape(N,480,640,3)
    frames = [Image.fromarray(a).convert("L") for a in raw]
    scaled = np.stack([np.asarray(im.resize((256,192),Image.Resampling.LANCZOS)) for im in frames])
    goals = 1-scaled.reshape(N,8,24,8,32).transpose(0,1,3,2,4).reshape(N,64,24,32)/np.float32(255)
    target = target_flow(frames)
    flow = np.stack([[target(i,leaf.box) for leaf in CELLS] for i in range(N)])
    if fine:
        high = np.stack([np.asarray(im.resize((512,384),Image.Resampling.LANCZOS)) for im in frames])
        tiles = high.reshape(N,8,48,8,64).transpose(0,1,3,2,4).reshape(N,64,48,64)
        return goals,flow,1-tiles/np.float32(255)
    return goals,flow


def plan(video, root=ROOT):
    began = time.perf_counter()
    root.mkdir(parents=True,exist_ok=True)
    if (root/"plan.json").exists():
        raise FileExistsError("Already planned; choose render or review")
    faiss.omp_set_num_threads(2)
    catalog = json.loads((BASE/"eight/catalog.json").read_text())
    records = list(map(json.loads,(BASE/"eight/frames.jsonl").read_text().splitlines()))
    by_cell = defaultdict(list)
    for shot in json.loads((BASE/"eight/shots.json").read_text()):
        by_cell[shot["cell"]].append(shot)
    goals,flow = targets(video)
    disks = Disks(catalog["events"],2048)
    search = Search(disks)
    print("Indexed",search.count,"positions",flush=True)
    plans = {mode:[] for mode in MODES}
    for cell in range(64):
        shots = by_cell[cell]
        options = {}
        takes = {mode:[] for mode in MODES}
        for i,shot in enumerate(shots):
            start = shot["start"]
            for j in range(i+1,min(len(shots),i+3)+1):
                stop = shots[j-1]["stop"]
                if j>i+1 and (stop-start>26 or min(s["stop"]-s["start"] for s in shots[i:j])>8):
                    continue
                seeds = []
                for s in shots[i:j]:
                    row = records[s["start"]]
                    x,y,w,t,turn = row["crops"][cell][4:]
                    section = disks.slices[row["events"][cell]]
                    t += section.start+start-s["start"]
                    if section.start<=t and t+stop-start<=section.stop:
                        seeds.append((x//2,y//2,w//2,t,turn))
                g = goals[start:stop,cell]
                locked = j==i+1 and (shot["action"]=="corona" or min(g.mean(),1-g.mean())<.025)
                result = search.solve(g,flow[start:stop,cell],seeds,locked,start)
                if j==i+1:
                    if not result:
                        raise ValueError(f"No valid path for {cell} at {start}")
                    for mode,take in zip(MODES[:2],result):
                        takes[mode].append(take)
                if result:
                    options[i,j] = result[-1]
        takes["b3"] = timeline(options,len(shots))
        for mode,sequence in takes.items():
            start = 0
            for take in sequence:
                x,y,w,t,turn = map(int,take.site)
                stop = start+len(take.path)
                plans[mode].append(dict(cell=cell,start=start,stop=stop,x=x,y=y,width=w,turn=turn,
                                        event=disks.keys[t],index=disks.local[t],loss=take.loss,
                                        path=take.path.tolist()))
                for i in range(start,stop):
                    search.used[i].add((x,y,w,t+i-start))
                    search.exposures[i].add((x,y,w,disks.rows[t+i-start]["id"]))
                start = stop
            if start!=N:
                raise ValueError("Incomplete storyboard")
        if cell%8==7:
            print(cell+1,"cells",round(time.perf_counter()-began,1),"s",flush=True)
    (root/"catalog.json").write_text(json.dumps(catalog,indent=2))
    (root/"plan.json").write_text(json.dumps(dict(plans=plans,candidates=search.count,
                                                 seconds=time.perf_counter()-began),allow_nan=False))
