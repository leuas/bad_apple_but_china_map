"""One clip-wide partition: spend a fixed tile budget on hard contours."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import faiss
import numpy as np
from PIL import Image, ImageDraw

from .mars_quadtree import SIZE
from .sun import GOLD, WHITE, font
from .sun_camera import CELLS, N, Search, cost, fit, stationary
from .sun_detail import evaluate_paths, thin
from .sun_detail_review import _metrics
from .sun_diagnostics import _decode, PIXELS
from .sun_eight import shot_bounds
from .sun_event_bank import Disks
from .sun_event_metrics import _target_pipe, evaluate
from .sun_flow import target_flow
from .sun_matcher import THRESHOLD
from .sun_regions import sample, valid_sites
from .sun_ridges import ROOT as BASE
from .sun_tracks import _cells, _children

ROOT = Path("output/sun_v5e")


def partition(target, prediction, budget=100):
    """Rank errors over the entire take, not a hand-picked reference frame."""
    narrow = thin(target,6)
    wrong = target != prediction
    weights = wrong*.04 + narrow*(.3+wrong)
    scores = weights.reshape(N,8,60,8,80).sum((0,2,4)).ravel()
    merged = []
    removed = set()
    for block in _cells(16):
        x,y,r,b = (v//2 for v in block.box)
        mass = target[:,y:b,x:r].mean((1,2))
        # A dark mean alone would erase a quickly passing hand.
        if mass.max()<.11 and mass.mean()<.009:
            merged.append(block)
            removed.update(n.box for n in _children(block))
    leaves = list(merged)
    remaining = budget-(len(CELLS)-len(merged)*3)
    for k in np.argsort(-scores,kind="stable"):
        node = CELLS[k]
        if node.box in removed:
            continue
        if scores[k]>0 and remaining>=3:
            leaves.extend(_children(node))
            remaining -= 3
        else:
            leaves.append(node)
    return sorted(leaves,key=lambda node:(node.row,node.col)),scores


def _inputs(video):
    with _target_pipe(video,900,1050) as stream:
        raw = np.frombuffer(stream.read(),np.uint8).reshape(N,480,640,3)
    frames = [Image.fromarray(im).convert("L") for im in raw]
    predicted = np.empty((N,480,640),bool)
    with _decode(BASE/"d2.mp4") as stream:
        for i in range(N):
            y = np.frombuffer(stream.read(PIXELS),np.uint8).reshape(480,2,640,2)
            predicted[i] = (y.mean((1,3))-16)*255/219>=THRESHOLD
    return frames,partition(np.stack([np.asarray(f)<128 for f in frames]),predicted)


def _pools(disks):
    """Duration-aware field shortlist, including full five-second background holds."""
    pools = {}
    rng = np.random.default_rng(171)
    for width in (8,16):
        minimum = width*8
        for bright in (False,True):
            sites = []
            for event,section in disks.slices.items():
                if section.stop-section.start<N:
                    continue
                n = 1600
                w = rng.choice([minimum,minimum+16,minimum+32],n)
                x = rng.integers(12,1013-w)
                y = rng.integers(12,1013-3*w//4)
                d = np.hypot(x+w/2-512,y+.375*w-512)
                batch = np.column_stack((x,y,w,rng.integers(section.start,section.stop-N+1,n),
                                         rng.choice([0,2,4,6],n)))
                keep = (d<390) if bright else (d>416+.48*w)
                sites.extend(batch[keep & valid_sites(disks.invalid[event],batch)])
            table = np.asarray(sites)
            lum = sample(disks.gray,table,np.arange(0,N,15)).astype("f")
            error = ((lum>=THRESHOLD)!=bright).mean((1,2,3))
            level = lum.mean((1,2,3))
            texture = lum.std((2,3)).mean(1)
            score = 250*error + abs(level-(126 if bright else 7))
            score += .4*abs(texture-(26 if bright else 4))
            pools[width,bright] = table[score.argsort()[:160]]
    return pools


def spatial_penalty(disks,sites,reserved):
    """Do not tile the same magnetic structure at different clock offsets."""
    penalty = np.zeros(len(sites))
    for k,(x,y,w,t,_) in enumerate(sites):
        for date,u,v,r in reserved:
            if date!=disks.keys[t][:8]:
                continue
            distance = np.hypot(x+w/2-u-r/2,y+.375*w-v-.375*r)
            penalty[k] = max(penalty[k],.09*max(0,1-2*distance/(w+r))**2)
            if (x,y,w)==(u,v,r):
                penalty[k] = np.inf
                break
    return penalty


def choose(search,pools,leaf,g,fine,flow,start,fields):
    """Camera fitting is normalized to 160×120, irrespective of display size."""
    disks = search.disks
    n = len(g)
    level = g.mean()
    field = min(level,1-level)<.026
    pool = pools[max(8,leaf.span),level>.5]
    if field:
        sites = pool
    else:
        candidates = search.candidates(g,[])
        sites = np.vstack([pool[:48],candidates]) if len(candidates) else pool[:48]
        sites = sites[sites[:,2]>=leaf.span*8]
    reserved = set().union(*fields[start:start+n])
    penalty = spatial_penalty(disks,sites,reserved)
    keep = np.isfinite(penalty)
    sites,penalty = sites[keep],penalty[keep]
    if not len(sites):
        raise ValueError(f"No distinct source for {leaf.box} at {start}")
    small = g.reshape(n,12,2,16,2).mean((2,4))
    still = np.repeat(stationary(n)[None],len(sites),axis=0)
    error = cost(disks.gray,sites,still,small)+penalty
    if field and level<.5:
        error += sample(disks.gray,sites,np.array([0,n-1])).mean((1,2,3))*.003
    top = error.argsort()[:5 if field else 9]
    sites,paths = sites[top],still[top]
    if not field and leaf.span<16:
        linear = fit(disks.gray,sites,paths,small,flow,"b1")
        tracked = fit(disks.gray,sites,linear,g,flow,"b3")
        ids = cost(disks.gray,sites,tracked,g).argsort()[:3]
        paths = np.concatenate([paths[:2],tracked[ids],fit(disks.fine,sites[ids],tracked[ids],fine,flow,"d")])
        sites = np.concatenate([sites[:2],sites[ids],sites[ids]])
    options = evaluate_paths(disks,sites,paths,g,fine,flow,np.full(n,122.),start,False)
    def rank(c):
        quality = c.loss if field and level<.5 else c.energy
        return quality+spatial_penalty(disks,c.site[None],reserved)[0]
    return min(options,key=rank)


def plan(video,root=ROOT):
    began = time.perf_counter()
    root.mkdir(parents=True,exist_ok=True)
    if (root/"plan.json").exists():
        raise FileExistsError("Already planned V5-E")
    faiss.omp_set_num_threads(2)
    frames,(leaves,scores) = _inputs(video)
    print("Frozen layout",Counter(n.span for n in leaves),flush=True)
    catalog = (BASE/"catalog.json").read_text()
    disks = Disks(json.loads(catalog)["events"],2048,fine=True)
    search = Search(disks)
    pools = _pools(disks)
    old = defaultdict(list)
    for shot in json.loads((BASE/"d2/shots.json").read_text()):
        old[CELLS[shot["cell"]].box].append(shot)
    plans,used = [],set()
    fields = [set() for _ in range(N)]
    def reserve(s):
        for i in range(s["start"],s["stop"]):
            fields[i].add((s["event"][:8],s["x"],s["y"],s["width"]))
    for cell,leaf in enumerate(leaves):
        for s in old[leaf.box]:
            plans.append(dict(s,cell=cell))
            reserve(s)
            for j in range(len(s["path"])):
                obs = disks.groups[s["event"]][s["index"]+j]["id"]
                used.add((s["start"]+j,obs,s["x"],s["y"],s["width"]))
    kept = len(plans)
    changed = [(i,node) for i,node in enumerate(leaves) if not old[node.box]]
    flow = target_flow(frames)
    motions = np.stack([[flow(i,node.box) for _,node in changed] for i in range(N)])
    for k,(cell,leaf) in enumerate(changed):
        box = tuple(v//2 for v in leaf.box)
        raw = [im.crop(box).resize((64,48),Image.Resampling.LANCZOS) for im in frames]
        fine = 1-np.stack([np.asarray(im) for im in raw])/np.float32(255)
        goals = fine.reshape(N,24,2,32,2).mean((2,4))
        vectors = motions[:,k].copy()
        vectors[:,:2] *= 8/leaf.span
        bounds = shot_bounds(goals.reshape(N,12,2,16,2).mean((2,4))) if leaf.span<16 else [0,N]
        for a,b in zip(bounds,bounds[1:]):
            c = choose(search,pools,leaf,goals[a:b],fine[a:b],vectors[a:b],a,fields)
            x,y,w,t,turn = map(int,c.site)
            plans.append(dict(cell=cell,start=a,stop=b,x=x,y=y,width=w,turn=turn,event=disks.keys[t],
                              index=disks.local[t],loss=c.loss,path=c.path.tolist()))
            used.update(c.keys)
            reserve(plans[-1])
        if k%10==9:
            print(k+1,"of",len(changed),"new cells",round(time.perf_counter()-began,1),"s",flush=True)
    if len(used)!=len(leaves)*N:
        raise ValueError("Duplicate or missing observation crops")
    layout = [[n.col,n.row,n.span] for n in leaves]
    (root/"catalog.json").write_text(catalog)
    (root/"plan.json").write_text(json.dumps(dict(plans={"e":plans},layout=layout,retained_shots=kept,
        scores=scores.tolist(),seconds=time.perf_counter()-began),allow_nan=False))


def layout_report(video,pair):
    """Exclude both layouts' seams when measuring narrow strokes and gaps."""
    old,folder = pair
    root = folder.parent
    with _target_pipe(video,900,1050) as stream:
        raw = np.frombuffer(stream.read(),np.uint8).reshape(N,480,640,3)
    goals = np.stack([np.asarray(Image.fromarray(im).convert("L"))<128 for im in raw])
    goals = goals.reshape(N,8,60,8,80).transpose(0,1,3,2,4).reshape(N,64,60,80)
    records = list(map(json.loads,(folder/"frames.jsonl").read_text().splitlines()))
    boxes = [crop[:4] for crop in records[0]["crops"]]
    if len(records)!=N or any([crop[:4] for crop in row["crops"]]!=boxes for row in records):
        raise ValueError("Layout changed during playback")
    interior = np.zeros(SIZE[::-1],bool)
    diagram = Image.new("RGB",(1280,1060),"#0c0c0b")
    draw = ImageDraw.Draw(diagram)
    colors = {320:"#253e52",160:"#67441f",80:"#b9751c"}
    sizes = Counter(r-l for l,t,r,b in boxes)
    for i,(l,t,r,b) in enumerate(boxes):
        interior[t+1:b-1,l+1:r-1] = True
        draw.rectangle((l+1,t+1,r-2,b-2),fill=colors[r-l])
        draw.text(((l+r)//2,(t+b)//2),str(i),fill=WHITE,font=font(16,True),anchor="mm")
    for i,(w,color) in enumerate(colors.items()):
        x = 30+422*i
        draw.rectangle((x,998,x+28,1026),fill=color)
        draw.text((x+44,1000),f"{sizes[w]}  ×  {w} : {3*w//4} PX",fill=GOLD,font=font(22,True))
    diagram.save(root/"layout.png")
    output = dict(sizes=sizes,frames=N,layout_changes=0,
                  definition="Narrow-feature recall measured on the same pixels excluding both sets of "
                             "gutters. A feature has opposite polarity 6 pixels away on both sides at "
                             "640x480 along either axis. Replacement area uses each movie's own interiors.")
    for dest in pair:
        movie = dest.with_suffix(".mp4")
        summary = json.loads((dest/"summary.json").read_text())
        visual = evaluate(video,movie,dest) if dest==folder else json.loads((old/"visual.json").read_text())
        temporal = visual["temporal"]
        if temporal["replacements"]!=summary["cuts"] or temporal["grid_change_rate"]:
            raise ValueError("Shot or layout mismatch")
        attribution = json.loads((dest/"attribution.json").read_text())
        output[dest.name] = dict(summary=summary,decoded=visual["decoded"],
            detail=_metrics(movie,goals,common_interior=interior),
            replacement_area=temporal["by_transition"]["replacement"]["area_share"],
            motion={k:attribution[k] for k in ("solar_share","camera_share","switch_share")})
    (root/"report.json").write_text(json.dumps(output,indent=2,allow_nan=False))
