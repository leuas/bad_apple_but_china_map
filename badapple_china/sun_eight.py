"""Strict 8×8 wall: plan action regions and uninterrupted shots before rendering."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np
from PIL import Image, ImageDraw

from .features import apply_d4
from .sun import GOLD, WHITE, font
from .sun_compare import CROP, _encode
from .sun_events import SEED
from .sun_flow import direction_loss, solar_flow, target_flow
from .sun_library import OUT, clips
from .sun_matcher import Clip, THRESHOLD, TURNS
from .sun_regions import sample, valid_sites
from .sun_tracks import _cells

CELLS = _cells(8)
ROOT = Path("output/sun_8x8")
MIN_SHOT = 4
CUT_COST = .20


def shot_bounds(goal):
    """Minimum total within-shot shape variance plus one cost per edit."""
    n = len(goal)
    data = goal.reshape(n,-1).astype(np.float64)
    sums = np.pad(data.cumsum(0), ((1,0),(0,0)))
    squares = np.r_[0, np.square(data).sum(1).cumsum()]
    cost = np.full(n+1, np.inf)
    cost[0] = 0
    previous = np.zeros(n+1, int)
    for end in range(MIN_SHOT,n+1):
        starts = np.arange(end-MIN_SHOT+1)
        total = np.square(sums[end]-sums[starts]).sum(1)
        variance = squares[end]-squares[starts]-total/(end-starts)
        loss = cost[starts] + variance/data.shape[1] + CUT_COST
        previous[end] = loss.argmin()
        cost[end] = loss.min()
    bounds = [n]
    while bounds[-1]:
        bounds.append(int(previous[bounds[-1]]))
    return list(reversed(bounds))


def region_motion(flow):
    """Join touching, co-moving contours, not all edges of the same silhouette."""
    result = np.zeros_like(flow)
    remaining = set(np.flatnonzero((flow[:,2] >= .1) & (np.linalg.norm(flow[:,:2],axis=1) > .2)))
    while remaining:
        group = [min(remaining)]
        remaining.remove(group[0])
        for cell in group:
            y,x = divmod(cell,8)
            for other in (cell-8,cell+8,cell-1,cell+1):
                if other not in remaining or abs(other%8-x)+abs(other//8-y)!=1:
                    continue
                u,v = flow[cell,:2], flow[other,:2]
                if u@v > .5*np.linalg.norm(u)*np.linalg.norm(v):
                    group.append(other)
                    remaining.remove(other)
        result[group] = np.average(flow[group], axis=0, weights=flow[group,2])
    return result


@dataclass
class Shot:
    cell: int
    start: int
    stop: int
    goal: np.ndarray
    motion: np.ndarray
    action: str


def storyboard(frames):
    # Small descriptors are only used to score a whole cell. Each output cell
    # is represented by precisely one source rectangle, even at thin contours.
    raw = np.stack([np.asarray(im.resize((128,96),Image.Resampling.BOX)) for im in frames])
    goals = 1 - raw.reshape(len(frames),8,12,8,16).transpose(0,1,3,2,4).reshape(-1,64,12,16)/np.float32(255)
    flow = target_flow(frames)
    motions = np.stack([region_motion(np.stack([flow(i,n.box) for n in CELLS])) for i in range(len(frames))])
    mass = goals.mean((2,3)).reshape(-1,8,8)
    # Use the surrounding 3×3 action, not just the sign of one tile's derivative.
    local = np.lib.stride_tricks.sliding_window_view(np.pad(mass,((0,0),(1,1),(1,1))), (3,3),axis=(1,2))
    local = local.sum((-1,-2)).reshape(-1,64)
    shots = []
    for cell in range(64):
        bounds = shot_bounds(goals[:,cell])
        for start, stop in zip(bounds,bounds[1:]):
            goal = goals[start:stop,cell]
            motion = motions[start:stop,cell].mean(0)
            delta = local[min(len(frames)-1,stop),cell]-local[max(0,start-1),cell]
            if goal.mean() < .055:
                action = "corona"
            elif goal.mean() > .945:
                action = "expansion" if delta > .45 else "loops"
            elif delta < -.32:
                action = "return" if motion[1] > .4 else "dimming"
            elif delta > .32:
                action = "outflow"
            else:
                action = "filament"
            shots.append(Shot(cell,start,stop,goal,motion,action))
    return sorted(shots,key=lambda s:(s.start,s.cell))


def _vector(views):
    return np.ascontiguousarray(views.reshape(-1,48),dtype=np.float32)


class EightBank:
    """All retrieval sites span at least 128 native pixels, including the limb."""

    def __init__(self, disks):
        self.disks = disks
        self.gray = disks.gray
        rng = np.random.default_rng(SEED)
        sites, tags = [], []
        for row in clips():
            w = row["width"]//2
            x,y = row["x"]//2,row["y"]//2
            if w < 64:
                # Enlarge the *source field of view* around a library front,
                # never stretch a tiny 32px sample to fill a 160px cell.
                x -= (64-w)//2
                y -= (64-w)*3//8
                w = 64
            section = disks.slices[row["event"]]
            start = row["start"]
            if row["frames"]<24:
                start += row["frames"]//2-4
            if start < 0:
                continue
            sites.append((x,y,w,section.start+start,0))
            tags.append(row["tag"])
        # Additional limb orientations when no classified moving front has
        # the required angle. Keep the unclassified fallback explicit.
        for section in disks.slices.values():
            n = 9000
            angle = rng.uniform(0,2*np.pi,n)
            w = rng.choice([64,80,96,128,160,192],n)
            radius = 411 + rng.uniform(-.48,.48,n)*w
            radius[::4] = rng.uniform(100,380,len(radius[::4]))
            x = (512+radius*np.cos(angle)-w/2).astype(int)
            y = (512+radius*np.sin(angle)-3*w/8).astype(int)
            t = rng.integers(section.start,section.stop-24,n)
            sites.extend(zip(x,y,w,t,np.zeros(n,int)))
            tags.extend(["limb"]*n)
        sites = np.asarray(sites)
        self.tags = np.asarray(tags)
        self.event = np.array(disks.keys)[sites[:,3]]
        self.room = np.zeros(len(sites),int)
        for e,section in disks.slices.items():
            ids = np.flatnonzero(self.event==e)
            valid = ids[valid_sites(disks.invalid[e],sites[ids])]
            self.room[valid] = section.stop-sites[valid,3]
        self.sites = sites
        self.count = int(np.count_nonzero(self.room>=MIN_SHOT))

    def recall(self, shots):
        # Match the trajectory through the cell, including its start and end.
        # Shortlist in all four aspect-preserving orientations.
        result = {}
        for length, ceiling in ((4,8),(9,16),(17,32),(33,60),(61,150)):
            batch = [s for s in shots if length <= s.stop-s.start <= ceiling]
            if not batch:
                continue
            ids = np.flatnonzero(self.room>=ceiling)
            sites = self.sites[ids]
            keys = np.array([0, length//2, length-1])
            pixels = sample(self.gray,sites,keys)
            spatial = np.clip((pixels.astype(np.float32)-THRESHOLD)/78+.5,0,1)
            goals = np.stack([s.goal[keys].reshape(3,6,2,8,2).mean((2,4)) for s in batch])
            index = faiss.IndexFlatL2(144)
            index.add(_vector(spatial).reshape(-1,144))
            queries = np.stack([apply_d4(goals,t) for t in TURNS],1)
            _, nearest = index.search(_vector(queries).reshape(-1,144),80)
            for shot, group in zip(batch,nearest.reshape(len(batch),-1)):
                selection = ids[group]
                turns = np.repeat(TURNS,80)
                if shot.action in ("loops","corona","expansion"):
                    # A binary nearest-neighbour search alone favours blank
                    # patches. Also offer sustained, textured fields.
                    pool = "corona" if shot.action=="corona" else "loops"
                    extra = ids[self.tags[ids]==pool][:180]
                    selection = np.r_[selection,extra]
                    turns = np.r_[turns,np.arange(len(extra))%4*2]
                result[shot.cell,shot.start] = selection, turns
        return result

    def choose(self, shot, shortlist, prior, active):
        ids, turns = shortlist
        sites = self.sites[ids].copy()
        sites[:,4] = turns
        n = shot.stop-shot.start
        times = np.linspace(0,n-1,min(9,n)).round().astype(int)
        views = sample(self.gray,sites,times,2)
        goal = shot.goal[times]
        mismatch = ((views>=THRESHOLD)!=(goal>=.5)).mean((2,3))
        desired = 9 + goal*123
        mse = np.square(views.astype(np.float32)-desired).mean((1,2,3))
        loss = 85*mismatch.mean(1)+20*mismatch.max(1)+mse/320
        loss += np.maximum(0,80/sites[:,2]-1)*3
        if shot.action=="corona":
            loss += .3*views.mean((1,2,3))
        else:
            motion = abs(np.diff(views.astype(np.float32),axis=1)).mean((1,2,3))
            loss -= .38*np.minimum(motion,12)
            loss += 30*(views>=243).mean((1,2,3))
        loss -= 3.5*(self.tags[ids]==shot.action)
        x,y,w,_,_ = sites.T
        for cell,(clip,event) in active.items():
            if cell == shot.cell:
                continue
            dx = (x+w/2)-(clip.x+clip.width/2)
            dy = (y+w*3/8)-(clip.y+clip.width*3/8)
            proximity = np.maximum(0, 1-(dx*dx+dy*dy)/np.square(.5*(w+clip.width)))
            same = self.event[ids]==event
            loss += same * proximity**2 * 14
            loss[same & (x==clip.x) & (y==clip.y) & (w==clip.width)] = np.inf
        if prior:
            loss[(x==prior.x)&(y==prior.y)&(w==prior.width)&(turns==prior.turn)] = np.inf
        top = np.argsort(loss)[:24]
        if not np.isfinite(loss[top[0]]):
            raise ValueError("No distinct complete window")
        if shot.motion[2] > .05:
            flow = solar_flow(sample(self.gray,sites[top],np.arange(3),2), np.full(len(top),160))
            loss[top] += 12*direction_loss(shot.motion,flow)
        k = top[loss[top].argmin()]
        return Clip(*map(int,sites[k])), str(self.tags[ids[k]])

    def plan(self, frames, folder):
        shots = storyboard(frames)
        options = self.recall(shots)
        current, log = {}, []
        for i, group in _by_frame(shots,len(frames)):
            current = {cell:c.advance() for cell,c in current.items()}
            starting = {s.cell for s in group}
            active = {cell:(c,self.disks.keys[c.index]) for cell,c in current.items()
                      if cell not in starting}
            for s in group:
                clip, tag = self.choose(s,options[s.cell,i],current.get(s.cell),active)
                current[s.cell] = clip
                active[s.cell] = clip,self.disks.keys[clip.index]
                log.append(dict(cell=s.cell, start=i, stop=s.stop, action=s.action, pool=tag,
                                motion=s.motion.tolist()))
            yield CELLS, {node.box:current[j] for j,node in enumerate(CELLS)}
        (folder/"shots.json").write_text(json.dumps(log,indent=2))


def _by_frame(shots, count):
    groups = defaultdict(list)
    for shot in shots:
        groups[shot.start].append(shot)
    for i in range(count):
        yield i, groups[i]


def review():
    """Validate the wall before presenting side-by-side, with no inset or HUD."""
    folder = ROOT/"eight"
    records = list(map(json.loads,(folder/"frames.jsonl").read_text().splitlines()))
    if len(records) != 150 or any([c[:4] for c in row["crops"]] != [list(n.box) for n in CELLS]
                                  for row in records):
        raise ValueError("Expected exactly the same 64 whole rectangles on every frame")
    movie = ROOT/"eight.mp4"
    with TemporaryDirectory(dir=ROOT) as tmp:
        staging = Path(tmp)
        _encode(staging/"main.mp4",[movie],f"[0:v]{CROP},setsar=1[picture]",0)
        header = Image.new("RGBA",(1920,1080))
        draw = ImageDraw.Draw(header)
        for x,label,color in [(40,"V4-E    /    ADAPTIVE",WHITE),(984,"FIXED    /    8 × 8",GOLD)]:
            draw.text((x,94),label,font=font(32,True),fill=color)
        draw.text((40,952),"NASA / SDO / AIA 171 Å    •    EUV FALSE COLOR",font=font(22,True),fill=GOLD)
        draw.text((1880,952),"F 00900 – 01049    /    30 FPS",anchor="rt",font=font(22,True),fill=WHITE)
        header.save(staging/"labels.png")
        filters = ";".join([f"[{i}:v]{CROP},scale=952:714:flags=lanczos,setsar=1[p{i}]" for i in range(2)]+[
            "[p0][p1]hstack=2,pad=1920:1080:8:182:black[wall]",
            "[wall][2:v]overlay=0:0[picture]"])
        _encode(staging/"comparison.mp4",[OUT/"specialists.mp4",movie,staging/"labels.png"],filters,1)
        for name in ("main.mp4","comparison.mp4"):
            (staging/name).replace(ROOT/name)
