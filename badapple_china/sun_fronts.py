"""Find fast, real AIA brightness fronts and replay them across existing V4-C cuts."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import subprocess

import faiss
import numpy as np
from PIL import Image, ImageDraw

from .features import apply_d4
from .mars_quadtree import SIZE
from .sun import GOLD, WHITE, font
from .sun_compare import CROP, _encode
from .sun_event_report import _identity, _records, natural_window, transitions
from .sun_events import V
from .sun_flow_compare import _decode, _panel
from .sun_matcher import Clip, THRESHOLD, TURNS
from .sun_regions import sample, valid_sites


def windows(records, shortest=5, longest=12):
    """Join whole adjacent runs only. No new edit points, even at split/merge boundaries."""
    identities = [_identity(row) for row in records]
    spans = defaultdict(list)
    for time, frame in enumerate(identities):
        for box, value in frame.items():
            if box[2]-box[0] > 40:
                continue
            runs = spans[box]
            if runs and runs[-1][1] == time and identities[time-1][box] == value:
                runs[-1][1] += 1
            else:
                runs.append([time, time+1])
    for box, runs in spans.items():
        for i, (start, stop) in enumerate(runs):
            for j in range(i+1, len(runs)):
                if runs[j][0] != stop:
                    break
                stop = runs[j][1]
                if stop-start > longest:
                    break
                if stop-start >= shortest:
                    yield box, start, stop, j-i


def _means(gray, width):
    """Grid stride 2 on 512-wide luma; every observation can start a new window."""
    h = width*3//4
    integral = np.pad(gray.cumsum(1,dtype=np.int32).cumsum(2,dtype=np.int32), ((0,0),(1,0),(1,0)))
    total = (integral[:,h::2,width::2] + integral[:,:-h:2,:-width:2]
             - integral[:,:-h:2,width::2] - integral[:,h::2,:-width:2])
    return total.astype(np.float32)/(width*h)


def front_fit(views, *, direction=False):
    """Fit crossing time = ax + by + c where pixels change polarity.

    A simultaneous exposure flash gives zero spatial timing variation. Measures
    image-plane propagation only, not the physical speed of solar material.
    """
    on = views >= THRESHOLD
    changed = on[:, 0] != on[:, -1]
    one_crossing = np.count_nonzero(np.diff(on, axis=1), axis=1) == 1
    valid = changed & one_crossing
    count = valid.sum((1, 2), keepdims=True).clip(1)
    arrival = (on != on[:, :1]).argmax(axis=1)
    y, x = np.indices(views.shape[-2:])

    def center(v):
        return valid * (v - (v*valid).sum((1, 2), keepdims=True)/count)

    x, y, t = map(center, (x, y, arrival))
    xx, xy, yy, xt, yt, tt = [(a*b).sum((1, 2)) for a,b in
                              ((x,x),(x,y),(y,y),(x,t),(y,t),(t,t))]
    det = (xx*yy-xy*xy).clip(1e-8)
    explained = (yy*xt**2 + xx*yt**2 - 2*xy*xt*yt)/det
    fit = (explained/tt.clip(1e-8)).clip(0, 1)
    spread = np.sqrt(tt/count.ravel())
    if direction:
        # The normal points from early to late crossings, including for a dark front.
        return fit, spread, np.column_stack(((yy*xt-xy*yt)/det, (xx*yt-xy*xt)/det))
    return fit, spread


def scan(disks):
    """Find candidate crossings, separately per event so no clip can cross a gap."""
    banks = defaultdict(list)
    counts = {}
    for event, section in disks.slices.items():
        counts[event] = {}
        for w in (8, 12, 16):
            means = _means(disks.gray[section], w)
            for length in range(5, 13):
                a, b = means[:1-length], means[length-1:]
                crossing = ((a >= THRESHOLD) != (b >= THRESHOLD)) & (abs(a-b) >= 30)
                times, y, x = np.nonzero(crossing)
                if not len(x):
                    continue
                sites = np.column_stack((4*x, 4*y, np.full(len(x), 2*w), times+section.start, np.zeros_like(x)))
                sites = sites[valid_sites(disks.invalid[event], sites)]
                # A single spike or one-frame flash is a poor substitute for motion.
                views = sample(disks.gray, sites, np.arange(length), 2)
                levels = views.mean((2,3))
                step = abs(np.diff(levels, axis=1))
                travel = abs(levels[:,-1]-levels[:,0])
                coverage = (views>=THRESHOLD).mean((2,3))
                fit, spread = front_fit(views)
                clean = ((step.sum(1) <= 1.5*travel) & (step.max(1) < .8*travel)
                         & (abs(coverage[:,0]-coverage[:,-1]) > .38)
                         & (fit > .35) & (spread >= .6)
                         & (views.std((2,3)).max(1) >= 14)
                         & ((views >= 245).mean((1,2,3)) < .08))
                banks[length].append(sites[clean])
                counts[event][f"{4*w}px_{length}f"] = int(clean.sum())
    return {n:np.concatenate(v) for n,v in banks.items() if any(len(a) for a in v)}, counts


def _descriptor(views):
    # The same five relative time slices for a spatial and temporal first pass.
    keys = np.linspace(0, views.shape[1]-1, 5).round().astype(int)
    coarse = views[:,keys].reshape(len(views),5,6,2,8,2).mean((3,5),dtype=np.float32)
    return np.ascontiguousarray(coarse.reshape(len(views), -1))


@dataclass
class Proposal:
    box: tuple
    start: int
    stop: int
    cuts: int
    source: Clip
    error: float
    gain: float


def propose(disks, sites, requests):
    """Rank whole videos, not per-frame images. Reflections act on space only."""
    length = requests[0][2]-requests[0][1]
    data = sample(disks.gray, sites, np.arange(length), 2)
    source = np.clip((data.astype(np.float32)-THRESHOLD)/80+.5, 0, 1)
    index = faiss.IndexFlatL2(240)
    index.add(_descriptor(source))
    goals = np.stack([r[4] for r in requests])
    for turn in TURNS:
        oriented = apply_d4(goals,turn)
        _, shortlists = index.search(_descriptor(oriented), min(32,len(sites)))
        for request, goal, ids in zip(requests,oriented,shortlists):
            box,start,stop,cuts,_,original_error = request
            target = goal.mean((1,2))*255
            error = ((data[ids]>=THRESHOLD) != (goal>=.5)).mean((2,3))
            # Allow limited shape trade-off, never a very wrong intermediate frame.
            ok = ((error.mean(1) <= min(.23, original_error+.055)) & (error.max(1) < .46))
            if not ok.any():
                continue
            mse = np.square(source[ids]-goal).mean((1,2,3))
            score = error.mean(1)+.45*mse+.3*error.max(1)
            for k in np.argsort(np.where(ok,score,np.inf))[:12]:
                if not ok[k]:
                    break
                idx = ids[k]
                if not natural_window(target,data[idx].mean((1,2))):
                    continue
                x,y,w,i,_ = map(int,sites[idx])
                yield Proposal(box,start,stop,cuts,Clip(x,y,w,i,turn),float(error[k].mean()),
                               float((cuts + original_error - score[k]) * (box[2]-box[0])))


def select(proposals, disks, *, overrides=None):
    """Never show two copies of the same front simultaneously or recycle it indefinitely."""
    chosen, occupied, shared = [], set(), set()
    usage = Counter()
    if overrides:
        for event,x,y,start,end in overrides:
            site = (event,x//32,y//32)
            usage[site] += 1
            shared.update((site,t) for t in range(start,end))
    for p in sorted(proposals,key=lambda p:-p.gain):
        c = p.source
        site = (disks.keys[c.index], (c.x+c.width//2)//32, (c.y+3*c.width//8)//32)
        times = range(p.start,p.stop)
        if usage[site] >= 3 or any((p.box,t) in occupied or (site,t) in shared for t in times):
            continue
        usage[site] += 1
        occupied.update((p.box,t) for t in times)
        shared.update((site,t) for t in times)
        chosen.append(p)
    return chosen


def build(disks, originals, folder, *, baseline="c", library=None):
    records = _records(V/baseline)
    if len(records) != len(originals):
        raise ValueError("Front experiment requires the complete V4-C preview interval")
    groups = json.loads((V/baseline/"catalog.json").read_text())["events"]
    if any(disks.groups.get(k) != series for k,series in groups.items()):
        raise ValueError("Source catalog differs from V4-C")
    plans = []
    for row in records:
        current = {}
        for crop,event in zip(row["crops"],row["events"],strict=True):
            x,y,w,i,turn = crop[4:]
            current[tuple(crop[:4])] = Clip(x//2,y//2,w//2,disks.slices[event].start+i,turn)
        plans.append((current,tuple(row["focus"])))
    requests = defaultdict(list)
    for box,start,stop,cuts in windows(records):
        goal = np.stack([np.asarray(frame.resize((16,12),Image.Resampling.BOX,
                         box=tuple(x/2 for x in box))) for frame in originals[start:stop]])
        goal = 1-goal.astype(np.float32)/255
        levels = goal.mean((1,2))
        if abs(levels[-1]-levels[0]) < .36 or (levels[-1]-.5)*(levels[0]-.5)>=0:
            continue
        sites = np.array([(c.x,c.y,c.width,c.index,c.turn) for c in
                          (plans[t][0][box] for t in range(start,stop))])
        prior = sample(disks.gray,sites,np.array([0]),2)[:,0]
        error = ((prior >= THRESHOLD) != (goal>=.5)).mean()
        requests[stop-start].append((box,start,stop,cuts,goal,error))
    overrides = []
    if library is None:
        banks, counts = scan(disks)
    else:
        banks, counts = library
        # Don't undo or duplicate a natural transition already selected by V4-D.
        locked = set()
        for change in json.loads((V/baseline/"fronts.json").read_text())["changes"]:
            start, end = change["first"]-records[0]["frame"], change["last"]-records[0]["frame"]+1
            l,t,r,b = change["native_box"]
            overrides.append((change["event"],(l+r)//4,(t+b)//4,start,end))
            locked.update((tuple(change["box"]),i) for i in range(start,end))
        for length, group in requests.items():
            requests[length] = [item for item in group if not any((item[0],i) in locked
                                                                  for i in range(item[1],item[2]))]
    proposals = [p for length,group in requests.items() if length in banks
                 and group for p in propose(disks,banks[length],group)]
    changes = []
    for p in select(proposals, disks, overrides=overrides):
        clip = p.source
        for t in range(p.start,p.stop):
            plans[t][0][p.box] = clip.advance(t-p.start)
        changes.append(dict(box=p.box,first=records[p.start]["frame"],last=records[p.stop-1]["frame"],
                            cuts=p.cuts,event=disks.keys[clip.index],index=disks.local[clip.index],
                            native_box=disks.native(clip).box,turn=clip.turn,error=p.error))
    stats = dict(event_windows=counts, windows=sum(map(len,banks.values())),
                 requested_windows=sum(map(len,requests.values())), proposals=len(proposals),
                 removed_cuts=sum(p["cuts"] for p in changes), changes=changes)
    (folder/"fronts.json").write_text(json.dumps(stats,indent=2))
    print("Front scan:", {k:v for k,v in stats.items() if k not in ("changes","event_windows")},flush=True)
    return plans


def _examples(changes, successes):
    """Choose a brightening and a dimming with different source regions if available."""
    examples = []
    for rising in (True, False):
        matches = [change for change in changes if any(
            tuple(change["box"]) == tuple(hit["box"]) and change["first"] <= hit["frame"] <= change["last"]
            and (hit["decoded"][-1] > hit["decoded"][0]) == rising for hit in successes)]
        if matches:
            examples.append(max(matches, key=lambda p:(p["cuts"], -p["error"])))
    return examples


def _closeups(examples, folder, label="V4-C"):
    """Five ten-frame excerpts at 10 fps, each frame shown once, no interpolation."""
    if len(examples) != 5:
        return
    command = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1280x640",
               "-r","10","-i","-","-c:v","libx264","-crf","16","-pix_fmt","yuv420p",
               "-movflags","+faststart",str(folder/"closeups.mp4")]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as process, process.stdin:
        for example, pair in examples:
            for i,(old,new) in enumerate(zip(*pair,strict=True)):
                canvas = Image.new("RGB",(1280,640),"#0c0c0d")
                draw = ImageDraw.Draw(canvas)
                for x,tile,caption in ((24,old,f"{label}    /    ORIGINAL CUTS"),(656,new,"FRONT    /    ONE CLIP")):
                    canvas.paste(tile.resize((600,450),Image.Resampling.LANCZOS),(x,86))
                    draw.text((x,30),caption,font=font(26,True),fill=WHITE)
                draw.text((24,565),f"F{example['first']+i}     /     {example['event']}     •     AIA 171 Å"
                          "     /     10 FPS REVIEW    •    SAME MOSAIC CELL",font=font(23,True),fill=GOLD)
                process.stdin.write(canvas.tobytes())
    if process.returncode:
        raise RuntimeError("Could not encode front closeups")


def review(folder=V/"fronts", *, baseline=V/"c", label="V4-C"):
    """Audit both decodes, then show the exact cells, including the removed cuts."""
    old = _records(baseline)
    new = _records(folder)
    stats = json.loads((folder/"fronts.json").read_text())
    changes = stats["changes"]
    checks = transitions(folder,baseline)
    removed = 0
    previous = None
    for a,b in zip(old,new,strict=True):
        before,after = _identity(a),_identity(b)
        if before.keys() != after.keys() or a["frame"] != b["frame"]:
            raise ValueError("The comparison requires the identical grid and timeline")
        if previous:
            old_ids,new_ids = previous
            for box in before.keys() & old_ids.keys():
                cut = before[box] != old_ids[box]
                if after[box] != new_ids[box] and not cut:
                    raise ValueError("Front created an extra cut")
                removed += int(cut and after[box] == new_ids[box])
        previous = before,after
    if removed != stats["removed_cuts"]:
        raise ValueError("Selected and measured edit counts differ")
    checks["events"] = {k:sum(v.values()) for k,v in stats["event_windows"].items()}
    checks["replaced_windows"] = len(changes)
    checks["confirmed_removed_cuts"] = removed
    checks["changed_area"] = sum((p["last"]-p["first"]+1)*(p["box"][2]-p["box"][0])**2
                                 for p in changes)/(len(new)*1280**2)
    checks["examples"] = _examples(changes,checks["successes"])
    hits = {(tuple(s["box"]),s["frame"]) for s in checks["successes"]}
    eligible = []
    for change in changes:
        if (change["last"]-change["first"]==9
                and any((tuple(change["box"]),n) in hits for n in range(change["first"],change["last"]+1))):
            eligible.append(change)
    closeups = []
    seen = Counter()
    while eligible and len(closeups)<5:
        change = min(eligible, key=lambda c:(seen[c["event"]],-c["cuts"],c["error"]))
        eligible.remove(change)
        seen[change["event"]] += 1
        closeups.append((change,[[],[]]))
    checks["closeups"] = [change for change,_ in closeups]
    (folder/"transitions.json").write_text(json.dumps(checks,indent=2))
    if not (folder/"main.mp4").exists():
        _encode(folder/"main.mp4", [folder.with_suffix(".mp4")], f"[0:v]{CROP},setsar=1[picture]",0)
    if not checks["examples"]:
        return
    examples = checks["examples"]
    canvas = Image.new("RGB",(1536,72+468*len(examples)),"#0c0c0d")
    draw = ImageDraw.Draw(canvas)
    draw.text((24,18),"AIA 171 Å    /    MATCHED FRONTS     •     DECODED TILE COMPARISON",
              fill=GOLD,font=font(26,True))
    for i,example in enumerate(examples):
        first,last = example["first"],example["last"]
        keys = np.linspace(first,last,5).round().astype(int).tolist()
        top = 72+468*i
        x,y,r,b = example["box"]
        draw.text((24,top),f"{example['event']}    /    ({x}, {y})    •    {example['cuts']} cuts → one clip",
                  fill=WHITE,font=font(22,True))
        for j,n in enumerate(keys):
            draw.text((224+j*260,top+44),f"F{n}",fill=GOLD,font=font(19,True))
        for row,caption in enumerate((label,"FRONT")):
            draw.text((24,top+158+row*192),caption,fill=WHITE,font=font(24,True))
    for row,movie in enumerate([baseline.with_suffix(".mp4"),folder.with_suffix(".mp4")]):
        with _decode(movie,CROP) as source:
            for record in new:
                frame = _panel(source,movie,record["frame"],SIZE)
                for change,pair in closeups:
                    if change["first"] <= record["frame"] <= change["last"]:
                        pair[row].append(frame.crop(tuple(change["box"])))
                for i,example in enumerate(examples):
                    keys = np.linspace(example["first"],example["last"],5).round().astype(int).tolist()
                    if record["frame"] in keys:
                        l,t,r,b = example["box"]
                        tile = frame.crop((l,t,r,b)).resize((252,189),Image.Resampling.LANCZOS)
                        canvas.paste(tile,(224+keys.index(record["frame"])*260,148+i*468+row*192))
    canvas.save(folder/"examples.png")
    _closeups(closeups,folder,label)
