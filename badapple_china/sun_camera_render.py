"""Render and audit V5-B. Decode each 2048px exposure once across the three walls."""

from collections import defaultdict
import json
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image, ImageOps

from .mars_quadtree import GAP, ORIGIN, SIZE, Leaf, draw_sheet
from .render import video_pipes
from .sun import audio_offset, dashboard, measure
from .sun_camera import CELLS, MODES, N, ROOT, affine, corners, valid
from .sun_cd import STILLS
from .sun_compare import CROP, _encode
from .sun_event_bank import Disks
from .sun_event_render import verify_mux
from .sun_events import ROOT as SOURCE
from .sun_matcher import Clip


def tile(image, crop, pose):
    l,t,r,b = crop[:4]
    size = (r-l,b-t)
    if pose["dx"] == pose["dy"] == pose["angle"] == 0 and pose["zoom"] == 1:
        x,y,w,_,turn = crop[4:]
        patch = image.crop((x,y,x+w,y+w*3//4))
        if turn >= 4:
            patch = ImageOps.mirror(patch)
        if turn%4:
            patch = patch.transpose(Image.Transpose.ROTATE_180)
        return patch.resize(size,Image.Resampling.LANCZOS)
    return image.transform(size,Image.Transform.AFFINE,pose["affine"],Image.Resampling.BICUBIC)


def check_path(mode, path, width, output_width=160):
    if len(path)<4 or not np.isfinite(path).all():
        raise ValueError("Invalid take")
    speed = np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)*output_width/160
    accel = np.linalg.norm(np.diff(path[:,:2],n=2,axis=0),axis=1)*output_width/160
    if (speed.max()>8.00001 or accel.max()>1.25001 or abs(path[:,2]).max()>7.50001
            or abs(np.diff(path[:,2])).max()>1.00001 or abs(path[:,3]-1).max()>.10001
            or abs(np.diff(path[:,3])).max()>.01201 or output_width*path[:,3].max()/(2*width)>1.25001):
        raise ValueError("Out-of-budget camera path")
    if mode=="b1" and (path[:,2].any() or (path[:,3]!=1).any()):
        raise ValueError("B1 must be translation only")


def manifest(disks, mode, shots, cells=CELLS):
    count = len(cells)
    coverage = np.zeros(SIZE[::-1],np.int16)
    for node in cells:
        l,t,r,b = node.box
        if not (0<=l<r<=SIZE[0] and 0<=t<b<=SIZE[1]):
            raise ValueError("Invalid layout bounds")
        coverage[t:b,l:r] += 1
    if not np.all(coverage==1):
        raise ValueError("Layout has gaps or overlaps")
    frames = [dict(frame=900+i, crops=[None]*count, events=[None]*count, ids=[None]*count,
                   resolutions=[2048]*count, camera=[None]*count) for i in range(N)]
    for number, shot in enumerate(shots):
        cell,start,stop = shot["cell"],shot["start"],shot["stop"]
        event = shot["event"]
        path = np.array(shot["path"])
        section = disks.slices[event]
        site = np.array([shot["x"],shot["y"],shot["width"],section.start+shot["index"],shot["turn"]])
        if not (0<=cell<count and 0<=start<stop<=N and stop-start==len(path) and shot["index"]>=0
                and shot["turn"] in (0,2,4,6) and valid(disks,site,path)):
            raise ValueError(f"Invalid take {mode}:{number}")
        box = cells[cell].box
        width = box[2]-box[0]
        check_path(mode,path,site[2],width)
        for j,(dx,dy,angle,zoom) in enumerate(shot["path"]):
            row = frames[start+j]
            index = shot["index"]+j
            source = disks.groups[event][index]
            if row["camera"][cell] or (j and source["epoch"]<=disks.groups[event][index-1]["epoch"]):
                raise ValueError("Overlapping shots or non-monotone exposure clock")
            row["crops"][cell] = [*box,2*shot["x"],2*shot["y"],2*shot["width"],index,shot["turn"]]
            row["events"][cell] = event
            row["ids"][cell] = source["id"]
            row["camera"][cell] = dict(shot=number,dx=dx,dy=dy,angle=angle,zoom=zoom,utc=source["utc"],
                                       affine=list(affine(site,path[j],width)))
    for row in frames:
        if None in row["crops"]:
            raise ValueError("Incomplete panel")
        keys = {(obs,*np.round(pose["affine"],6)) for obs,pose in zip(row["ids"],row["camera"])}
        row["duplicate_views"] = len(row["ids"])-len(keys)
        if row["duplicate_views"]:
            raise ValueError(f"Repeated frame at {row['frame']}")
    return frames


def rasterize(frames, groups, temp):
    # Random writes grouped by observation, sequential reads during encoding.
    # A temporary file keeps the complete three-version RGB wall off the heap.
    shape = (len(frames),N,*SIZE[::-1])
    rgb = np.memmap(temp/"rgb",mode="w+",dtype="u1",shape=(*shape,3))
    fixed = np.memmap(temp/"held",mode="w+",dtype="u1",shape=shape)
    queue = defaultdict(list)
    for m,rows in enumerate(frames.values()):
        for i,row in enumerate(rows):
            for cell,(crop,event,pose) in enumerate(zip(row["crops"],row["events"],row["camera"])):
                before = rows[i-1]["camera"][cell] if i else None
                if before and before["shot"]!=pose["shot"]:
                    before = None
                queue[groups[event][crop[7]]["file"]].append((m,i,cell,crop,pose,before))
    for name,jobs in queue.items():
        with Image.open(SOURCE/name) as source:
            image = source.convert("RGB")
        cache = {}
        for m,i,cell,crop,pose,before in jobs:
            def get(camera):
                key = (r-l,*camera["affine"])
                if key not in cache:
                    cache[key] = tile(image,crop,camera)
                return cache[key]
            l,t,r,b = crop[:4]
            rgb[m,i,t:b,l:r] = get(pose)
            if before:
                # New exposure through the PREVIOUS pose: one counterfactual
                # separates time change at fixed pose from pan at fixed time.
                fixed[m,i,t:b,l:r] = get(before).convert("L")
    return rgb,fixed


def components(old, held, new):
    """Absolute Y differences are not additive. Keep standalone magnitudes."""
    solar = np.abs(held-old)
    camera = np.abs(new-held)
    actual = np.abs(new-old)
    allocated = actual*solar.astype("f")/np.maximum(1,solar+camera)
    return [float(a.sum(dtype=np.float64)) for a in (solar,camera,actual,allocated)]


def attribution(rows,shots,levels,fixed):
    totals = np.zeros((len(shots),4))
    areas = np.zeros(len(shots),int)
    cuts = 0
    for i in range(1,N):
        for cell,pose in enumerate(rows[i]["camera"]):
            key = pose["shot"]
            l,t,r,b = rows[i]["crops"][cell][:4]
            region = np.s_[t+1:b-1,l+1:r-1]
            old = levels[i-1][region].astype(np.int16)
            new = levels[i][region].astype(np.int16)
            if key!=rows[i-1]["camera"][cell]["shot"]:
                cuts += int(abs(new-old).sum())
            else:
                totals[key] += components(old,fixed[i][region].astype(np.int16),new)
                areas[key] += old.size
    reports = []
    for key,(solar,cam,actual,assigned) in enumerate(totals):
        n = int(areas[key])
        reports.append(dict(shot=key,solar_mad=solar/n,camera_mad=cam/n,combined_mad=actual/n,
                            camera_dominant=bool(cam>2*solar),mostly_static_texture=bool(cam>2*solar and solar/n<1),
                            solar_allocated_share=assigned/actual if actual else None))
    solar,cam,actual,assigned = totals.sum(0)
    total = actual+cuts
    return dict(shots=reports,solar_abs=solar,camera_abs=cam,combined_abs=actual,switch_abs=cuts,
                solar_share=assigned/total,camera_share=(actual-assigned)/total,switch_share=cuts/total,
                camera_dominant=sum(r["camera_dominant"] for r in reports),
                mostly_static_texture=sum(r["mostly_static_texture"] for r in reports),
                definition="Interior pre-encode Y. A=previous, H=new exposure at old pose, B=new. "
                           "Standalone |H-A|, |B-H| and |B-A| need not add. Allocate |B-A| per pixel in "
                           "ratio |H-A|:|B-H|; all change across cuts assigned to switch. Heuristic, not "
                           "physical causality. Dominant if camera >2x solar; mostly static if also solar MAD <1.")


def verify_stills(folder,rows,groups):
    checked = 0
    for number in STILLS:
        row = rows[number-900]
        sheet = Image.new("RGB",SIZE)
        for crop,event,pose in zip(row["crops"],row["events"],row["camera"]):
            with Image.open(SOURCE/groups[event][crop[7]]["file"]) as image:
                patch = tile(image.convert("RGB"),crop,pose)
            sheet.paste(patch.crop((1,1,patch.width-1,patch.height-1)),(crop[0]+1,crop[1]+1))
            checked += 1
        with Image.open(folder/f"main_{number:05d}.png") as still, Image.open(folder/f"frame_{number:05d}.png") as hud:
            x,y = ORIGIN
            if not (sheet.tobytes()==still.tobytes()==hud.crop((x,y,x+1280,y+960)).tobytes()):
                raise ValueError(f"Provenance mismatch at {number}")
    return checked


def encode(video, movie, folder, rows, shots, rgb, fixed, disks, offset, cells=CELLS):
    began = time.perf_counter()
    levels = np.empty((N,*SIZE[::-1]),np.uint8)
    count = len(cells)
    regions = [np.s_[t:b,l:r] for l,t,r,b in (n.box for n in cells)]
    previous,last,focus = {},None,None
    with video_pipes(video,movie,900,N,frame_pts=offset) as (stream,sink):
        for i,(row,original) in enumerate(zip(rows,stream,strict=True)):
            panel = Image.fromarray(rgb[i])
            levels[i] = panel.convert("L")
            current = {}
            for crop,event in zip(row["crops"],row["events"]):
                x,y,w,index,turn = crop[4:]
                current[tuple(crop[:4])] = Clip(x,y,w,disks.slices[event].start+index,turn)
            goal = ImageOps.invert(original.convert("L").resize(SIZE,Image.Resampling.LANCZOS))
            metrics,last = measure(goal,panel,current,previous,last)
            previous = current
            retained = sum(p["shot"]==q["shot"] for p,q in zip(row["camera"],rows[i-1]["camera"])) if i else 0
            metrics.update(retained=retained,replaced=count-retained if i else 0,duplicate_views=row["duplicate_views"])
            row.update(metrics)
            if focus is None or row["camera"][focus]["shot"]!=rows[i-1]["camera"][focus]["shot"]:
                focus = max(range(count),key=lambda j:(levels[i][regions[j]].mean()>70,
                            min(24,shots[row["camera"][j]["shot"]]["stop"]-i),levels[i][regions[j]].std()))
            box = cells[focus].box
            row["focus"] = box
            clip = current[box]
            clock = disks.local[clip.index]
            display = disks.rows
            if not clock and clip.index:
                display = list(display)
                display[clip.index-1] = dict(epoch=2*display[clip.index]["epoch"]-display[clip.index+1]["epoch"])
            sheet = draw_sheet(panel,cells,"black")
            canvas,_ = dashboard(original,sheet,900+i,(box,clip),count,disks,display,
                                 footprint=corners(row["camera"][focus]["affine"],box[2]-box[0]),
                                 detail=panel.crop(box))
            sink.write(canvas.tobytes())
            if i+900 in STILLS:
                canvas.save(folder/f"frame_{900+i:05d}.png")
                sheet.save(folder/f"main_{900+i:05d}.png")
    stats = attribution(rows,shots,levels,fixed)
    (folder/"attribution.json").write_text(json.dumps(stats,indent=2,allow_nan=False))
    with (folder/"frames.jsonl").open("w") as out:
        for row in rows:
            out.write(json.dumps(row,allow_nan=False)+"\n")
    (folder/"shots.json").write_text(json.dumps(shots,indent=2))
    lengths = [len(s["path"]) for s in shots]
    summary = dict(mode=folder.name,frames=N,start_frame=900,end_exclusive=1050,
                   grid=8 if cells==CELLS else "fixed nonuniform",tiles=count,
                   gap=GAP,origin=ORIGIN,shots=len(shots),cuts=len(shots)-count,mean_run=float(np.mean(lengths)),
                   median_run=float(np.median(lengths)),four_frames=lengths.count(4),audio_start_seconds=offset,
                   encode_and_attribution_seconds=time.perf_counter()-began,
                   **{k+"_mean":float(np.mean([r[k] for r in rows if r[k] is not None]))
                      for k in ("light_iou","dark_iou","edge_error","binary_match")})
    (folder/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


def render(video,root=ROOT,variants=MODES):
    began = time.perf_counter()
    plan = json.loads((root/"plan.json").read_text())
    groups = json.loads((root/"catalog.json").read_text())["events"]
    offset = audio_offset(video,900,1050)
    modes = [m for m in variants if not (root/m).exists()]
    if not modes or any((root/f"{m}.mp4").exists() for m in modes):
        raise FileExistsError("Choose a fresh render destination")
    disks = Disks(groups,2048)
    cells = [Leaf(*node,0) for node in plan["layout"]] if "layout" in plan else CELLS
    frames = {m:manifest(disks,m,plan["plans"][m],cells) for m in modes}
    with TemporaryDirectory(dir=root) as tmp:
        temp = Path(tmp)
        print("Verified all planned trajectories, rendering native JPEGs",flush=True)
        rgb,fixed = rasterize(frames,groups,temp)
        raster_seconds = time.perf_counter()-began
        print("Shared raster",raster_seconds,flush=True)
        for m,mode in enumerate(modes):
            folder,movie = temp/mode,temp/f"{mode}.mp4"
            folder.mkdir()
            rows = frames[mode]
            encode(video,movie,folder,rows,plan["plans"][mode],rgb[m],fixed[m],disks,offset,cells)
            verified = verify_stills(folder,rows,groups)
            verify_mux(video,movie,folder,N,offset,N*len(cells),verified)
            _encode(folder/"main.mp4",[movie],f"[0:v]{CROP},setsar=1[picture]",0)
            folder.rename(root/mode)
            movie.rename(root/movie.name)
        del rgb,fixed
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (root/"performance.json").write_text(json.dumps(dict(modes=modes,plan_seconds=plan["seconds"],
        load_and_raster_seconds=raster_seconds,render_and_verify_seconds=time.perf_counter()-began,
        peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024),indent=2))
