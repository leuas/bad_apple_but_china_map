"""Review the four walls on the same decoded pixel and motion support."""

from collections import defaultdict
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .mars_quadtree import SIZE, draw_sheet
from .render import video_pipes
from .sun import GOLD, LABEL, ORANGE, WHITE, font, measure
from .sun_camera import BASE, CELLS, MODES, N, ROOT, corners
from .sun_camera_render import tile
from .sun_compare import CROP_BOX, _encode
from .sun_diagnostics import _decode, PIXELS
from .sun_event_metrics import evaluate, _target_pipe
from .sun_events import ROOT as SOURCE
from .sun_flow import solar_flow
from .sun_joint import _active, _cos
from .sun_library_review import _screen
from .sun_matcher import THRESHOLD
from .sun_visual_metrics import _full_range, _read_frame


def _load(path):
    return json.loads(path.read_text())


def _records(folder):
    return list(map(json.loads,(folder/"frames.jsonl").read_text().splitlines()))


def decoded_motion(movie, shots, target, goals):
    """Identical 10x10 pooling for V5-A and B. Exclude one-pixel gutters."""
    ids = np.full((N,64),-1)
    for number,s in enumerate(shots):
        ids[s["start"]:s["stop"],s["cell"]] = number
    if (ids<0).any():
        raise ValueError("Missing take")
    samples = []
    endpoints = {}
    full = _full_range(movie)
    with _decode(movie) as stream:
        for i in range(N):
            data = _read_frame(stream,PIXELS,movie,i+900)
            y = np.frombuffer(data,np.uint8).reshape(8,120,8,160).transpose(0,2,1,3).reshape(64,120,160)
            levels = y.astype("f") if full else np.clip((y.astype("f")-16)*(255/219),0,255)
            levels[:,[0,-1]] = levels[:,[1,-2]]
            levels[:,:,[0,-1]] = levels[:,:,[1,-2]]
            samples.append(levels.reshape(64,12,10,16,10).mean((2,4)))
            for cell,key in enumerate(ids[i]):
                s = shots[key]
                if i in (s["start"],s["stop"]-1):
                    endpoints[i,cell] = levels[cell,1:-1,1:-1] >= THRESHOLD
    changes = []
    for s in shots:
        a,b,c = s["start"],s["stop"]-1,s["cell"]
        goals_here = goals[a:b+1,c]
        if .025 < goals_here.mean() < .975:
            changes.append([np.mean(goals_here[0]!=goals_here[-1]),
                            np.mean(endpoints[a,c]!=endpoints[b,c])])
    patches = np.stack([samples[:-2],samples[1:-1],samples[2:]],axis=2)
    sources = solar_flow(patches.reshape(-1,3,12,16),np.full((N-2)*64,160)).reshape(N-2,64,3)
    supported = (ids[:-2]==ids[2:]) & _active(target) & _active(sources)
    cosine = _cos(target[:,:,:2],sources[:,:,:2])
    angles = np.rad2deg(np.arccos(cosine))
    speed_error = abs(np.linalg.norm(target[:,:,:2],axis=2)-np.linalg.norm(sources[:,:,:2],axis=2))
    data = dict(angle_deg=float(angles[supported].mean()),pairs=int(supported.sum()),
                coverage=float(supported.sum()/_active(target).sum()),speed_mae=float(speed_error[supported].mean()),
                contour_shots=len(changes),median_endpoint_area=np.median(changes,axis=0).tolist())
    return data,supported,angles,sources


def path_stats(shots):
    paths = [np.array(s["path"]) for s in shots]
    steps = np.concatenate([np.diff(p,axis=0) for p in paths])
    speeds = np.linalg.norm(steps[:,:2],axis=1)
    accel = np.concatenate([np.diff(p[:,:2],n=2,axis=0) for p in paths])
    return dict(moving_shots=sum(bool(np.ptp(p,axis=0).max()>1e-6) for p in paths),
                speed_max=float(speeds.max()),speed_gt_4=int((speeds>4.00001).sum()),
                mean_speed=float(speeds.mean()),accel_max=float(np.linalg.norm(accel,axis=1).max()),
                max_angle_step=float(abs(steps[:,2]).max()),max_angle=float(abs(np.vstack(paths)[:,2]).max()),
                zoom=[float(np.vstack(paths)[:,3].min()),float(np.vstack(paths)[:,3].max())],
                max_magnification=max(80*p[:,3].max()/s["width"] for s,p in zip(shots,paths)))


def report(video,root,*,pair=None):
    baseline = _records(BASE/"eight")
    target = np.array([row["flow"] for row in baseline[:-2]])[:,:,:3]
    with _target_pipe(video,900,1050) as stream:
        raw = np.frombuffer(stream.read(),np.uint8).reshape(N,480,640,3)
    goals = np.stack([np.asarray(Image.fromarray(im).convert("L"))<128 for im in raw])
    goals = goals.reshape(N,8,60,8,80).transpose(0,1,3,2,4).reshape(N,64,60,80)
    results, support, angles, sources = {},{},{},{}
    folders = {folder.name:folder for folder in pair} if pair else {"a":BASE/"eight", **{m:root/m for m in MODES}}
    for mode,folder in folders.items():
        movie = folder.with_suffix(".mp4")
        shots = _load(folder/"shots.json")
        stats = _load(folder/"summary.json")
        visual = _load(folder/"visual.json") if folder.parent!=root else evaluate(video,movie,folder)
        lengths = [s["stop"]-s["start"] for s in shots]
        motion,support[mode],angles[mode],sources[mode] = decoded_motion(movie,shots,target,goals)
        t = visual["temporal"]
        if len(shots)-64!=t["replacements"]:
            raise ValueError("Clock and edit counts differ")
        row = dict(iou=stats["light_iou_mean"],edge=stats["edge_error_mean"],
                   decoded_iou=visual["decoded"]["figure_iou"],decoded_edge=visual["decoded"]["edge_error_rate"],
                   cuts=t["replacements"],switch_rate=t["switch_rate"],shots=len(shots),
                   four_frames=lengths.count(4),mean_run=float(np.mean(lengths)),median_run=float(np.median(lengths)),
                   motion=motion)
        if mode!="a":
            row["path"] = path_stats(shots)
            row["attribution"] = {k:v for k,v in _load(folder/"attribution.json").items() if k!="shots"}
        results[mode] = row
        print(mode,row["iou"],row["edge"],motion,flush=True)
    common = np.logical_and.reduce(list(support.values()))
    for mode,row in results.items():
        row["motion"]["common_angle_deg"] = float(angles[mode][common].mean()) if common.any() else None
    data = dict(versions=results,common_pairs=int(common.sum()),
                definition="IoU/edge: V5-A pre-encode per-frame mean. Decoded: pooled interior only. "
                           "Motion uses the same V5-A target flow and decoded 16x12 pooled Y in all "
                           "versions. Only valid uninterrupted triples. Common angle uses intersection. "
                           "Endpoint area = median target, decoded first/last XOR for shots with 2.5–97.5% "
                           "mean target coverage; 80x60 target and 158x118 decoded. Includes camera motion.")
    if pair:
        from .sun_ensemble import neighbor_report
        data["neighbors"] = neighbor_report(target,sources,support)
    if "d" in folders or "d2" in folders:
        from .sun_detail_review import detail_report
        data["detail"] = detail_report(goals,folders)
    (root/"report.json").write_text(json.dumps(data,indent=2,allow_nan=False))


def comparisons(root,stage,*,pair=None):
    if pair:
        folders = pair
        titles = {"b3":"V5-B3    /    CURVED TRACKS","c":"V5-C    /    COORDINATED TRACKS",
                  "d":"V5-D    /    FINE CONTOURS","d2":"V5-D2    /    RIDGES","e":"V5-E    /    FIXED NONUNIFORM"}
        labels = [titles[f.name] for f in pair]
        layouts = [("comparison",[0,1],928)]
    else:
        folders = [BASE/"eight",*(root/m for m in MODES)]
        labels = ["V5-A    /    LOCKED", "B1    /    PAN", "B2    /    PAN + ROTATE + ZOOM", "B3    /    CURVED TRACKS"]
        layouts = [("comparison",[0,3],928),("four_versions",[0,1,2,3],640)]
    for name,indices,side in layouts:
        height = side*3//4
        header = Image.new("RGBA",(1920,1080))
        still = Image.new("RGB",header.size)
        draw = ImageDraw.Draw(header)
        inputs,filters,positions = [],[],[]
        for j,k in enumerate(indices):
            x = 960-side-8+(j%2)*(side+16)
            y = 192 if len(indices)==2 else 44+j//2*532
            draw.text((x,y-31),labels[k],font=font(20,True),fill=GOLD if k else WHITE)
            inputs.append(folders[k].with_suffix(".mp4"))
            filters.append(f"[{j}:v]crop=1280:960:{CROP_BOX[0]}:{CROP_BOX[1]},scale={side}:{height}:flags=lanczos,setsar=1[p{j}]")
            positions.append(f"{x}_{y}")
            with Image.open(folders[k]/"main_00944.png") as panel:
                still.paste(panel.resize((side,height),Image.Resampling.LANCZOS),(x,y))
        if len(indices)==2:
            count = _load(folders[indices[-1]]/"summary.json")["tiles"]
            layout = "64" if count==64 else f"64 VS {count}"
            draw.text((24,931),f"NASA / SDO / AIA 171 Å   •   FALSE COLOR     /     {layout} CELLS    •    30 FPS",font=font(20,True),fill=GOLD)
        still.paste(header,mask=header)
        still.save(stage/f"{name}_00944.png")
        header.save(stage/"labels.png")
        count = len(indices)
        filters.append("".join(f"[p{i}]" for i in range(count))+
                       f"xstack=inputs={count}:layout={'|'.join(positions)}:fill=black,pad=1920:1080:0:0[wall]")
        filters.append(f"[wall][{count}:v]overlay=0:0[picture]")
        _encode(stage/f"{name}.mp4",[*inputs,stage/"labels.png"],";".join(filters),0)


def locked_control(video,root,stage):
    """Keep B3's cuts and exposures; lock each camera to its middle pose."""
    folder = root/"b3"
    rows = _records(folder)
    shots = _load(folder/"shots.json")
    groups = _load(root/"catalog.json")["events"]
    rgb = np.memmap(stage/"control.rgb",mode="w+",dtype="u1",shape=(N,64,120,160,3))
    jobs = defaultdict(list)
    for i,row in enumerate(rows):
        for cell,(event,crop,pose) in enumerate(zip(row["events"],row["crops"],row["camera"])):
            shot = shots[pose["shot"]]
            middle = (shot["start"]+shot["stop"])//2
            jobs[groups[event][crop[7]]["file"]].append((i,cell,crop,rows[middle]["camera"][cell]))
    for name,queue in jobs.items():
        with Image.open(SOURCE/name) as source:
            image = source.convert("RGB")
        for i,cell,crop,pose in queue:
            rgb[i,cell] = tile(image,crop,pose)
    metrics = []
    offset = _load(folder/"summary.json")["audio_start_seconds"]
    with video_pipes(video,stage/"b3_locked.mp4",900,N,size=SIZE,frame_pts=offset) as (stream,sink):
        for i,frame in enumerate(stream):
            panel = Image.fromarray(rgb[i].reshape(8,8,120,160,3).transpose(0,2,1,3,4).reshape(960,1280,3))
            goal = ImageOps.invert(frame.convert("L").resize(SIZE,Image.Resampling.LANCZOS))
            value,_ = measure(goal,panel,{},{},None)
            metrics.append(value)
            sink.write(draw_sheet(panel,CELLS,"black").tobytes())
    del rgb
    (stage/"control.rgb").unlink()
    result = {key:float(np.mean([r[key] for r in metrics if r[key] is not None]))
              for key in ("light_iou","edge_error","binary_match")}
    result["definition"] = "B3 shots, same IDs, D4, cuts and time, each pose frozen at floor((start+stop)/2)."
    (stage/"b3_locked.json").write_text(json.dumps(result,indent=2))
    labels = Image.new("RGBA",(1920,1080))
    draw = ImageDraw.Draw(labels)
    for x,text in [(24,"B3   /   LOCKED AT MIDPOINT"),(968,"B3   /   CONTINUOUS CAMERA")]:
        draw.text((x,130),text,font=font(25,True),fill=WHITE if x==24 else GOLD)
    draw.text((24,933),"SAME EXPOSURES   /   SAME CUTS   /   AIA 171 Å    •    FALSE COLOR",
              font=font(20,True),fill=GOLD)
    labels.save(stage/"labels.png")
    filters = ("[0:v]scale=928:696:flags=lanczos,setsar=1[l];"
               "[1:v]scale=928:696:flags=lanczos,setsar=1[r];"
               "[l][r]hstack,pad=1920:1080:32:192[wall];[wall][2:v]overlay=0:0[picture]")
    _encode(stage/"camera_ab.mp4",[stage/"b3_locked.mp4",folder/"main.mp4",stage/"labels.png"],filters,1)


def examples(root,stage,mode="b3"):
    """Show the same take with the solar clock and camera independently stopped."""
    rows = _records(root/mode)
    shots = _load(root/mode/"shots.json")
    groups = _load(root/"catalog.json")["events"]
    audit = _load(root/mode/"attribution.json")["shots"]
    selected = []
    for dominant in (False,True):
        candidates = []
        for s,info in zip(shots,audit):
            path = np.array(s["path"])
            if 12<=len(path)<=42 and info["camera_dominant"]==dominant:
                distance = np.linalg.norm(np.ptp(path[:,:2],axis=0))
                if distance>8:
                    candidates.append((distance*min(6,info["solar_mad"]+1),info["shot"]))
        selected.extend(k for _,k in sorted(candidates,reverse=True)[:3])
    if not selected:
        raise ValueError("No moving examples")
    with _screen(stage/"paths.mp4",10) as sink:
        for number,key in enumerate(selected):
            shot = shots[key]
            cell,start,stop = shot["cell"],shot["start"],shot["stop"]
            poses = [row["camera"][cell] for row in rows[start:stop]]
            box = rows[start]["crops"][cell]
            polygons = np.stack([corners(p["affine"],box[2]-box[0]) for p in poses])
            centers = polygons.mean(1)
            extent = np.ptp(polygons,axis=(0,1))
            width = int(max(extent[0],extent[1]*4/3)*1.4)//4*4
            left,top = np.clip(centers.mean(0)-[width/2,width*.375],0,[2048-width,2048-width*.75]).astype(int)
            def screen(points):
                return [tuple(p) for p in ((points-[left,top])*608/width+[40,152])]
            for i,pose in enumerate(poses):
                row = rows[start+i]
                crop = row["crops"][cell]
                with Image.open(SOURCE/groups[shot["event"]][crop[7]]["file"]) as im:
                    image = im.convert("RGB")
                if i==0:
                    frozen = image
                canvas = Image.new("RGB",(1920,1080),"#090808")
                draw = ImageDraw.Draw(canvas)
                def label(x,y,text,size=20,color=WHITE):
                    draw.text((x,y),text,font=font(size,True),fill=color,anchor="lt")
                label(40,36,f"V5-{mode.upper()}   /   TRACK {key:03d}     •     CELL {cell:02d}     /     F {900+start+i:05d}",29,GOLD)
                label(1240,40,"DIAGNOSTIC    /    10 FPS    •    1/3 SPEED",22)
                canvas.paste(image.crop((left,top,left+width,top+width*3//4)).resize((608,456)),(40,152))
                draw.polygon(screen(polygons[i]),outline=WHITE,width=3)
                draw.line(screen(centers),fill=GOLD,width=3)
                x,y = screen(centers)[i]
                draw.ellipse((x-5,y-5,x+5,y+5),fill=ORANGE)
                label(40,110,"DETECTOR    /    SOURCE + PATH")
                panels = [(image,poses[0],"TIME ONLY    /    FIXED VIEW"),
                          (frozen,pose,"CAMERA ONLY    /    FROZEN SUN"),
                          (image,pose,"FINAL TILE    /    TIME + CAMERA")]
                for x,y,(source,view,text) in zip([724,1310,724],[152,152,621],panels):
                    label(x,y-35,text,20,GOLD)
                    canvas.paste(tile(source,crop,view).resize((544,408)),(x,y))
                label(40,662,pose["utc"],25)
                label(40,718,"NASA / SDO / AIA 171 Å    •    FALSE COLOR",20,GOLD)
                scale = (box[2]-box[0])/160
                label(40,806,f"ΔX  {pose['dx']*scale:+6.2f}     ΔY  {pose['dy']*scale:+6.2f} PX")
                label(40,862,f"ANGLE  {pose['angle']:+5.2f}°    ZOOM  {pose['zoom']:.3f}×")
                label(40,966,f"{number+1:02d} / {len(selected):02d}    •    {i+1:02d} / {len(poses):02d}",21,LABEL)
                label(1310,660,"MEAN |ΔY|   /   SHOT",22,LABEL)
                for n,k in enumerate(("solar","camera","combined")):
                    label(1310,725+n*51,f"{k.upper():10}   {audit[key][k+'_mad']:.2f}",24)
                if audit[key]["camera_dominant"]:
                    label(1310,948,"CAMERA DOMINANT",22,ORANGE)
                if i==len(poses)//2:
                    canvas.save(stage/f"path_{key:03d}.png")
                sink.write(canvas.tobytes())


def merged_examples(pair,stage):
    """Replay real decoded cuts against the exact same interval in the new version."""
    old = _load(pair[0]/"shots.json")
    shots = _load(pair[1]/"shots.json")
    examples = []
    for number,shot in enumerate(shots):
        cuts = [s["start"] for s in old if s["cell"]==shot["cell"]
                and shot["start"]<s["start"]<shot["stop"]]
        if cuts:
            examples.append(dict(shot=number,cuts=cuts))
    if not examples:
        return
    # Decode each movie once. Retain only the requested cells, not entire walls.
    wanted = defaultdict(list)
    for ex in examples:
        shot = shots[ex["shot"]]
        for i in range(shot["start"],shot["stop"]):
            wanted[i].append(shot["cell"])
    patches = {}
    before,after = [f.name.upper() for f in pair]
    for folder in pair:
        mode,movie = folder.name.upper(),folder.with_suffix(".mp4")
        with subprocess.Popen(["ffmpeg","-v","error","-nostdin","-i",str(movie),"-vf",
                               f"crop=1280:960:{CROP_BOX[0]}:{CROP_BOX[1]}","-f","rawvideo",
                               "-pix_fmt","rgb24","-"],stdout=subprocess.PIPE) as process:
            for i in range(N):
                panel = Image.frombytes("RGB",SIZE,_read_frame(process.stdout,3*PIXELS,movie,900+i))
                for cell in wanted[i]:
                    patches[mode,i,cell] = panel.crop(CELLS[cell].box)
        if process.returncode:
            raise RuntimeError(f"Decode failed: {movie}")
    with _screen(stage/"merges.mp4",10) as sink:
        for ex in examples:
            shot = shots[ex["shot"]]
            cell,a,b = shot["cell"],shot["start"],shot["stop"]
            for i in range(a,b):
                wall = Image.new("RGB",(1920,1080),"#090808")
                draw = ImageDraw.Draw(wall)
                draw.text((38,38),f"CELL {cell:02d}    /    F {900+i:05d}    •    {shot['event']}",
                          font=font(28,True),fill=GOLD)
                draw.text((1878,38),"DECODED TILES    /    10 FPS",font=font(24,True),fill=LABEL,anchor="rt")
                for x,mode,cuts in [(40,before,ex["cuts"]),(976,after,[])]:
                    draw.text((x,110),f"V5-{mode}    /    {len(cuts)+1} {'TAKES' if cuts else 'TAKE'}",
                              font=font(24,True),fill=WHITE)
                    wall.paste(patches[mode,i,cell].resize((904,678),Image.Resampling.LANCZOS),(x,170))
                    for t in range(a,b):
                        left = x+904*(t-a)//(b-a)
                        right = x+904*(t-a+1)//(b-a)
                        draw.rectangle((left,895,right-3,918),fill=WHITE if t==i else "#60513a")
                        if t in cuts:
                            draw.line((left,884,left,933),fill=ORANGE,width=5)
                draw.text((40,970),"ORANGE   /   CUT       WHITE   /   PLAYHEAD",font=font(21,True),fill=LABEL)
                draw.text((1880,970),f"F {900+a} – {899+b}    /    AIA 171 Å",font=font(21,True),fill=GOLD,anchor="rt")
                sink.write(wall.tobytes())
    (stage/"merges.json").write_text(json.dumps(examples,indent=2))


def review(video,root=ROOT,*,mode=None):
    pair = (ROOT/"b3",root/"c") if mode=="c" else None
    if mode in ("d","d2","e"):
        from .sun_detail_review import closeups
    if mode=="e":
        from .sun_layout import BASE, layout_report
        pair = (BASE/"d2",root/mode)
        layout_report(video,pair)
    else:
        if mode in ("d","d2"):
            from .sun_ensemble import ROOT as C
            pair = (C/"c",root/mode)
        report(video,root,pair=pair)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        comparisons(root,stage,pair=pair)
        examples(root,stage,pair[1].name if pair else "b3")
        if pair:
            if mode in ("c","d"):
                merged_examples(pair,stage)
            if mode in ("d","d2","e"):
                closeups(video,pair,stage)
        else:
            locked_control(video,root,stage)
        for file in stage.iterdir():
            if file.name!="labels.png":
                file.replace(root/file.name)
