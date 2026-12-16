"""Independent V5-D detail measurements on decoded, unmarked panels."""

from contextlib import ExitStack
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from .sun import GOLD, LABEL, WHITE, font
from .sun_camera import N
from .sun_compare import CROP
from .sun_detail import thin
from .sun_diagnostics import _decode, _pipe, PIXELS
from .sun_ensemble import neighbors
from .sun_event_metrics import _target_pipe
from .sun_library_review import _screen
from .sun_matcher import THRESHOLD
from .sun_visual_metrics import _full_range, _read_frame


def _metrics(movie,goals,*,common_interior=None):
    # Mark thin features on the whole original, never per tile. A boundary
    # crossing a seam must not be confused with the gutter itself.
    hits = np.zeros(2,dtype=np.int64)
    counts = np.zeros_like(hits)
    highlights = figure = pairs = 0
    brightness_gap = 0.
    full = _full_range(movie)
    left,right = np.array([(i,j) for i in range(64) for j in neighbors(i) if j>i]).T
    interior = np.ones((960,1280),bool)
    interior.reshape(8,120,8,160)[:,[0,-1],:,:] = False
    interior.reshape(8,120,8,160)[:,:,:,[0,-1]] = False
    if common_interior is not None:
        interior &= common_interior
    with _decode(movie) as stream:
        for i,tiles in enumerate(goals):
            target = tiles.reshape(8,8,60,80).transpose(0,2,1,3).reshape(480,640)
            narrow = thin(target,6).repeat(2,0).repeat(2,1) & interior
            target = target.repeat(2,0).repeat(2,1)
            raw = _read_frame(stream,PIXELS,movie,i+900)
            y = np.frombuffer(raw,np.uint8).reshape(960,1280).astype("f")
            if not full:
                y = np.clip((y-16)*(255/219),0,255)
            bright = y>=THRESHOLD
            for k in (0,1):
                region = narrow & (target==k)
                counts[k] += region.sum()
                hits[k] += (region & (bright==k)).sum()
            highlights += int(((y>210)&target&interior).sum())
            figure += int((target&interior).sum())
            if common_interior is not None:
                continue  # Adjacency differs across layouts.
            inside = tiles.mean((1,2))>.9
            both = inside[left] & inside[right]
            means = y.reshape(8,120,8,160)[:,1:-1,:,1:-1].mean((1,3)).ravel()
            brightness_gap += float(abs(means[left]-means[right])[both].sum())
            pairs += int(both.sum())
    result = dict(narrow_pixels=counts.tolist(),stroke_recall=float(hits[1]/counts[1]),
                  gap_recall=float(hits[0]/counts[0]),highlight_share=highlights/figure)
    if pairs:
        result.update(adjacent_level_gap=brightness_gap/pairs,adjacent_pairs=pairs)
    return result


def detail_report(goals,folders):
    result = {mode:_metrics(folder.with_suffix(".mp4"),goals) for mode,folder in folders.items()}
    result["definition"] = (
        "In the 640x480 original, a narrow feature has the opposite target class six pixels away "
        "on both sides horizontally or vertically. Duplicate labels 2x and exclude gutters. "
        "Measure decoded agreement separately for dark gaps and bright strokes at Y >= 63. "
        "Highlights: Y > 210 inside the target figure. Adjacent gap: mean absolute difference of "
        "tile means for touching pairs both >90% target figure. No semantic body-part labels.")
    tracks = {}
    for mode,folder in folders.items():
        shots = json.loads((folder/"shots.json").read_text())
        audit = json.loads((folder/"attribution.json").read_text())["shots"]
        tracks[mode] = [(s,a) for s,a in zip(shots,audit,strict=True) if a["mostly_static_texture"]]
    current = "d2" if "d2" in folders else "d"
    result["weak_recheck"] = [
        dict(cell=s["cell"],start=s["start"]+900,stop_exclusive=s["stop"]+900,
             still_flagged=any(t["cell"]==s["cell"] and t["start"]<s["stop"] and s["start"]<t["stop"]
                               for t,_ in tracks[current]))
        for s,_ in tracks["c"]]
    return result


def closeups(video,pair,stage):
    """Same fixed screen regions at 1/3 speed, including difficult hand poses."""
    # Coordinates in the 1280x960 panel; no annotation inside the crops.
    regions = [(928,954,(320,168,960,648)),(999,1017,(320,40,960,520)),
               (1017,1050,(240,280,880,760))]
    with ExitStack() as stack:
        raw = stack.enter_context(_target_pipe(video,900,1050))
        movies = [folder.with_suffix(".mp4") for folder in pair]
        streams = [stack.enter_context(_pipe([
            "ffmpeg","-v","error","-nostdin","-i",str(movie),"-vf",CROP,
            "-pix_fmt","rgb24","-f","rawvideo","-"],stdout=subprocess.PIPE)) for movie in movies]
        sink = stack.enter_context(_screen(stage/"details.mp4",10))
        for frame in range(900,1050):
            source = Image.frombytes("RGB",(640,480),_read_frame(raw,640*480*3,video,frame))
            panels = [Image.frombytes("RGB",(1280,960),_read_frame(stream,3*PIXELS,path,frame))
                      for stream,path in zip(streams,movies)]
            box = next((box for a,b,box in regions if a<=frame<b),None)
            if not box:
                continue
            sheet = Image.new("RGB",(1920,1080),"#090808")
            draw = ImageDraw.Draw(sheet)
            draw.text((36,43),f"CONTOUR DETAIL    /    F {frame:05d}",font=font(30,True),fill=GOLD)
            draw.text((1880,48),"10 FPS   /   DECODED    •    AIA 171 Å",font=font(21,True),fill=LABEL,anchor="rt")
            source_box = tuple(c//2 for c in box)
            sheet.paste(source.resize((320,240)),(800,104))
            draw.rectangle(tuple(c//4+(800 if k%2==0 else 104) for k,c in enumerate(box)),outline=GOLD,width=2)
            labels = ("ORIGINAL", *("V5-"+folder.name.upper() for folder in pair))
            for x,title,image in zip((16,656,1296),labels,
                                     (source.crop(source_box),*(panel.crop(box) for panel in panels))):
                draw.text((x+10,406),title,font=font(24,True),fill=GOLD if x==1296 else WHITE)
                sheet.paste(image.resize((608,456),Image.Resampling.LANCZOS),(x,462))
            layout = "FIXED LAYOUTS" if pair[1].name=="e" else "64 UNDIVIDED CELLS"
            draw.text((36,978),f"NASA / SDO / AIA    •    FALSE COLOR     /     {layout}",
                      font=font(19,True),fill=LABEL)
            if frame in (944,1010,1022,1030,1049):
                sheet.save(stage/f"detail_{frame:05d}.png")
            sink.write(sheet.tobytes())
