"""Contact sheet, fixed-window screening and a decoded V4-D comparison."""

from collections import Counter
from contextlib import contextmanager
import json
import sqlite3
import subprocess

from PIL import Image, ImageDraw

from .sun import GOLD, WHITE, font
from .sun_compare import CROP, _encode
from .sun_events import ROOT, V
from .sun_fronts import review as review_fronts
from .sun_library import CATEGORIES, LIBRARY, OUT, clips, resolve

# A wide field around a measured clip lets the viewer see its solar context.
EXHIBITS = {
    "filament": ("20120831-fast", 12),
    "outflow": ("20170910-limb", 12),
    "return": ("20110607-return", 7),
    "dimming": ("20110607-rise", 12),
    "expansion": ("20170906", 24),
    "loops": ("20240510", 60),
    "corona": ("20240514", 60),
}


@contextmanager
def _screen(path, fps):
    command = ["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
               "-r",str(fps),"-i","-","-c:v","libx264","-crf","16","-pix_fmt","yuv420p",
               "-movflags","+faststart",str(path)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder, encoder.stdin:
        yield encoder.stdin
    if encoder.returncode:
        raise RuntimeError(f"Failed to encode {path}")


def _exhibit(tag, catalog):
    event, length = EXHIBITS[tag]
    candidates = clips(tag,length=length,event=event)
    clip = max(candidates,key=lambda c:(c["width"] >= (48 if length<24 else 192), c["score"]))
    x,y,w = clip["x"],clip["y"],clip["width"]
    full = catalog[event]
    left = min(2048-448,max(0,x+w//2-224))
    top = min(2048-336,max(0,y+3*w//8-168))
    start = min(len(full)-60,max(0,clip["start"]-(60-length)//2))
    return dict(clip=clip, context=[left,top,left+448,top+336], first=start,
                observations=[r["id"] for r in full[start:start+60]])


def export(tag, event=None, length=None):
    """Export the best matching window at its native resolution and one exposure per frame."""
    from .sun import silent_video

    clip = next(clips(tag, event=event, length=length, limit=1), None)
    if clip is None:
        raise ValueError("No window matched the chosen tag, event and duration")
    rows, box = resolve(clip, json.loads((LIBRARY/"catalog.json").read_text()))
    folder = OUT/"clips"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f"{tag}_{clip['event']}_{clip['start']}_{clip['frames']}.mp4"
    if path.exists():
        raise FileExistsError(path)
    with silent_video(path,(clip["width"],clip["width"]*3//4)) as stream:
        for row in rows:
            with Image.open(ROOT/row["file"]) as source:
                stream.write(source.convert("RGB").crop(box).tobytes())
    path.with_suffix(".json").write_text(json.dumps(dict(clip=clip,observations=rows),indent=2))
    print(path)


def preview():
    OUT.mkdir(exist_ok=True,parents=True)
    catalog = json.loads((LIBRARY/"catalog.json").read_text())
    entries = [_exhibit(tag,catalog) for tag in CATEGORIES]
    with sqlite3.connect(LIBRARY/"clips.sqlite") as db:
        counts = dict(db.execute("SELECT tag,count(*) FROM clips GROUP BY tag"))
        unique = db.execute("SELECT count(*) FROM (SELECT DISTINCT event,start,frames,x,y,width FROM clips)").fetchone()[0]
    report = dict(categories=counts, unique_windows=unique, exhibits=entries,
                  notes="60 consecutive observations around each candidate. No loop, stretch or gain. "
                        "Exact indexed window marked by the gold time bar. Visual tags, not physical identifications.")
    (OUT/"library.json").write_text(json.dumps(report,indent=2))
    with _screen(OUT/"library.mp4",12) as stream:
        for i in range(60):
            canvas = Image.new("RGB",(1920,1080),"#100e0c")
            draw = ImageDraw.Draw(canvas)
            draw.text((38,24),"SOLAR MOTION    /    07",font=font(34,True),fill=WHITE)
            draw.text((1870,32),"NASA / SDO / AIA 171 Å     •     FALSE COLOR     /     12 FPS REVIEW",
                      anchor="rt",font=font(19,True),fill=GOLD)
            for n,entry in enumerate(entries):
                clip = entry["clip"]
                tag = clip["tag"]
                row = catalog[clip["event"]][entry["first"]+i]
                x,y = 38+(n%4)*470, 108+(n//4)*476
                draw.text((x,y), f"0{n+1}    {CATEGORIES[tag][0]}", font=font(23,True),fill=WHITE)
                with Image.open(ROOT/row["file"]) as disk:
                    canvas.paste(disk.crop(tuple(entry["context"])),(x,y+43))
                draw.text((x,y+406),row["utc"].replace("T","   "),font=font(17,True),fill=GOLD)
                a = clip["start"]-entry["first"]
                draw.line((x,y+390,x+447,y+390),fill="#50483c",width=3)
                draw.line((x+a*448//60,y+390,x+(a+clip["frames"])*448//60-1,y+390),fill=GOLD,width=4)
                draw.line((x+i*448//60,y+384,x+i*448//60,y+396),fill=WHITE,width=3)
            draw.text((1470,728),"FIXED SOLAR WINDOWS",font=font(23,True),fill=WHITE)
            draw.text((1470,785),"Gold    /    indexed interval\nWhite  /    current observation\n\nImage-plane candidates only",
                      font=font(19),fill=GOLD,spacing=10)
            if i==29:
                canvas.save(OUT/"library.png")
            stream.write(canvas.tobytes())


def review():
    folder = OUT/"specialists"
    baseline = V/"fronts"
    review_fronts(folder,baseline=baseline,label="V4-D")
    hits = json.loads((folder/"transitions.json").read_text())
    additions = json.loads((folder/"fronts.json").read_text())["changes"]
    new = [hit for hit in hits["successes"] if any(
        hit["box"]==p["box"] and hit["event"]==p["event"] and p["first"]<=hit["frame"]<=p["last"]
        for p in additions)]
    print("Total confirmed transitions:",hits["count"],"in new windows:",len(new),
          "by sequence:",Counter(h["event"] for h in new))
    _encode(OUT/"comparison.mp4",[baseline.with_suffix(".mp4"),folder.with_suffix(".mp4")],
            f"[0:v]{CROP},scale=960:720[a];[1:v]{CROP},scale=960:720[b];[a][b]hstack=2[picture]",1)
