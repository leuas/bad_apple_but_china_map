"""Visual checks on the observation library, independent of mosaic matching."""

import json
from collections import Counter
from contextlib import ExitStack

import numpy as np
from PIL import Image, ImageDraw

from .sun import GOLD, WHITE, font, silent_video
from .sun_events import D, E, EVENTS, ROOT
from .sun_motion import structure


def roi(image, rect, scale):
    x, y, w = rect
    return image.crop((scale*x, scale*y, scale*(x+w), scale*(y+3*w//4)))


def stats(group, frames):
    a = np.asarray(frames, np.float32)
    trend = a.mean((1, 2))
    residual = structure(a[:-1], a[1:])
    times = np.diff([r["epoch"] for r in group])
    return dict(first=group[0]["utc"], last=group[-1]["utc"], samples=len(group),
                cadence=dict(Counter(times.tolist())), mean_speed=float(times.mean()*30),
                mean=float(trend.mean()), brightness_change=float(abs(np.diff(trend)).mean()),
                brightness_percentiles=np.percentile(a, [5,50,95]).tolist(),
                saturation=float((a>=245).mean()), median_structure=float(np.median(residual)),
                p95_structure=float(np.percentile(residual,95)),
                jump_ratio=float(np.percentile(residual,95)/max(.001,np.median(residual))),
                temporal_second_difference=float(abs(np.diff(a,2,axis=0)).mean()))


def survey():
    E.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((ROOT/"catalog.json").read_text())
    report = dict(events={}, cadence={}, resolution={})
    sample = {day[:8]: [] for day in EVENTS}
    with ExitStack() as stack:
        disks = stack.enter_context(silent_video(E/"events.mp4",(1536,1080)))
        wall = stack.enter_context(silent_video(E/"wall.mp4",(1920,1080)))
        for i in range(150):
            screen = Image.new("RGB",(1536,1080),"#090808")
            detail = Image.new("RGB",(1920,1080))
            draw = ImageDraw.Draw(screen)
            for j,(date,(_,step,rect)) in enumerate(EVENTS.items()):
                day = date[:8]
                row = catalog[day][i]
                with Image.open(ROOT/row["file"]) as im:
                    x,y = j%3*512,j//3*540
                    screen.paste(im.resize((504,504),Image.Resampling.LANCZOS),(x+4,y+30))
                    draw.text((x+14,y+5),f"{day}   /   {row['utc'][11:19]} UTC   /   ~{step*30}×",
                              font=font(18,True),fill=GOLD)
                    crop = roi(im,rect,2)
                    sample[day].append(np.asarray(crop.convert("L").reduce(4)))
                    detail.paste(crop.resize((640,480),Image.Resampling.LANCZOS).crop((1,1,639,479)),
                                 (j%3*640+1,j//3*480+80))
                    if j == 2:
                        quiet = roi(im,(272,330,256),2)
                        detail.paste(quiet.resize((640,480),Image.Resampling.LANCZOS).crop((1,1,639,479)),(1281,560))
            draw.text((1050,740),"AIA 171 Å   /   FIVE EVENTS",fill=GOLD,font=font(27,True))
            draw.text((1050,800),"EUV false colour    •    NASA / SDO / AIA",fill=WHITE,font=font(19,True))
            draw.text((1050,845),"Helioviewer   /   Independent UTC clocks",fill=WHITE,font=font(18,True))
            ImageDraw.Draw(detail).text((32,21),"AIA 171 Å     /     2012-08-31    •    2017-09-06    •    2024-05-10     /     2024-05-14    •    2024-10-03    •    QUIET DISK",
                                         font=font(22,True),fill=GOLD)
            disks.write(screen.tobytes())
            wall.write(detail.tobytes())
            if i==35:
                detail.save(E/"wall.png")
    for date,(_,_,rect) in EVENTS.items():
        day = date[:8]
        report["events"][day] = dict(roi=rect, **stats(catalog[day][:150],sample[day]))
    controls = json.loads((D/"catalog.json").read_text())["observations"]
    by_id = {r["id"]:r for r in controls}
    sharpness = []
    with silent_video(E/"resolution.mp4",(1560,660)) as sink:
        for i,row in enumerate(catalog["control"]):
            canvas = Image.new("RGB",(1560,660))
            draw = ImageDraw.Draw(canvas)
            paths = [ROOT.parent/"aia171_20240510_v3"/by_id[row["id"]]["file"],ROOT/row["file"]]
            pair = []
            for j,path in enumerate(paths):
                with Image.open(path) as im:
                    crop = roi(im,(524,442,384),j+1).resize((768,576),Image.Resampling.LANCZOS)
                canvas.paste(crop,(6+780*j,72))
                draw.text((22+780*j,20),f"{1024*(j+1)} px disk   /   {row['utc']}",font=font(22,True),fill=GOLD)
                pair.append(float(abs(np.diff(np.asarray(crop.convert('L'),dtype=np.float32),axis=1)).mean()))
            sharpness.append(pair)
            sink.write(canvas.tobytes())
            if i==12:
                canvas.save(E/"resolution.png")
    report["resolution"] = dict(roi=[524,442,384], matched_ids=len(sharpness),
                                mean_horizontal_gradient=np.mean(sharpness,axis=0).tolist())
    clocks = json.loads((E.parent/"sun_v3/motion.json").read_text())["clocks"]
    for step,group in clocks.items():
        frames = []
        for row in group:
            with Image.open(ROOT.parent/"aia171_20240510_v3"/row["file"]) as im:
                frames.append(np.asarray(roi(im,(640,531,224),1).convert("L").reduce(2)))
        report["cadence"][step] = stats(group, frames)
    # The four synchronized speed tests already exist. Reuse the original encode.
    (E/"speeds.mp4").write_bytes((E.parent/"sun_v3/speed_comparison.mp4").read_bytes())
    report["speed_source"] = "output/sun_v3/motion.json: clocks, ROI 5"
    report["jpeg_bytes"] = sum(f.stat().st_size for f in ROOT.glob("*.jpg"))
    report["archive_bytes"] = sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file())
    (E/"survey.json").write_text(json.dumps(report,indent=2))
