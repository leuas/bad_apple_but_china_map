"""Earth locators and typography. Never draw on a weather tile."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from .mars_detail import _globe
from .render import _font

BG = "#040b14"
WHITE = "#edf7ff"
MUTED = "#88a7bd"
CYAN = "#5ee2ed"
RULE = "#1b354c"
WORLD = (-180, -90, 180, 90)
GULF = (-91, 20, -77, 33)
PACIFIC = (107, 6, 154, 46)
NORTH_PACIFIC = (106, 5, 155, 56)
font = lru_cache(maxsize=24)(_font)


def label(canvas, x, y, text, size=16, color=MUTED, right=False):
    ImageDraw.Draw(canvas).text((x, y), text, font=font(size, True), fill=color,
                                anchor="rt" if right else "lt")


def project(bounds, size, lon, lat):
    west, south, east, north = bounds
    w, h = size
    return (lon-west)*w/(east-west), (north-lat)*h/(north-south)


def basemap(features, bounds, size):
    image = Image.new("RGB", size, "#091b2e")
    draw = ImageDraw.Draw(image)
    for feature in features:
        for i, ring in enumerate(feature["geometry"]["coordinates"]):
            points = [project(bounds, size, *p[:2]) for p in ring]
            draw.polygon(points, fill="#28516a" if not i else "#091b2e")
    for x in range(0, size[0], size[0]//12):
        draw.line((x, 0, x, size[1]), fill=RULE)
    for y in range(0, size[1], size[1]//6):
        draw.line((0, y, size[0], y), fill=RULE)
    return image


class Dashboard:
    def __init__(self, features, *, pacific=False, flow=False):
        self.pacific = pacific
        self.sector = NORTH_PACIFIC if flow else PACIFIC if pacific else GULF
        self.texture = np.asarray(basemap(features, WORLD, (2160, 1080)))
        self.base = Image.new("RGB", (1920, 1080), BG)
        self.base.paste(basemap(features, WORLD, (544, 272)), (1344, 422))
        self.base.paste(basemap(features, self.sector, (232, 216)), (1656, 756))
        draw = ImageDraw.Draw(self.base)
        draw.line((1324, 42, 1324, 1038), RULE, 2)
        draw.line((1344, 102, 1888, 102), RULE, 2)
        label(self.base, 24, 23, "V6-A     /     EARTH WEATHER", 18, CYAN)
        label(self.base, 1344, 40, "BAD APPLE!!", 38, WHITE)
        label(self.base, 1888, 40, "/ EARTH", 38, CYAN, True)
        label(self.base, 1344, 126, "01    ORIGINAL", color=CYAN)
        label(self.base, 1656, 126, "02    ORTHOGRAPHIC", color=CYAN)
        label(self.base, 1344, 392, "03    OBSERVATION FOOTPRINT", color=CYAN)
        label(self.base, 1888, 392, "64   SAMPLES", right=True)
        label(self.base, 1656, 724, "05    WEST PACIFIC" if pacific else "05    GULF SECTOR", color=CYAN)
        if pacific:
            label(self.base, 24, 1041, "JMA   /   NOAA     •     HIMAWARI-9     AHI     B03 + B02 + B01")
        else:
            label(self.base, 24, 1041, "NOAA    /    GOES-16     ABI     C02      •      RED VISIBLE     0.64 µm", 16)
            label(self.base, 1304, 1041, "HURRICANE MILTON     /     09 OCT 2024", 16, WHITE, True)

    def compose(self, panel, original, frame, mode, sample, coords, focus, scan, speed):
        canvas = self.base.copy()
        canvas.paste(panel, (24, 60))
        label(canvas, 1304, 23, f"08 × 08     /     {mode.upper()}     +     FRAME   {frame:04}", 18, WHITE, True)
        canvas.paste(original.resize((288, 216), Image.Resampling.LANCZOS), (1344, 156))
        lon, lat = coords[focus]
        globe = _globe(self.texture, lat, lon, radius=106)
        mask = Image.new("L", globe.size)
        ImageDraw.Draw(mask).ellipse((1, 1, 211, 211), fill=255)
        canvas.paste(globe, (1666, 158), mask)
        draw = ImageDraw.Draw(canvas)
        for bounds, size, left, top in [(WORLD, (544, 272), 1344, 422), (self.sector, (232, 216), 1656, 756)]:
            for point in coords:
                x, y = project(bounds, size, *point)
                draw.circle((left+x, top+y), 3, fill=WHITE, outline=BG)
            x, y = project(bounds, size, lon, lat)
            draw.circle((left+x, top+y), 9, outline=CYAN, width=2)
            draw.circle((left+x, top+y), 3, fill=CYAN)
        label(canvas, 1344, 724, f"04    LIVE CROP    /    CELL {focus+1:02}", color=CYAN)
        canvas.paste(sample.resize((288, 216), Image.Resampling.LANCZOS), (1344, 756))
        label(canvas, 1344, 992, f"{abs(lat):.3f}° {'N' if lat>=0 else 'S'}     {abs(lon):.3f}° {'E' if lon>=0 else 'W'}",
              19, WHITE)
        satellite = "HIMAWARI-9" if self.pacific else "GOES-16"
        label(canvas, 1888, 992, f"{speed:.0f}×    /    {satellite}", 19, CYAN, True)
        label(canvas, 1344, 1026, scan["utc"].replace("T", "  ").replace("Z", " UTC"), 17)
        label(canvas, 1888, 1026, "JMA   /   AHI" if self.pacific else "NOAA   /   ABI", 17, right=True)
        if self.pacific:
            label(canvas, 1304, 1041, f"FOCUS    /    {scan['event']}    +    {scan['utc'][:10]}", 16, WHITE, True)
        return canvas


def pacific_compare(original, panels, frame, metrics):
    """Color control shares every scan and camera with the adjacent luma control."""
    canvas = Image.new("RGB", (1920, 1080), BG)
    label(canvas, 40, 60, "V6-A   /   02", 25, CYAN)
    label(canvas, 40, 128, "BAD APPLE!!", 45, WHITE)
    label(canvas, 40, 188, "/ EARTH", 45, CYAN)
    label(canvas, 40, 268, f"FRAME    {frame:04}", 21, WHITE)
    label(canvas, 40, 370, "01    ORIGINAL", 18, CYAN)
    canvas.paste(original.resize((400, 300), Image.Resampling.LANCZOS), (40, 406))
    label(canvas, 40, 755, "JMA   /   NOAA", 18)
    label(canvas, 40, 798, "HIMAWARI-9    AHI", 25, WHITE)
    label(canvas, 40, 856, "8 × 8    /    64 LIVE CROPS", 18)
    label(canvas, 40, 950, "04 + 05    SAME CAMERA", 18, CYAN)
    label(canvas, 40, 988, "LUMA   VS   VISIBLE RGB", 18)
    for j, (title, panel, metric) in enumerate(zip(("FIXED", "LINEAR", "SMOOTH", "COLOR"), panels, metrics)):
        x, y = 500+704*(j%2), 22+528*(j//2)
        label(canvas, x, y, f"0{j+2}    {title}", 19, CYAN)
        label(canvas, x+640, y, f"MATCH   {metric['match_pct']:.2f}%    /    IoU   {metric['dark_iou_pct']:.2f}%",
              17, WHITE, True)
        canvas.paste(panel.resize((640, 480), Image.Resampling.LANCZOS), (x, y+30))
    return canvas


def compare(original, panels, frame, metrics, *, flow=False, versions=False, joint=False):
    canvas = Image.new("RGB", (1920, 1080), BG)
    label(canvas, 32, 107, "V6-A     /     EARTH WEATHER", 22, CYAN)
    label(canvas, 32, 155, "BAD APPLE!!   /   EARTH", 42, WHITE)
    label(canvas, 1888, 163, f"FRAME    {frame:04}   /   1049", 28, WHITE, True)
    motion = "JOINT" if joint else "FLOW LIMITED" if flow else "MOVING"
    titles = ("ORIGINAL", "FIXED   /   8 × 8", f"{motion}   /   8 × 8")
    if versions:
        titles = (("ORIGINAL", "V3    /    FLOW LIMITED RGB", "V4    /    JOINT RGB") if joint else
                  ("ORIGINAL", "V2    /    SMOOTH RGB", "V3    /    FLOW LIMITED RGB"))
    for j, (title, image) in enumerate(zip(titles, [original, *panels])):
        x = 32 + 624*j
        label(canvas, x, 264, f"0{j+1}    {title}", 23, CYAN)
        canvas.paste(image.resize((608, 456), Image.Resampling.LANCZOS), (x, 312))
        if j:
            m = metrics[j-1]
            text = f"MATCH   {m['match_pct']:.2f}%       DARK IoU   {m['dark_iou_pct']:.2f}%"
        else:
            text = "SOURCE   /   30 FPS"
        label(canvas, x, 802, text, 22, WHITE)
    ImageDraw.Draw(canvas).line((32, 896, 1888, 896), RULE, 2)
    credit = "JMA   /   NOAA    HIMAWARI-9    AHI    +    PACIFIC    RGB" if flow else (
        "NOAA   /   GOES-16    ABI C02      +      HURRICANE MILTON    09 OCT 2024")
    label(canvas, 32, 927, credit, 20)
    label(canvas, 1888, 927, "FULL RESOLUTION METRICS   /   BEFORE GUTTERS", 20, right=True)
    return canvas
