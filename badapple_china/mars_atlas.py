"""4K Mars contact sheet with a map, globe and replayable crop coordinates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .mars import ACCENT, GRID, LABEL, THRESHOLD, VIKING_SHA256, VIKING_URL
from .mars_detail import DetailMosaic, Layout, _globe
from .render import WHITE, _font, video_pipes

UHD = (3840, 2160)
ATLAS = Layout(320, 240, None)
ADAPTIVE = Layout(ATLAS.width, ATLAS.height, None, adaptive=True)
GAP = 4
ORIGIN = (68, 106)
MAP_ORIGIN = (2768, 900)
MAP_SIZE = (956, 478)


def cell_xy(cell: int) -> tuple[int, int]:
    row, col = divmod(cell, GRID)
    return ORIGIN[0] + col * (ATLAS.width + GAP), ORIGIN[1] + row * (ATLAS.height + GAP)


def _dashboard(image: Image.Image) -> Image.Image:
    canvas = Image.new("RGB", UHD, (18, 16, 17))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((2720, 106, 3771, 2053), fill=(33, 29, 29))
    draw.rectangle((2768, 158, 2780, 210), fill=ACCENT)
    draw.text((2808, 149), "BAD APPLE!!   /   MARS", font=_font(56, True), fill=WHITE)
    label = _font(28, True)
    draw.text((2768, 255), "SOURCE    /    4:3", font=label, fill=LABEL)
    draw.rectangle((2768, 308, 3723, 811), fill="black")
    draw.text((2768, 846), "ACTIVE LOCATIONS", font=label, fill=LABEL)
    draw.text((3480, 852), "BASE", anchor="rt", font=label, fill=WHITE)
    draw.text((3724, 852), "/   EDGE TILES", anchor="rt", font=label, fill=ACCENT)
    canvas.paste(image.resize(MAP_SIZE, Image.Resampling.LANCZOS), MAP_ORIGIN)
    draw.line((2768, 1957, 3724, 1957), fill=ACCENT, width=3)
    draw.text((2768, 1985), "VIKING   /   MDIM 2.1     •     NASA AMES + USGS     •     1 KM/PX",
              font=_font(25, True), fill=LABEL)
    return canvas


def _compose(base, texture, mosaic, panel, source, fields, contours, frame):
    canvas = base.copy()
    draw = ImageDraw.Draw(canvas)
    for cell in range(GRID**2):
        x, y = cell % GRID * ATLAS.width, cell // GRID * ATLAS.height
        left, top = cell_xy(cell)
        canvas.paste(panel.crop((x, y, x + ATLAS.width, y + ATLAS.height)), (left, top))
        if mosaic.layout.adaptive and mosaic.split.flat[cell]:
            # Trim two pixels from each adjoining child; do not shrink or stretch terrain.
            mx, my = left + ATLAS.width // 2, top + ATLAS.height // 2
            gap_colour = base.getpixel((0, 0))
            canvas.paste(gap_colour, (mx - GAP // 2, top, mx + GAP // 2, top + ATLAS.height))
            canvas.paste(gap_colour, (left, my - GAP // 2, left + ATLAS.width, my + GAP // 2))
    if mosaic.landmarks:
        cell, (name, lat, lon) = next(iter(mosaic.landmarks.items()))
        title = name.upper() + " CRATER"
    else:
        # If every cell crosses a contour, focus the first complete tile instead.
        size = mosaic.layout.crop_size
        if mosaic.transforms[0, 0] % 2:
            size = size[::-1]
        x, y = mosaic.origins[0, 0] + np.array(size) // 2
        lon, lat = np.degrees(np.array([x - 10670, 5335 - y]) / 3396.19)
        title, cell = "TERRAIN SAMPLE", 0
    x, y = cell_xy(cell)
    w, h = ATLAS.crop_size
    if mosaic.layout.adaptive and mosaic.split.flat[cell]:
        w, h = w // 2 - GAP // 2, h // 2 - GAP // 2
    closeup = canvas.crop((x, y, x + w, y + h))
    # Only the gutters are highlighted. The map pixels remain untouched.
    draw.rectangle((x - 3, y - 3, x + w + 2, y + h + 2), outline=ACCENT, width=3)
    caption = f"8 → 16    /    {len(fields) + len(contours)} TILES" if mosaic.layout.adaptive else "8 × 8   /   NATIVE CROPS"
    _draw_sidebar(canvas, texture, mosaic.image.size, source, fields, contours, frame,
                  title, lat, lon, closeup, f"CELL   {cell + 1:02d}   /   64", caption)
    return canvas


def _draw_sidebar(canvas, texture, map_size, source, fields, contours, frame,
                  title, lat, lon, closeup, cell_label, caption):
    """Draw the locator at UHD resolution; smaller outputs downsample only the sidebar."""
    draw = ImageDraw.Draw(canvas)
    canvas.paste(source.resize((672, 504), Image.Resampling.LANCZOS), (2910, 308))
    draw.text((3724, 261), f"FRAME   {frame:05d}", anchor="rt", font=_font(28, True), fill=WHITE)
    for points, colour in [(fields, WHITE), (contours, ACCENT)]:
        dots = np.unique(points * MAP_SIZE // map_size, axis=0)
        for x, y in dots + MAP_ORIGIN:
            draw.circle((int(x), int(y)), 6, fill=colour, outline="black", width=2)
    mx = MAP_ORIGIN[0] + round((lon + 180) * MAP_SIZE[0] / 360)
    my = MAP_ORIGIN[1] + round((90 - lat) * MAP_SIZE[1] / 180)
    draw.circle((mx, my), 20, outline="black", width=7)
    draw.circle((mx, my), 20, outline=WHITE, width=4)
    draw.text((2768, 1420), title, font=_font(36, True), fill=WHITE)
    canvas.paste(_globe(texture, lat, lon, radius=194), (2768, 1496))
    draw.text((3724, 1430), cell_label, anchor="rt", font=_font(29, True), fill=ACCENT)
    canvas.paste(closeup.resize((504, 378), Image.Resampling.LANCZOS), (3220, 1501))
    coords = f"{abs(lat):.2f}° {'N' if lat >= 0 else 'S'}     {abs(lon):.2f}° {'E' if lon >= 0 else 'W'}"
    draw.text((2768, 1905), coords, font=_font(26, True), fill=LABEL)
    draw.text((3724, 1910), caption, anchor="rt", font=_font(26, True), fill=LABEL)


def crop_manifest(mosaic: DetailMosaic, frame: int) -> dict:
    """Each entry is a native JPEG crop origin plus the D4 transform actually applied."""
    if mosaic.layout.adaptive:
        cells = []
        for row, col in np.ndindex(GRID, GRID):
            split = bool(mosaic.split[row, col])
            tiles = []
            for j, i in np.ndindex((2, 2) if split else (1, 1)):
                index = (2 * row + j, 2 * col + i)
                tiles.append([*mosaic.origins[index].tolist(), int(mosaic.transforms[index])])
            cells.append(tiles)
        return {
            "frame": frame, "map": VIKING_URL, "sha256": VIKING_SHA256,
            "origin": ORIGIN, "cell_size": ATLAS.crop_size, "child_size": ADAPTIVE.crop_size, "gap": GAP,
            "format": "64 cells in row order, each with 1 or 4 row-major [x,y,t] crops. Swap width and height "
                      "for odd t, mirror if t >= 4, rotate CCW (t % 4) * 90 degrees. Trim gap/2 at internal seams.",
            "cells": cells,
        }
    return {
        "frame": frame, "map": VIKING_URL, "sha256": VIKING_SHA256,
        "origin": ORIGIN, "cell_size": ATLAS.crop_size, "gap": GAP,
        "format": "row-major [x, y, t]; crop 320x240 (240x320 for odd t), flip horizontally if t >= 4, rotate CCW (t % 4) * 90 degrees",
        "crops": np.dstack((mosaic.origins, mosaic.transforms)).tolist(),
    }


def render_atlas(
    image: Image.Image, video: Path, output: Path, samples: Path, start: int, end: int, seek: int, crop: str,
    *, adaptive: bool = False,
) -> Path:
    mosaic = DetailMosaic(image, moving=True, layout=ADAPTIVE if adaptive else ATLAS)
    base = _dashboard(image)
    texture = np.asarray(image.resize((4096, 2048), Image.Resampling.LANCZOS))
    samples.mkdir(parents=True, exist_ok=True)
    sample = 944 if start <= 944 < end else start
    ious, counts, totals = [], [], []
    with video_pipes(video, output, seek, end - start, crop, size=UHD) as (frames, sink):
        for frame, source in enumerate(frames, start):
            panel, fields, contours = mosaic.compose(source, frame)
            canvas = _compose(base, texture, mosaic, panel, source, fields, contours, frame)
            if frame == sample:
                path = samples / f"frame_{frame:05d}.png"
                canvas.save(path)
                path.with_suffix(".json").write_text(json.dumps(crop_manifest(mosaic, frame)))
            target = np.asarray(source.convert("L").resize(panel.size, Image.Resampling.LANCZOS)) < 128
            dark = np.asarray(panel.convert("L")) < THRESHOLD
            union = np.count_nonzero(target | dark)
            ious.append(100 * np.count_nonzero(target & dark) / union if union else 100.0)
            counts.append(len(contours))
            totals.append(len(fields) + len(contours))
            sink.write(canvas.tobytes())
    summary = {
        "map": VIKING_URL, "source": str(video), "start_frame": start, "end_frame": end,
        "frames": len(ious), "output_size": UHD, "panel_size": [ATLAS.width * GRID, ATLAS.height * GRID],
        "grid": GRID, "gap": GAP,
        "cell_size": ATLAS.crop_size, "indexed_crops": mosaic.indexed_crops,
        "dark_iou_mean": float(np.mean(ious)), "dark_iou_min": min(ious), "binary_threshold": THRESHOLD,
        "edge_crops_mean": float(np.mean(counts)),
    }
    if adaptive:
        summary.update(child_size=ADAPTIVE.crop_size, crops_min=min(totals), crops_max=max(totals),
                       crops_mean=float(np.mean(totals)))
    else:
        summary["crops_per_frame"] = GRID**2
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Rendered {output}: {len(ious)} frames, mean dark IoU {np.mean(ious):.2f}%")
    return output
