"""Review V4-C against V3-D, E4, and the original Bad Apple!! frames."""

from __future__ import annotations

import json
import math
import subprocess
import textwrap
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from .render import FPS, _font
from .sun_compare import BACKGROUND, CROP, INK, POSITIONS, _encode
from .sun_diagnostics import END, HEIGHT, START, WIDTH, _pipe

D_ROOT = Path("output/sun_v3_cd")
CANVAS = (1920, 1080)
PANEL = (640, 480)
SAMPLES = (900, 944, 974, 1010, 1049)
LABELS = ("D  /  V3 golden silhouette", "E4  /  V3-E",
          "V4-C  /  Solar flow", "Original  /  Bad Apple!!")
CLOCK = f"settb=1/{FPS},setpts=N"
SCALE = "scale=640:480:flags=lanczos"
TRIM = f"trim=start_frame={START}:end_frame={END},{CLOCK}"
FIT = (f"{SCALE}:force_original_aspect_ratio=decrease:reset_sar=1,"
       "pad=640:480:(ow-iw)/2:(oh-ih)/2")
TARGET, SOLAR = "#6deaff", "#ffdb7a"
AGREE, OPPOSE = "#92fb98", "#ff97c9"
CUT, GRID = "#ff624d", "#829dff"


def _streams(path):
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames",
        "-of", "json", str(path),
    ]))["streams"]


def _check_video(path, size=None):
    streams = _streams(path)
    video = next((s for s in streams if s["codec_type"] == "video"), {})
    if video.get("avg_frame_rate") != f"{FPS}/1":
        raise ValueError(f"{path}: expected {FPS} fps")
    if size is not None and (
        (video.get("width"), video.get("height")) != size
        or video.get("codec_name") != "h264"
        or video.get("nb_frames") != str(END - START)
        or next((s["codec_name"] for s in streams if s["codec_type"] == "audio"), None) != "aac"
    ):
        raise ValueError(f"{path}: expected {size}, {END - START} H.264 frames and AAC audio")


def _load_manifest(path):
    frames = []
    with path.open(encoding="utf-8") as lines:
        for line_number, line in enumerate(lines, 1):
            number = START + line_number - 1
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or number >= END or row.get("frame") != number:
                    raise ValueError(f"expected frame {number} in [{START}, {END})")
                crops, events, flow = (row.get(key) for key in ("crops", "events", "flow"))
                if not all(isinstance(value, list) for value in (crops, events, flow)):
                    raise ValueError("expected crops, events and flow lists")
                if len(crops) != len(flow) or not all(isinstance(e, str) for e in events):
                    raise ValueError("expected one flow per crop and string events")
                tiles = {}
                if events and len(events) != len(crops):
                    raise ValueError("expected one event per crop")
                continuing = row.get("flow_continues", [True]*len(crops))
                for crop, vector, event, held in zip(crops, flow, events or [""] * len(crops), continuing, strict=True):
                    if (not isinstance(crop, list) or len(crop) != 9
                            or any(type(n) is not int for n in crop)):
                        raise ValueError("expected nine integers per crop")
                    l, t, r, b, *clip = crop
                    box = l, t, r, b
                    if not (0 <= l < r <= WIDTH and 0 <= t < b <= HEIGHT) or box in tiles:
                        raise ValueError("invalid or duplicate mosaic box")
                    if (not isinstance(vector, list) or len(vector) != 6
                            or any(type(n) not in (int, float) or not math.isfinite(n) for n in vector)
                            or not all(0 <= vector[i] <= 1 for i in (2, 5))):
                        raise ValueError("expected six finite flow values with confidences in [0,1]")
                    tiles[box] = (tuple(clip) + (event,), vector if held else vector[:3]+[0,0,0])
                frames.append((tiles, sorted(set(events))))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if len(frames) != END - START:
        raise ValueError(f"{path}: expected {END - START} frames, got {len(frames)}")
    return frames


def _comparison_template(mode):
    image = Image.new(mode, CANVAS, BACKGROUND if mode == "RGB" else (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    font = _font(24, True)
    for (x, y), label in zip(POSITIONS, LABELS):
        draw.text((x, y - 32), label, font=font, fill=INK, anchor="lt")
    return image


def _comparison(video, clips, staging):
    label_file = staging / "labels.png"
    _comparison_template("RGBA").save(label_file)
    filters = [
        f"[{i}:v]{CROP},{CLOCK},{SCALE},setsar=1[p{i}]" for i in range(3)
    ] + [
        f"[3:v]{TRIM},{FIT},format=yuv420p[p3]",
        "[p0][p1][p2][p3]xstack=inputs=4:shortest=1:"
        f"layout={'|'.join(f'{x}_{y}' for x, y in POSITIONS)}:fill={BACKGROUND},"
        f"pad=1920:1080:0:0:color={BACKGROUND}[wall]",
        "[wall][4:v]overlay=format=yuv420[picture]",
    ]
    _encode(staging / "comparison.mp4", (*clips, video, label_file), ";".join(filters), 2)


def _still(number, original, folders, staging):
    canvas = _comparison_template("RGB")
    name = f"main_{number:05d}.png"
    for folder, pos in zip(folders, POSITIONS):
        with Image.open(folder / name) as image:
            if image.size != (WIDTH, HEIGHT):
                raise ValueError(f"{folder / name}: expected a {WIDTH}x{HEIGHT} main image")
            canvas.paste(image.convert("RGB").resize(PANEL, Image.Resampling.LANCZOS), pos)
    canvas.paste(original, POSITIONS[3])
    canvas.save(staging / f"comparison_{number:05d}.png")


def _decode(path, filter_chain):
    return _pipe([
        "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-i", str(path),
        "-map", "0:v:0", "-vf", filter_chain, "-pix_fmt", "rgb24",
        "-fps_mode", "passthrough", "-f", "rawvideo", "-",
    ], stdout=subprocess.PIPE)


def _panel(source, path, frame, dimensions=PANEL):
    size = math.prod(dimensions) * 3
    data = source.read(size)
    if len(data) != size:
        raise ValueError(f"{path}: missing or incomplete decoded frame {frame}")
    return Image.frombytes("RGB", dimensions, data)


def _unit(x, y, confidence):
    speed = math.hypot(x, y)
    return (x / speed, y / speed) if confidence >= .1 and speed >= .05 else None


def _transition(box, clip, following):
    """Classify outgoing transitions in current-box coordinates."""
    if following is None:
        return None
    if box not in following:
        return GRID
    x, y, width, index, turn, *event = clip
    return CUT if following[box][0] != (x, y, width, index + 1, turn, *event) else None


def _arrow(draw, center, direction, length, color):
    x, y = center
    dx, dy = direction
    end = (x + dx * length, y + dy * length)
    head = min(8, length * .55)
    points = [end, (end[0] - head * (dx + .55 * dy), end[1] - head * (dy - .55 * dx)),
              (end[0] - head * (dx - .55 * dy), end[1] - head * (dy + .55 * dx))]
    draw.line((center, end), fill="black", width=6)
    draw.line((center, end), fill=color, width=3)
    draw.polygon(points, fill=color, outline="black")


def _diagnostic_template():
    canvas = Image.new("RGB", CANVAS, BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((80, 74), "V4-C  /  FLOW DIAGNOSTIC", font=_font(40, True), fill=INK)
    for x, label in ((280, "Original  /  Contour in mosaic coordinates"),
                     (1000, "V4-C  /  Measured solar direction")):
        draw.text((x, 201), label, font=_font(30, True), fill=INK)
    for x, y, label, color in (
        (280, 799, "Cyan: valid original contour direction", TARGET),
        (280, 840, "Arrows show direction, not speed", INK),
        (280, 881, "Min. confidence 0.10; min. speed 0.05 px/frame", INK),
        (1000, 799, "Gold: solar only, or within 90° of contour", SOLAR),
        (1000, 840, "Green: within 45° of contour", AGREE),
        (1000, 881, "Pink: more than 90° from contour", OPPOSE),
        (1000, 922, "Red box: clip cut", CUT),
        (1270, 922, "Blue box: grid split / merge", GRID),
    ):
        draw.text((x, y), label, font=_font(24), fill=color)
    return canvas


def _diagnostic_frame(template, number, original, solar, current, following, font):
    canvas = template.copy()
    ox, sx, y = 280, 1000, 255
    canvas.paste(original, (ox, y))
    canvas.paste(solar, (sx, y))
    draw = ImageDraw.Draw(canvas)
    tiles, events = current
    counts = {CUT: 0, GRID: 0}
    paired = target_count = solar_count = 0
    for (l, t, r, b), (clip, flow) in tiles.items():
        cx, cy = (l + r) / 4, y + (t + b) / 4
        box_color = _transition((l, t, r, b), clip, following)
        if box_color is not None:
            draw.rectangle((sx + l / 2, y + t / 2, sx + r / 2 - 1, y + b / 2 - 1),
                           outline=box_color, width=3)
            counts[box_color] += 1
        if following is None:
            continue
        target, actual = _unit(*flow[:3]), _unit(*flow[3:])
        length = min(30, (r - l) / 4, (b - t) / 4)
        if target is not None:
            _arrow(draw, (ox + cx, cy), target, length, TARGET)
            target_count += 1
        if actual is not None and box_color is None:
            color = SOLAR
            if target is not None:
                paired += 1
                dot = sum(a * b for a, b in zip(target, actual))
                color = AGREE if dot >= math.sqrt(.5) else OPPOSE if dot < 0 else SOLAR
            _arrow(draw, (sx + cx, cy), actual, length, color)
            solar_count += 1
    title = (f"Frames {number} → {number + 1}" if following is not None
             else f"Frame {number}  /  No next frame in review")
    draw.text((1840, 83), title, anchor="ra", font=font, fill=INK)
    if following is not None:
        draw.text((280, 749), f"{target_count} contour  /  {solar_count} solar  /  {paired} paired",
                  font=font, fill=INK)
        draw.text((1000, 749), f"{counts[CUT]} cuts  /  {counts[GRID]} outgoing grid boxes",
                  font=font, fill=INK)
    event_text = textwrap.shorten(" | ".join(events) or "none", width=117, placeholder=" ...")
    draw.text((280, 998), f"Manifest events: {event_text}", font=font, fill=INK)
    return canvas


def _diagnostic(video, clip, folders, manifest, staging):
    template = _diagnostic_template()
    font = _font(24, True)
    output = staging / "flow_diagnostic.mp4"
    command = [
        "ffmpeg", "-v", "error", "-xerror", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", "1920x1080", "-r", str(FPS), "-i", "-", "-i", str(clip),
        "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-c:v", "libx264",
        "-crf", "16", "-pix_fmt", "yuv420p", "-t", str((END - START) / FPS),
        "-movflags", "+faststart", str(output),
    ]
    # The fit view preserves the original aspect ratio for the stills. The
    # diagnostic view uses the mosaic's coordinate system, like the flow.
    original_views = (f"{TRIM},split[fit][grid];[fit]{FIT}[still];"
                      f"[grid]{SCALE},setsar=1[aligned];[still][aligned]hstack")
    w, h = PANEL
    with (_decode(video, original_views) as source,
          _decode(clip, f"{CROP},{SCALE}") as mosaic,
          _pipe(command, stdin=subprocess.PIPE) as sink):
        for i, (number, current) in enumerate(zip(range(START, END), manifest)):
            views = _panel(source, video, number, (2 * w, h))
            solar = _panel(mosaic, clip, number)
            if number in SAMPLES:
                _still(number, views.crop((0, 0, w, h)), folders, staging)
            following = manifest[i + 1][0] if number + 1 < END else None
            aligned = views.crop((w, 0, 2 * w, h))
            picture = _diagnostic_frame(template, number, aligned, solar, current, following, font)
            sink.write(picture.tobytes())
        if source.read(1) or mosaic.read(1):
            raise ValueError("Expected exactly 150 decoded frames per trimmed stream")


def compare(video: Path, e: Path, v: Path) -> None:
    """Export the V4 review videos and stills without modifying source media.

    D is read from ``output/sun_v3_cd`` relative to the current directory.
    Comparison and flow review use C's synced AAC; each main export retains
    its own AAC. The full original is indexed by decoded frame number.
    """
    clips = D_ROOT / "v3_d_golden_silhouette_900_1050.mp4", e / "e4.mp4", v / "c.mp4"
    folders = D_ROOT / "d", e / "e4", v / "c"
    # Input is indexed by frame, not resampled by container average frame rate.
    for clip in clips:
        _check_video(clip, CANVAS)
    manifest = _load_manifest(folders[2] / "frames.jsonl")
    with TemporaryDirectory(dir=e) as e_temp, TemporaryDirectory(dir=v) as v_temp:
        e_stage, stage = Path(e_temp), Path(v_temp)
        _comparison(video, clips, stage)
        _diagnostic(video, clips[2], folders, manifest, stage)
        e_main, c_main = e_stage / "e4_main.mp4", stage / "c_main.mp4"
        for clip, main in zip(clips[1:], (e_main, c_main)):
            _encode(main, [clip], f"[0:v]{CROP},{CLOCK},setsar=1[picture]", 0)
            _check_video(main, (WIDTH, HEIGHT))
        for name in ("comparison.mp4", "flow_diagnostic.mp4"):
            _check_video(stage / name, CANVAS)
        for name in ("comparison.mp4", "flow_diagnostic.mp4", c_main.name,
                     *(f"comparison_{number:05d}.png" for number in SAMPLES)):
            (stage / name).replace(v / name)
        e_main.replace(e / e_main.name)
