"""Compare decoded Sun mosaics over source frames 900–1049.

Each transition classifies every destination pixel by its destination box:
green (continuation) requires the exact same box, source x/y/width/turn and
index +1; red (replacement) is any other common box; blue (grid_change)
is a new box, even if its crop was inherited. Seams count as pixels of their
manifest boxes. Frame 900 has no transition and is shown in grayscale.

Runs count consecutive frames of the same box and advancing clip, one sample
per run (including interval endpoints). Run fractions count runs, not pixels.
Area and luma-change shares pool pixel counts and absolute decoded Y deltas
respectively over all 149 transitions. Switch rate is replacements / common
boxes, pooled by count; grid change rate is the blue area fraction. Even/odd
motion divides mean absolute luma delta for transitions ending on even source
frames by that for odd source frames. Undefined ratios are JSON null.
Enlargement is the largest destination/source linear scale on either axis,
before display seams. Source summaries are preserved under ``summary``; their
``fps`` is render throughput, not diagnostic playback rate.
"""

from __future__ import annotations

import json
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from .mars_quadtree import ORIGIN, SIZE
from .render import FPS, _font

START, END = 900, 1050
WIDTH, HEIGHT = SIZE
PIXELS = WIDTH * HEIGHT
CLASSES = ("continuation", "replacement", "grid_change")
COLORS = np.array([(101, 255, 130), (255, 105, 98), (105, 172, 255)], dtype=np.uint16)
LABELS = ("V2 baseline", "A  Fixed grid", "B  Stable adaptive")
Box = tuple[int, int, int, int]
Clip = tuple[int, int, int, int, int]
Crops = dict[Box, Clip]


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _crops(rows) -> Crops:
    if not isinstance(rows, list):
        raise ValueError("crops must be a list")
    result = {}
    covered = np.zeros((HEIGHT, WIDTH), dtype=bool)
    for row in rows:
        if not isinstance(row, list) or len(row) != 9 or any(type(v) is not int for v in row):
            raise ValueError("expected nine integers per crop")
        l, t, r, b, x, y, width, index, turn = row
        if not (0 <= l < r <= WIDTH and 0 <= t < b <= HEIGHT):
            raise ValueError("box outside panel or empty")
        if min(x, y, index) < 0 or width < 2 or turn not in (0, 2, 4, 6):
            raise ValueError("invalid source crop")
        region = covered[t:b, l:r]
        if region.any():
            raise ValueError("overlapping boxes")
        region[:] = True
        result[l, t, r, b] = (x, y, width, index, turn)
    if not covered.all():
        raise ValueError("boxes do not cover the panel")
    return result


def _load(folder):
    path = folder / "summary.json"
    summary = json.loads(path.read_text())
    if not isinstance(summary, dict):
        raise ValueError(f"{path}: expected a JSON object")
    for key, expected in dict(frames=END - START, start_frame=START,
                              end_exclusive=END, origin=list(ORIGIN)).items():
        if key in summary and summary[key] != expected:
            raise ValueError(f"{path}: expected {key}={expected}")
    manifest = folder / "frames.jsonl"
    crops = []
    with manifest.open() as lines:
        for line_number, line in enumerate(lines, 1):
            frame = START + line_number - 1
            try:
                row = json.loads(line)
                if frame >= END or not isinstance(row, dict) or row.get("frame") != frame:
                    raise ValueError(f"expected source frame {frame} within [{START}, {END})")
                crops.append(_crops(row.get("crops")))
            except ValueError as exc:
                raise ValueError(f"{manifest}:{line_number}: {exc}") from exc
    if len(crops) != END - START:
        raise ValueError(f"{manifest}: expected {END - START} frames, got {len(crops)}")
    return summary, crops


def _validate_video(path):
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate", "-of", "json", str(path),
    ]))["streams"]
    x, y = ORIGIN
    if (not streams or streams[0]["codec_name"] != "h264"
            or streams[0]["avg_frame_rate"] != f"{FPS}/1"
            or streams[0]["width"] < x + WIDTH or streams[0]["height"] < y + HEIGHT):
        raise ValueError(f"{path}: expected a 30 fps H.264 stream containing the mosaic panel")


@contextmanager
def _pipe(command, **kwargs):
    with subprocess.Popen(command, **kwargs) as process:
        stream = process.stdout if process.stdout is not None else process.stdin
        try:
            with stream:
                yield stream
        except BaseException:
            if process.poll() is None:
                process.kill()
            raise
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)


def _decode(path):
    x, y = ORIGIN
    return _pipe([
        "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-noautorotate", "-i", str(path),
        "-map", "0:v:0", "-vf", f"crop={WIDTH}:{HEIGHT}:{x}:{y}:exact=1,extractplanes=y",
        "-pix_fmt", "gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-",
    ], stdout=subprocess.PIPE)


def _transition(previous: Crops, current: Crops, delta):
    mask = np.empty((HEIGHT, WIDTH), dtype=np.uint8)
    classes = {}
    areas, motion, counts = [0] * 3, [0] * 3, [0] * 3
    for (l, t, r, b), (x, y, width, index, turn) in current.items():
        box = l, t, r, b
        old = previous.get(box)
        category = 2 if old is None else int(old != (x, y, width, index - 1, turn))
        counts[category] += 1
        areas[category] += (r - l) * (b - t)
        region = np.s_[t:b, l:r]
        motion[category] += int(delta[region].sum())
        mask[region] = category
        classes[box] = category
    return classes, mask, areas, motion, counts


def _shares(values):
    return dict(zip(CLASSES, (_ratio(v, sum(values)) for v in values)))


class _Metrics:
    def __init__(self):
        self.previous = {}
        self.last = None
        self.active = {}
        self.runs = []
        self.max_enlargement = 0
        self.areas = [0] * 3
        self.motion = [0] * 3
        self.common = self.replacements = 0
        self.parity = [[], []]

    def step(self, frame, crops, y):
        self.max_enlargement = max(self.max_enlargement, max(
            max((r - l) / width, (b - t) / (width * 3 // 4))
            for (l, t, r, b), (_, _, width, _, _) in crops.items()
        ))
        row = dict(frame=frame, boxes=len(crops), area_fractions=None, abs_luma_change=None,
                   luma_change_shares=None, common_boxes=None, replacements=None,
                   switch_rate=None, grid_change_rate=None)
        mask = None
        if self.last is not None:
            delta = np.abs(y.astype(np.int16) - self.last)
            classes, mask, areas, motion, counts = _transition(self.previous, crops, delta)
            active = {}
            for box, category in classes.items():
                active[box] = self.active.pop(box) + 1 if category == 0 else 1
            self.runs.extend(self.active.values())
            self.active = active
            common, replacements = counts[0] + counts[1], counts[1]
            self.areas = [a + b for a, b in zip(self.areas, areas)]
            self.motion = [a + b for a, b in zip(self.motion, motion)]
            self.common += common
            self.replacements += replacements
            self.parity[frame % 2].append(sum(motion) / PIXELS)
            row.update(area_fractions=_shares(areas), abs_luma_change=dict(zip(CLASSES, motion)),
                       luma_change_shares=_shares(motion), common_boxes=common, replacements=replacements,
                       switch_rate=_ratio(replacements, common), grid_change_rate=areas[2] / PIXELS)
        else:
            self.active = dict.fromkeys(crops, 1)
        self.previous, self.last = crops, y
        return row, mask

    def aggregate(self, summary):
        runs = self.runs + list(self.active.values())
        return dict(
            summary=summary,
            runs=dict(count=len(runs), mean=mean(runs), median=median(runs),
                      fraction_gt_15=mean(n > 15 for n in runs),
                      fraction_gt_30=mean(n > 30 for n in runs),
                      fraction_le_3=mean(n <= 3 for n in runs),
                      uninterrupted_150=runs.count(150)),
            area_fractions=_shares(self.areas), luma_change_shares=_shares(self.motion),
            even_odd_motion_ratio=_ratio(mean(self.parity[0]), mean(self.parity[1]))
            if all(self.parity) else None,
            switch_rate=_ratio(self.replacements, self.common),
            grid_change_rate=_shares(self.areas)["grid_change"],
            max_enlargement=self.max_enlargement,
        )


PANEL_W, PANEL_H, HEADER, GAP = 624, 468, 230, 12
CANVAS = 1920, 1080


def _canvas(labels=LABELS):
    canvas = Image.new("RGB", CANVAS, "#0d0d0d")
    draw = ImageDraw.Draw(canvas)
    draw.text((40, 47), "MOTION SOURCES    /    AIA 171 Å", font=_font(32, True), fill="white")
    for i, label in enumerate(labels, 1):
        draw.text((i * GAP + (i - 1) * PANEL_W + PANEL_W//2, 160), label,
                  font=_font(28, True), fill="white", anchor="mt")
    for x, label, color in zip((40, 400, 760), ("Continuation", "Replacement", "Split / merge"), COLORS):
        draw.text((x, 760), label, font=_font(23, True),
                  fill=tuple(map(int, color)))
    draw.text((40, 846), "Share of absolute frame-to-frame luma change in each region type",
              font=_font(21), fill="white")
    return canvas


def analyze(directory: Path, baseline: Path | None = None, *, modes=None, labels=LABELS):
    """Write motion_sources.mp4, metrics.json and per-frame metrics_frames.jsonl.

    Return the aggregate dictionary. Each per-frame line has a source frame
    number and one row per mode. Outputs replace earlier diagnostics only after
    successful decoding and encoding. Custom modes supply three ordered
    (video, manifest directory) pairs via a mapping, with matching labels.
    """
    if modes is None:
        modes = {
            "v2": (baseline / "sun_video_900_1050.mp4", baseline),
            "fixed_grid": (directory / "fixed_grid_900_1050.mp4", directory / "fixed_grid"),
            "stable_adaptive": (directory / "stable_adaptive_900_1050.mp4", directory / "stable_adaptive"),
        }
    if len(modes) != 3 or len(labels) != 3:
        raise ValueError("motion diagnostics require three modes and labels")
    inputs = {}
    for key, (path, folder) in modes.items():
        inputs[key] = _load(folder)
        _validate_video(path)
    stats = {key: _Metrics() for key in modes}
    template = _canvas(labels)
    frame_font = _font(24, True)
    with TemporaryDirectory(dir=directory) as temporary:
        staging = Path(temporary)
        video = staging / "motion_sources.mp4"
        with ExitStack() as stack:
            sources = {key: stack.enter_context(_decode(path)) for key, (path, _) in modes.items()}
            sink = stack.enter_context(_pipe([
                "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{CANVAS[0]}x{CANVAS[1]}", "-r", str(FPS), "-i", "-", "-an",
                "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(video),
            ], stdin=subprocess.PIPE))
            frames = stack.enter_context((staging / "metrics_frames.jsonl").open("w"))
            for frame in range(START, END):
                canvas = template.copy()
                draw = ImageDraw.Draw(canvas)
                draw.text((CANVAS[0] - 40, 54), f"Frame {frame}", anchor="rt", fill="white", font=frame_font)
                rows = {}
                for i, (key, source) in enumerate(sources.items()):
                    data = source.read(PIXELS)
                    if len(data) != PIXELS:
                        raise ValueError(f"{modes[key][0]}: incomplete decoded frame {frame}")
                    y = np.frombuffer(data, dtype=np.uint8).reshape(HEIGHT, WIDTH)
                    rows[key], mask = stats[key].step(frame, inputs[key][1][frame - START], y)
                    if mask is None:
                        panel = Image.fromarray(y)
                    else:
                        # Keep the decoded texture visible, even in dark tiles.
                        level = 48 + y.astype(np.uint16) * 207 // 255
                        panel = Image.fromarray((COLORS[mask] * level[..., None] // 255).astype(np.uint8))
                    canvas.paste(panel.resize((PANEL_W, PANEL_H), Image.Resampling.BOX),
                                 (GAP + i * (PANEL_W + GAP), HEADER))
                    shares = rows[key]["luma_change_shares"]
                    if shares and shares["continuation"] is not None:
                        left = GAP + i * (PANEL_W + GAP)
                        for j, (name, color) in enumerate(zip(CLASSES, COLORS)):
                            draw.text((left+65+j*178, 922), f"{shares[name]:.1%}",
                                      font=frame_font, fill=tuple(map(int, color)))
                sink.write(canvas.tobytes())
                frames.write(json.dumps(dict(frame=frame, **rows), allow_nan=False) + "\n")
            for key, source in sources.items():
                if source.read(1):
                    raise ValueError(f"{modes[key][0]}: more than {END - START} decoded frames")
        metrics = {key: stat.aggregate(inputs[key][0]) for key, stat in stats.items()}
        (staging / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        for name in ("motion_sources.mp4", "metrics_frames.jsonl", "metrics.json"):
            (staging / name).replace(directory / name)
    return metrics
