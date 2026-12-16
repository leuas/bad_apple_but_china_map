"""Decoded silhouette and event-reuse metrics for V3-D and its ablations."""

from __future__ import annotations

import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .mars_quadtree import GAP, ORIGIN
from .sun_diagnostics import HEIGHT, PIXELS, WIDTH, _crops, _decode, _pipe, _ratio, _validate_video
from .sun_matcher import THRESHOLD
from .sun_visual_metrics import MANIFEST_METRICS, TARGET_THRESHOLD, _full_range, _largest_component, _read_frame

DEFAULT_EVENT = "20240510"
REFERENCE_WIDTH = 1024
CELL_W, CELL_H = 160, 80
WATCH_CELL = (4, 7)
REGIONS = ("figure", "background", "mixed")
TRANSITIONS = ("continuation", "replacement", "layout")


def _manifest(folder):
    path = folder / "frames.jsonl"
    frames = []
    with path.open() as lines:
        for line_number, line in enumerate(lines, 1):
            try:
                row = json.loads(line)
                frame = row.get("frame") if isinstance(row, dict) else None
                if type(frame) is not int or frame < 0 or (frames and frame != frames[-1][0] + 1):
                    raise ValueError("expected nonnegative, contiguous source frame numbers")
                crops = _crops(row.get("crops"))
                events = row.get("events", [DEFAULT_EVENT] * len(crops))
                widths = row.get("resolutions", [REFERENCE_WIDTH] * len(crops))
                if (not isinstance(events, list) or not isinstance(widths, list)
                        or len(events) != len(crops) or len(widths) != len(crops)):
                    raise ValueError("events and resolutions must be lists parallel to crops")
                tiles = {}
                camera = row.get("camera", [None]*len(crops))
                if len(camera) != len(crops):
                    raise ValueError("camera must be parallel to crops")
                for (box, (x, y, w, index, turn)), event, resolution, pose in zip(crops.items(), events, widths, camera):
                    if not isinstance(event, str) or not event:
                        raise ValueError("expected a nonempty event key")
                    if type(resolution) is not int or x + w > resolution or y + w * 3 // 4 > resolution:
                        raise ValueError("source crop outside its full disk")
                    if pose is not None:
                        # V5-B records base rectangles plus an exact inverse map.
                        # Use the actual optical center and scale for reuse metrics.
                        a,b,c,d,e,f = pose["affine"]
                        w = w/pose["zoom"]
                        u,v = (box[2]-box[0])/2,(box[3]-box[1])/2
                        x, y = u*a+v*b+c-w/2, u*d+v*e+f-.375*w
                        turn = (turn,pose["shot"])
                    tiles[box] = (event, resolution, x, y, w, turn, index)
                frames.append((frame, tiles, {key: row.get(key) for key in MANIFEST_METRICS}))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not frames:
        raise ValueError(f"{path}: empty manifest")
    return frames


def _target_pipe(video, start, end):
    filters = (f"trim=start_frame={start}:end_frame={end},"
               "scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2")
    return _pipe([
        "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-i", str(video),
        "-map", "0:v:0", "-vf", filters, "-pix_fmt", "rgb24", "-fps_mode", "passthrough",
        "-f", "rawvideo", "-",
    ], stdout=subprocess.PIPE)


def _source_cell(clip):
    _, resolution, x, y, w, _, _ = clip
    # Integer arithmetic keeps centers on exact half-open cell boundaries.
    height = w*.75 if isinstance(clip[-2],tuple) else w*3//4
    return (int((2*x + w) * REFERENCE_WIDTH // (2 * resolution * CELL_W)),
            int((2*y + height) * REFERENCE_WIDTH // (2 * resolution * CELL_H)))


def _interior(box, pad):
    l, t, r, b = box
    return np.s_[t+pad:max(t+pad, b-pad), l+pad:max(l+pad, r-pad)]


def _transition(old, new):
    if old is None:
        return 2
    if isinstance(new[-2], tuple):
        return 0 if old[:2]==new[:2] and old[-2]==new[-2] and new[-1]==old[-1]+1 else 1
    return 0 if old[:-1] == new[:-1] and new[-1] == old[-1] + 1 else 1


def _motion_report(totals):
    # Rows are destination tile classes; columns are transition classes.
    def describe(values):
        area, change = values.sum(axis=0).tolist()
        area = int(area)
        return dict(pixels=area, abs_y_change=change, mean_abs_y_change=_ratio(change, area),
                    by_transition={
                        key: dict(pixels=int(n), abs_y_change=d, mean_abs_y_change=_ratio(d, n),
                                  area_share=_ratio(n, area), change_share=_ratio(d, change))
                        for key, (n, d) in zip(TRANSITIONS, values.tolist())
                    })

    return dict(**describe(totals.sum(axis=0)), by_region={
        key: describe(values) for key, values in zip(REGIONS, totals)
    })


def _reuse_report(cells, total):
    area = sum(cells.values())
    ranked = sorted(cells.items(), key=lambda item: (-item[1], item[0]))
    shares = [mass / area for _, mass in ranked]
    watch = cells.get(WATCH_CELL, 0)
    return dict(
        pixel_frames=area, area_share=_ratio(area, total), occupied_cells=len(cells),
        top_cell_share=shares[0] if shares else None, top_10_cell_share=sum(shares[:10]) if shares else None,
        cell_hhi=sum(s*s for s in shares) if shares else None,
        x640_800_y560_640=dict(pixel_frames=watch, event_area_share=_ratio(watch, area),
                               overall_area_share=_ratio(watch, total)),
        cells=[dict(x=i*CELL_W, y=j*CELL_H, pixel_frames=mass, event_area_share=share)
               for ((i, j), mass), share in zip(ranked, shares)],
    )


def _heatmap(path, event, cells):
    size = 512
    image = Image.new("RGB", (size, size + 44), "#181818")
    draw = ImageDraw.Draw(image)
    peak = max(cells.values())
    for (i, j), mass in cells.items():
        strength = np.log1p(mass) / np.log1p(peak)
        l, t = i * CELL_W // 2, j * CELL_H // 2
        draw.rectangle((l, t+44, min(size, l+CELL_W//2)-1, min(size, t+CELL_H//2)+43),
                       fill=tuple(int(255 * strength**p) for p in (1, 2, 4)), outline="#303030")
    draw.rectangle((320, 324, 399, 363), outline="#66edff")
    draw.text((8, 5), event, fill="white")
    draw.text((8, 23), f"Source-center cells (log scale; peak {peak} destination pixel-frames)", fill="white")
    image.save(path)


def _visual_report(values, largest, gradient, neighbors):
    regions = {}
    for key, (pixels, errors, brightness) in zip(REGIONS, values[:3]):
        regions[key] = dict(pixels=pixels, errors=errors, error_rate=_ratio(errors, pixels),
                            mean_y=_ratio(brightness, pixels))
    pixels, errors, fg, bg, predicted_fg, intersection, edge_pixels, edge_errors = values[3:]
    figure, background = regions["figure"]["mean_y"], regions["background"]["mean_y"]
    return dict(
        by_region=regions, brightness_contrast_y=figure-background if figure is not None and background is not None else None,
        error_rate=_ratio(errors, pixels), figure_iou=_ratio(intersection, fg+predicted_fg-intersection),
        background_iou=_ratio(bg-predicted_fg+intersection, pixels-intersection),
        edge_error_rate=_ratio(edge_errors, edge_pixels), edge_pixels=edge_pixels, edge_errors=edge_errors,
        max_error_component_pixels=largest, mean_abs_gradient=_ratio(gradient, neighbors),
    )


class _Metrics:
    def __init__(self, pad, threshold):
        self.pad, self.threshold = pad, threshold
        self.previous = {}
        self.last = self.old_interior = None
        self.active = {}
        self.runs = Counter()
        self.motion = np.zeros((3, 3, 2), dtype=np.float64)
        self.parity = np.zeros((2, 2), dtype=np.float64)
        self.event_motion = defaultdict(lambda: np.zeros_like(self.motion))
        self.transitions = [0, 0, 0]
        self.cells = defaultdict(Counter)
        self.figure_cells = defaultdict(Counter)
        self.sizes = defaultdict(Counter)
        self.visual = np.zeros(17, dtype=np.float64)
        self.largest = self.gradient = self.neighbors = 0

    def step(self, frame, tiles, levels, target):
        predicted = levels >= self.threshold
        wrong = predicted != target
        interior = np.zeros_like(target)
        motion = np.zeros_like(self.motion)
        transitions = [0, 0, 0]
        cells = defaultdict(Counter)
        figure_cells = defaultdict(Counter)
        sizes = defaultdict(Counter)
        active = {}
        delta = np.abs(levels - self.last) if self.last is not None else None
        values = np.zeros_like(self.visual)
        gradient = neighbors = 0
        for box, clip in tiles.items():
            l, t, r, b = box
            event, _, _, _, w, _, _ = clip
            tile = target[t:b, l:r]
            region = 0 if tile.all() else (2 if tile.any() else 1)
            inside = _interior(box, self.pad)
            interior[inside] = True
            levels_tile = levels[inside]
            area = levels_tile.size
            values[3*region:3*region+3] += (area, np.count_nonzero(wrong[inside]),
                                              levels_tile.sum(dtype=np.float64))
            if area:
                cells[event][_source_cell(clip)] += area
            size = (r-l, b-t)
            stats = sizes[size]
            stats["tiles"] += 1
            stats["area"] += area
            if region == 0:
                stats["figure"] += area
                figure_cells[event][_source_cell(clip)] += area
                self.figure_cells[event][_source_cell(clip)] += area
                stats["scale_sum"] += area*(r-l)/w
                height = w*.75 if isinstance(clip[-2],tuple) else w*3//4
                if max((r-l)/w, (b-t)/height) > 1.25:
                    stats["zoomed"] += area
            if area:
                gradient += float(np.abs(np.diff(levels_tile, axis=0)).sum(dtype=np.float64))
                gradient += float(np.abs(np.diff(levels_tile, axis=1)).sum(dtype=np.float64))
                neighbors += 2 * area - sum(levels_tile.shape)
            category = _transition(self.previous.get(box), clip)
            if delta is not None:
                valid = self.old_interior[inside]
                change = (int(valid.sum()), float(delta[inside][valid].sum(dtype=np.float64)))
                motion[region, category] += change
                self.event_motion[event][region, category] += change
                transitions[category] += 1
            length = self.active.pop(box)[0] + 1 if category == 0 else 1
            active[box] = (length, area)
        self._finish_runs()
        self.previous, self.last, self.old_interior, self.active = tiles, levels, interior, active
        self.motion += motion
        self.parity[frame % 2] += motion.sum(axis=(0, 1))
        self.transitions = [a+b for a, b in zip(self.transitions, transitions)]
        for key, counts in cells.items():
            self.cells[key].update(counts)
        for key, counts in sizes.items():
            self.sizes[key].update(counts)

        mask = Image.fromarray(target.astype(np.uint8))
        edge = (np.asarray(mask.filter(ImageFilter.MaxFilter(7)))
                != np.asarray(mask.filter(ImageFilter.MinFilter(7)))) & interior
        errors = wrong & interior
        largest = _largest_component(errors)
        pixels = int(interior.sum())
        fg = int(np.count_nonzero(target & interior))
        values[9:] = (pixels, errors.sum(), fg, pixels-fg, np.count_nonzero(predicted & interior),
                      np.count_nonzero(predicted & target & interior), edge.sum(), np.count_nonzero(errors & edge))
        self.visual += values
        self.largest = max(self.largest, largest)
        self.gradient += gradient
        self.neighbors += neighbors
        return dict(
            frame=frame, decoded=self._visual(values, largest, gradient, neighbors),
            temporal=self._temporal(motion, transitions) if delta is not None else None,
            source_reuse={key: _reuse_report(counts, pixels) for key, counts in sorted(cells.items())},
            figure_reuse={key: _reuse_report(counts, int(values[0])) for key, counts in figure_cells.items()},
            tile_sizes=self._tile_sizes(sizes),
        )

    @staticmethod
    def _visual(values, largest, gradient, neighbors):
        return _visual_report([*[(int(n), int(e), float(y)) for n, e, y in values[:9].reshape(3, 3)],
                               *map(int, values[9:])], largest, gradient, neighbors)

    @staticmethod
    def _tile_sizes(sizes):
        total = sum((counts for counts in sizes.values()), Counter())

        def row(counts):
            return dict(tiles=counts["tiles"], pixel_frames=counts["area"],
                        area_share=_ratio(counts["area"], total["area"]),
                        pure_figure_pixel_frames=counts["figure"],
                        mean_figure_scale=_ratio(counts["scale_sum"], counts["figure"]),
                        pure_figure_zoom_gt_1_25_pixel_frames=counts["zoomed"],
                        pure_figure_zoom_gt_1_25_share=_ratio(counts["zoomed"], counts["figure"]))

        return dict(**row(total), by_size={f"{w}x{h}": row(counts)
                                          for (w, h), counts in sorted(sizes.items())})

    @staticmethod
    def _temporal(motion, transitions):
        report = _motion_report(motion)
        continuing, replaced, layout = transitions
        return dict(**report, common_boxes=continuing+replaced, replacements=replaced, layout_boxes=layout,
                    switch_rate=_ratio(replaced, continuing+replaced),
                    grid_change_rate=report["by_transition"]["layout"]["area_share"])

    def _finish_runs(self):
        for length, area in self.active.values():
            self.runs[length] += area

    def report(self):
        self._finish_runs()
        even, odd = [_ratio(change, area) for area, change in self.parity.tolist()]
        temporal = self._temporal(self.motion, self.transitions)
        run_area = sum(self.runs.values())
        temporal.update(
            even_mean_abs_y_change=even, odd_mean_abs_y_change=odd,
            even_odd_motion_ratio=_ratio(even, odd) if even is not None else None,
            area_weighted_runs=dict(mean_frames=_ratio(sum(n*a for n, a in self.runs.items()), run_area),
                                    area_share_by_length={
                                        str(n): _ratio(a, run_area) for n, a in sorted(self.runs.items())
                                    }),
            by_current_event={event: _motion_report(values) for event, values in sorted(self.event_motion.items())},
        )
        return dict(
            temporal=temporal, decoded=self._visual(self.visual, self.largest, self.gradient, self.neighbors),
            tile_sizes=self._tile_sizes(self.sizes),
            figure_reuse={event: _reuse_report(cells, int(self.visual[0]))
                          for event, cells in sorted(self.figure_cells.items())},
            source_reuse={event: _reuse_report(cells, int(self.visual[9]))
                          for event, cells in sorted(self.cells.items())},
        )


def evaluate(video: Path, movie: Path, folder: Path, *, report_dir: Path | None = None) -> dict:
    """Write ``visual.json`` and per-event PNG heatmaps, leaving inputs untouched."""
    frames = _manifest(folder)
    start, end = frames[0][0], frames[-1][0] + 1
    summary_path = folder / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    if not isinstance(summary, dict):
        raise ValueError(f"{summary_path}: expected a JSON object")
    if summary.get("origin", list(ORIGIN)) != list(ORIGIN):
        raise ValueError(f"{summary_path}: unexpected mosaic panel origin")
    gap, threshold = summary.get("gap", GAP), summary.get("threshold", THRESHOLD)
    if type(gap) is not int or gap < 0 or type(threshold) not in (int, float) or not 0 <= threshold <= 255:
        raise ValueError(f"{summary_path}: invalid gap or threshold")
    _validate_video(movie)
    full_range = _full_range(movie)
    metrics = _Metrics(gap // 2, threshold)
    rows = []
    with _target_pipe(video, start, end) as originals, _decode(movie) as decoded:
        for frame, tiles, original_metrics in frames:
            rgb = _read_frame(originals, 640 * 480 * 3, video, frame)
            gray = Image.frombytes("RGB", (640, 480), rgb).convert("L")
            target = np.asarray(gray.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)) < TARGET_THRESHOLD
            y = np.frombuffer(_read_frame(decoded, PIXELS, movie, frame), dtype=np.uint8).reshape(HEIGHT, WIDTH)
            levels = y.astype(np.float32)
            if not full_range:
                levels = np.clip((levels - 16) * (255 / 219), 0, 255)
            row = metrics.step(frame, tiles, levels, target)
            row["manifest"] = original_metrics
            rows.append(row)
        if decoded.read(1) or originals.read(1):
            raise ValueError("decoded frame count exceeds manifest interval")

    report = dict(
        **metrics.report(), interval=[start, end], frames=rows,
        frame_944=rows[944-start] if start <= 944 < end else None,
        manifest_means={key: mean(values) if (values := [row["manifest"][key] for row in rows
                                                        if row["manifest"][key] is not None]) else None
                        for key in MANIFEST_METRICS},
        definitions=dict(
            target="Always V3-D inverted: original Y < 128 is figure. Pure figure/background tiles "
                   "contain only that target class over their full box; mixed tiles contain both.",
            decoded=f"Y scaled to 0–255 ({'full' if full_range else 'limited or untagged'} input). "
                    f"Bright means Y >= {threshold}. Exclude {gap//2} pixels from each tile edge. "
                    "Contrast is pure figure mean Y minus pure background mean Y. IoUs pool "
                    "intersection and union pixels. Edge error uses the 7×7 target boundary band. "
                    "Sharpness averages absolute differences over adjacent interior pixels within "
                    "tiles. Largest error is a 4-connected component within one frame.",
            temporal="Compare the same screen pixels, excluding both frames' gutters. Classify "
                     "by current tile region and event. New box = layout; same box, event, resolution, "
                     "source rectangle and turn with index +1 = continuation; other same box = replacement. "
                     "Switch rate is replaced/common boxes; grid rate is layout/intersection area. "
                     "Parity pools by destination source frame number. No first-frame transition.",
            runs="Maximal continuations within the interval; weight each run once by its interior "
                 "destination pixel area, not by area × duration.",
            reuse="Count displayed interior destination pixel-frames by event and crop center. "
                  "Normalize both source coordinates to a 1024-wide disk, then bin into half-open "
                  "160×80 cells from (0,0). Concentration uses within-event shares (HHI sums their "
                  "squares). Heatmaps show log cell mass, independently scaled per event.",
            zoom="Pure figure area on tiles with max(horizontal, vertical) destination/source "
                 "scale strictly above 1.25. Scale uses full destination size and actual source pixels; "
                 "reported area excludes gutters. Size keys are full destination widths × heights.",
            manifest="Pre-encode metrics as recorded by renderer. D figure IoU is light_iou.",
        ),
    )
    if isinstance(next(iter(frames[0][1].values()))[-2], tuple):
        report["definitions"]["temporal"] = (
            "Continuation requires identical box, shot ID, event, resolution and D4 with index +1. "
            "Includes real solar evolution AND camera movement. See attribution.json for counterfactuals.")
    out = folder if report_dir is None else report_dir
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temporary:
        staging = Path(temporary)
        for i, (event, reuse) in enumerate(report["source_reuse"].items()):
            if reuse["pixel_frames"]:
                name = f"event_heatmap_{i:03}.png"
                _heatmap(staging / name, event, metrics.cells[event])
                reuse["heatmap"] = name
            else:
                reuse["heatmap"] = None
        (staging / "visual.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for path in staging.iterdir():
            if path.name != "visual.json":
                path.replace(out / path.name)
        (staging / "visual.json").replace(out / "visual.json")
    return report
