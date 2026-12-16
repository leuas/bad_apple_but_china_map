"""Decoded visual and source-reuse metrics for the five Sun previews."""

from __future__ import annotations

import json
import resource
import subprocess
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from .mars_quadtree import GAP
from .sun_catalog import WIDTH as SOURCE_SIZE
from .sun_diagnostics import (
    END, HEIGHT, PIXELS, START, WIDTH, _decode, _load, _Metrics, _pipe, _ratio,
    _validate_video,
)
from .sun_matcher import THRESHOLD

MODES = ("v2", "a", "b", "c", "d")
V3 = Path("output/sun_v3")
TARGET_THRESHOLD = 128
TILE_CLASSES = ("pure_bright", "pure_dark", "mixed")
MANIFEST_METRICS = ("dark_iou", "light_iou", "edge_error", "binary_match")


def _inputs(out):
    baseline = Path("output/sun_v2")
    return {
        "v2": (baseline / "sun_video_900_1050.mp4", baseline),
        "a": (V3 / "fixed_grid_900_1050.mp4", V3 / "fixed_grid"),
        "b": (V3 / "stable_adaptive_900_1050.mp4", V3 / "stable_adaptive"),
        "c": (out / "v3_c_quiet_background_900_1050.mp4", out / "c"),
        "d": (out / "v3_d_golden_silhouette_900_1050.mp4", out / "d"),
    }


def _read_frame(stream, size, path, frame):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"{path}: incomplete decoded frame {frame}")
    return data


def _targets(video):
    # Match the renderer's 640x480 RGB input and Pillow resize, but index
    # decoded frames directly rather than seeking or resampling timestamps.
    filters = (
        f"trim=start_frame={START}:end_frame={END},"
        "scale=640:480:force_original_aspect_ratio=decrease,"
        "pad=640:480:(ow-iw)/2:(oh-ih)/2"
    )
    targets = []
    with _pipe([
        "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-i", str(video),
        "-map", "0:v:0", "-vf", filters, "-pix_fmt", "rgb24",
        "-fps_mode", "passthrough", "-f", "rawvideo", "-",
    ], stdout=subprocess.PIPE) as stream:
        for frame in range(START, END):
            rgb = _read_frame(stream, 640 * 480 * 3, video, frame)
            gray = Image.frombytes("RGB", (640, 480), rgb).convert("L")
            bright = np.asarray(gray.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)) >= TARGET_THRESHOLD
            targets.append(np.packbits(bright, axis=1))
        if stream.read(1):
            raise ValueError(f"{video}: extra decoded target frames")
    return targets


def _largest_component(mask):
    """4-connected scanline union: one label per horizontal error span."""
    spans = np.diff(mask, axis=1, prepend=False, append=False).nonzero()
    counts = np.bincount(spans[0], minlength=mask.shape[0])
    edges = spans[1].tolist()
    parent, areas = [], []
    previous = []
    largest = offset = 0

    def root(label):
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    for count in counts.tolist():
        current = []
        i = 0
        for k in range(offset, offset + count, 2):
            left, right = edges[k:k + 2]
            while i < len(previous) and previous[i][1] <= left:
                i += 1
            label = len(areas)
            parent.append(label)
            areas.append(right - left)
            j = i
            while j < len(previous) and previous[j][0] < right:
                other = root(previous[j][2])
                if other != label:
                    if areas[label] < areas[other]:
                        label, other = other, label
                    areas[label] += areas[other]
                    parent[other] = label
                j += 1
            largest = max(largest, areas[label])
            current.append((left, right, label))
        previous = current
        offset += count
    return largest


def _visual(y, original, crops, pad, inverted, full_range, threshold):
    # extractplanes=y preserves encoded code values, including limited range.
    # Scale black=16, white=235 to 0..255 for both threshold and gradients.
    levels = y.astype(np.float32)
    if not full_range:
        levels = np.clip((levels - 16) * (255 / 219), 0, 255)
    errors = (levels >= threshold) != (original ^ inverted)
    included = np.zeros_like(original)
    counts = np.zeros((3, 3), dtype=np.int64)  # tiles, pixels, errors
    gradient = 0.0
    edges = 0
    for l, t, r, b in crops:
        tile = original[t:b, l:r]
        category = 0 if tile.all() else (2 if tile.any() else 1)
        counts[category, 0] += 1
        if r - l <= 2 * pad or b - t <= 2 * pad:
            continue
        interior = np.s_[t+pad:b-pad, l+pad:r-pad]
        included[interior] = True
        wrong = errors[interior]
        counts[category, 1:] += (wrong.size, np.count_nonzero(wrong))
        v = levels[interior]
        gradient += float(np.abs(v[:, 1:] - v[:, :-1]).sum(dtype=np.float64))
        gradient += float(np.abs(v[1:] - v[:-1]).sum(dtype=np.float64))
        edges += 2 * v.size - sum(v.shape)
    return counts, _largest_component(errors & included), gradient, edges


def _error_report(counts, largest, gradient, edges):
    total = int(counts[:, 2].sum())
    return dict(
        by_original_tile_class={
            key: dict(tiles=int(tiles), pixels=int(pixels), errors=int(errors),
                      error_rate=_ratio(int(errors), int(pixels)))
            for key, (tiles, pixels, errors) in zip(TILE_CLASSES, counts)
        },
        error_rate=_ratio(total, int(counts[:, 1].sum())),
        pure_bright_error_share=_ratio(int(counts[0, 2]), total),
        max_error_component_pixels=largest,
        mean_abs_gradient=_ratio(gradient, edges),
    )


def _runs(frames):
    """Build one record per continuing box/crop/turn, with half-open intervals."""
    records, active = [], {}
    displays = []
    for crops in frames:
        current = {}
        for box, (x, y, width, index, turn) in crops.items():
            prior = active.get(box)
            if prior and prior[0] == (x, y, width, index - 1, turn):
                run_id = prior[1]
                records[run_id][5] += 1
            else:
                l, t, r, b = box
                run_id = len(records)
                records.append([x, y, x + width, y + width * 3 // 4,
                                index, index + 1, (r - l) * (b - t)])
            current[box] = ((x, y, width, index, turn), run_id)
        displays.append(tuple(sorted(run_id for _, run_id in current.values())))
        active = current
    return np.asarray(records, dtype=np.int64), displays


def _pair_counts(runs):
    """Bound working memory while evaluating each unordered pair once."""
    l, t, r, b, start, end, area = runs.T
    source_area = (r - l) * (b - t)
    spatial_tiles = np.zeros(len(runs), dtype=bool)
    joint_tiles = np.zeros_like(spatial_tiles)
    spatial = temporal = temporal_high = joint = 0
    for lo in range(0, len(runs), 128):
        hi = min(lo + 128, len(runs))
        block = np.s_[lo:hi, None]
        pairs = np.arange(lo, hi)[:, None] < np.arange(len(runs))
        intersection = (
            np.maximum(0, np.minimum(r[block], r) - np.maximum(l[block], l))
            * np.maximum(0, np.minimum(b[block], b) - np.maximum(t[block], t))
        )
        # IoU > .5 iff 3 * intersection > sum of areas.
        space = pairs & (3 * intersection > source_area[block] + source_area)
        overlap = np.minimum(end[block], end) - np.maximum(start[block], start)
        high_time = pairs & (3 * overlap > (end - start)[block] + (end - start))
        spatial_tiles[lo:hi] |= space.any(axis=1)
        spatial_tiles |= space.any(axis=0)
        spatial += int(space.sum())
        temporal += int((pairs & (overlap > 0)).sum())
        temporal_high += int(high_time.sum())
        both = space & high_time
        joint += int(both.sum())
        joint_tiles[lo:hi] |= both.any(axis=1)
        joint_tiles |= both.any(axis=0)
    return np.array([len(runs) * (len(runs) - 1) // 2, spatial, temporal,
                     temporal_high, joint, int(area[spatial_tiles].sum()), int(area.sum()),
                     int(area[joint_tiles].sum())],
                    dtype=np.int64)


def _source_reuse(frames):
    runs, displays = _runs(frames)
    totals = np.zeros(8, dtype=np.int64)
    previous = None
    for ids in displays:
        if ids != previous:
            counts = _pair_counts(runs[list(ids)])
            previous = ids
        totals += counts
    pairs, spatial, temporal, temporal_high, joint, spatial_area, area, joint_area = map(int, totals)

    # Stamp each source rectangle by the number of displayed frames in its
    # run. A difference image gives exact coverage in O(runs + source pixels).
    sites = {}
    for l, t, r, b, start, end, _ in runs.tolist():
        rect = l, t, r, b
        sites[rect] = sites.get(rect, 0) + end - start
    footprint = np.zeros((SOURCE_SIZE + 1, SOURCE_SIZE + 1), dtype=np.int64)
    for (l, t, r, b), n in sites.items():
        if not (0 <= l < r <= SOURCE_SIZE and 0 <= t < b <= SOURCE_SIZE):
            raise ValueError(f"source rectangle outside atlas: {(l, t, r, b)}")
        footprint[t, l] += n
        footprint[b, r] += n
        footprint[t, r] -= n
        footprint[b, l] -= n
    footprint = footprint.cumsum(axis=0).cumsum(axis=1)[:-1, :-1]
    mass = int(footprint.sum())
    ranked = sorted(sites.items(), key=lambda item: (
        -item[1] * (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]), item[0],
    ))[:10]
    top = [dict(rect=list(rect), tile_frames=n,
                footprint_share=_ratio(n * (r-l) * (b-t), mass))
           for rect, n in ranked for l, t, r, b in [rect]]
    return dict(
        pair_frame_samples=pairs,
        spatial_iou_gt_0_5_pair_share=_ratio(spatial, pairs),
        spatial_iou_gt_0_5_destination_area_share=_ratio(spatial_area, area),
        temporal_overlap_pair_share=_ratio(temporal, pairs),
        temporal_iou_gt_0_5_pair_share=_ratio(temporal_high, pairs),
        joint_spatial_temporal_iou_gt_0_5_pair_share=_ratio(joint, pairs),
        joint_spatial_temporal_iou_gt_0_5_destination_area_share=_ratio(joint_area, area),
        footprint_source_pixel_frames=mass,
        top_10_footprint_share=sum(site["footprint_share"] for site in top),
        top_sites=top,
    ), footprint


def _heatmap(path, key, footprint, top):
    scaled = np.log1p(footprint) / np.log1p(max(1, int(footprint.max())))
    rgb = np.stack((scaled, scaled ** 2, scaled ** 4), axis=-1)
    image = Image.new("RGB", (SOURCE_SIZE, SOURCE_SIZE + 54), "#181818")
    image.paste(Image.fromarray((255 * rgb).astype(np.uint8)), (0, 54))
    draw = ImageDraw.Draw(image)
    draw.text((12, 8), f"{key.upper()}  Source footprint (log scale; peak {footprint.max()} tile-frames)",
              fill="white")
    draw.text((12, 28), "Outlined: top 10 exact footprints ranked by source pixel-frames",
              fill="white")
    for rank, site in reversed(list(enumerate(top, 1))):
        l, t, r, b = site["rect"]
        draw.rectangle((l, t+54, r-1, b+53), outline="#66edff")
        draw.text((l+1, t+55), str(rank), fill="white", stroke_width=1, stroke_fill="black")
    image.save(path)


def _full_range(path):
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=color_range", "-of", "json", str(path),
    ]))["streams"]
    return streams[0].get("color_range") == "pc"


def _render_cost(summary, benchmark):
    keys = ("index_seconds", "render_seconds", "fps", "python_peak_rss_bytes")
    return {key: summary.get(key, benchmark.get(key)) for key in keys}


def _mode_metrics(key, path, folder, targets, staging):
    started = perf_counter()
    summary, crops = _load(folder)
    with (folder / "frames.jsonl").open() as manifest:
        rows = [{name: row.get(name) for name in MANIFEST_METRICS}
                for row in map(json.loads, manifest)]
    _validate_video(path)
    full_range = _full_range(path)
    pad = summary.get("gap", GAP) // 2
    threshold = summary.get("threshold", THRESHOLD)
    counts = np.zeros((3, 3), dtype=np.int64)
    largest = edges = 0
    gradient = 0.0
    temporal = _Metrics()
    per_frame = []
    figure = "light_iou" if key == "d" else "dark_iou"
    with _decode(path) as stream:
        for frame, (row, boxes, packed) in enumerate(zip(rows, crops, targets, strict=True), START):
            data = _read_frame(stream, PIXELS, path, frame)
            y = np.frombuffer(data, dtype=np.uint8).reshape(HEIGHT, WIDTH)
            motion, _ = temporal.step(frame, boxes, y)
            target = np.unpackbits(packed, axis=1, count=WIDTH).view(np.bool_)
            c, component, g, n = _visual(y, target, boxes, pad, key == "d", full_range, threshold)
            counts += c
            largest = max(largest, component)
            gradient += g
            edges += n
            per_frame.append(dict(**motion, **row, figure_iou=row[figure],
                                  decoded=_error_report(c, component, g, n)))
        if stream.read(1):
            raise ValueError(f"{path}: more than {END - START} decoded frames")
    decoded_seconds = perf_counter() - started
    reuse, footprint = _source_reuse(crops)
    _heatmap(staging / f"{key}_heatmap.png", key, footprint, reuse["top_sites"])
    benchmark_path = V3 / "v2_benchmark.json"
    benchmark = (json.loads(benchmark_path.read_text())
                 if key == "v2" and benchmark_path.is_file() else {})
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    manifest_means = {}
    for name in (*MANIFEST_METRICS, "figure_iou"):
        values = [row[name] for row in per_frame if row[name] is not None]
        manifest_means[name] = mean(values) if values else None
    return dict(
        mode=key, interval=[START, END], video=str(path), manifest=str(folder / "frames.jsonl"),
        temporal=temporal.aggregate(summary), manifest_means=manifest_means,
        frame_944=per_frame[944 - START], frames=per_frame,
        decoded=_error_report(counts, largest, gradient, edges), source_reuse=reuse,
        render_cost=_render_cost(summary, benchmark), v2_benchmark=benchmark or None,
        evaluation=dict(load_and_decoded_metrics_seconds=decoded_seconds,
                        reuse_and_heatmap_seconds=perf_counter() - started - decoded_seconds,
                        python_process_peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024),
        definitions=dict(
            target_threshold=TARGET_THRESHOLD, decoded_threshold=threshold,
            decoded_y_range="full" if full_range else "limited (16–235; assumed if untagged)",
            target_inverted=key == "d", inset_pixels_per_tile_edge=pad,
            tile_classes="All bright, all dark, or mixed on the entire original target tile "
                         "(before inversion or gutter exclusion); D's original bright is the space background.",
            decoded="Pooled wrong-pixel rates excluding gutters. Components are 4-connected "
                    "within each frame; sharpness is mean absolute full-scale Y difference "
                    "over horizontal and vertical within-tile interior edges.",
            manifest="Original pre-encoding metrics (already relative to inverted goal in D). "
                     f"Figure IoU uses {figure}. Means exclude null values.",
            temporal="Transition classes, run lengths, and pooled motion as in sun_diagnostics "
                     "(raw decoded Y codes, including gutters).",
            reuse="Pairs are unordered distinct runs visible on the same output frame, "
                  "pooled over frames. Spatial IoU uses native untransformed rectangles; temporal "
                  "IoU uses the entire runs' half-open observation-index intervals, not output "
                  "frame numbers or just the indices visible at that instant. Destination area "
                  "share counts each tile once per frame if any other tile has spatial IoU > .5.",
            footprint="Each tile-frame contributes once to every source pixel in its rectangle. "
                      "Top sites are exact rectangles, ranked by their share of total source "
                      "pixel-frames. Different sites may cover the same pixels.",
            memory="Evaluator Python process high-water RSS, cumulative across modes, excluding "
                   "FFmpeg subprocesses. Render costs come from existing artifacts, not this run.",
        ),
    )


def evaluate(video: Path, out: Path, modes=MODES):
    """Write ``{key}_metrics.json`` and ``{key}_heatmap.png`` for selected modes.

    Returns the same metrics keyed by mode. V2 and A/B inputs are relative to
    the working directory; C/D inputs and all reports are relative to ``out``.
    An empty subset does no I/O.
    """
    keys = tuple(dict.fromkeys(modes))
    unknown = set(keys).difference(MODES)
    if unknown:
        raise ValueError(f"unknown Sun visual metrics modes: {sorted(unknown)}")
    if not keys:
        return {}
    out = Path(out)
    inputs = _inputs(out)
    started = perf_counter()
    targets = _targets(video)
    target_seconds = perf_counter() - started
    out.mkdir(parents=True, exist_ok=True)
    reports = {}
    with TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp)
        for key in keys:
            path, folder = inputs[key]
            report = _mode_metrics(key, path, folder, targets, staging)
            report["evaluation"]["shared_target_decode_seconds"] = target_seconds
            metrics = staging / f"{key}_metrics.json"
            metrics.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            reports[key] = report
        for artifact in staging.iterdir():
            artifact.replace(out / artifact.name)
    return reports
