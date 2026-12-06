from __future__ import annotations

import io
import json
import math
import sqlite3
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pyproj import Transformer

from .features import TARGET_HIGH, TARGET_LOW, crop_box, fine_image
from .geo import haversine_km
from .matcher import FeatureIndex, TemporalMatcher

WIDTH, HEIGHT, FPS = 1920, 1080, 30
CELL_TYPES = ("solid_dark", "solid_bright", "edge")

ORANGE = (255, 126, 28)
DARK = (11, 14, 18)
PANEL = (20, 25, 31)
MUTED = (137, 148, 157)
WHITE = (237, 241, 243)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


class TileCache:
    def __init__(self, data_dir: Path, size: int = 384):
        self.data_dir = data_dir
        self.size = size
        self.db = sqlite3.connect(data_dir / "catalog.sqlite3")
        self.cache: OrderedDict[tuple, Image.Image] = OrderedDict()

    def get(
        self,
        relative: str,
        transform: int = 0,
        tile_id: int | None = None,
        crop: int = 0,
        angle: float | None = None,
    ) -> Image.Image:
        """Raw tile pixels: crop (or rotated inscribed window) -> resize -> D4 transpose only.

        ``angle`` selects the stage-2 geometry (rotation about the view centre, inscribed
        window); ``None`` is the plain crop. No brightness, contrast, or colour math is applied.
        """
        key = (relative, transform, crop, angle)
        if key in self.cache:
            image = self.cache.pop(key)
            self.cache[key] = image
            return image
        path = self.data_dir / relative
        if path.is_file():
            source_context = Image.open(path)
        elif tile_id is not None:
            row = self.db.execute("SELECT image_blob FROM tiles WHERE id=?", (tile_id,)).fetchone()
            if row is None or row[0] is None:
                raise FileNotFoundError(f"tile {tile_id} has neither cached path nor JPEG BLOB")
            source_context = Image.open(io.BytesIO(row[0]))
        else:
            raise FileNotFoundError(path)
        with source_context as source:
            rgb = source.convert("RGB")
            window = fine_image(rgb, crop, angle) if angle is not None else None
            if window is None:
                window = rgb.crop(crop_box(crop, rgb.width)) if crop else rgb
            image = window.resize((256, 256), Image.Resampling.LANCZOS)
        if transform >= 4:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        turns = transform % 4
        rotations = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)
        if rotations[turns] is not None:
            image = image.transpose(rotations[turns])
        self.cache[key] = image
        if len(self.cache) > self.size:
            self.cache.popitem(last=False)
        return image


class RadarMap:
    def __init__(self, geojson_path: Path, size: tuple[int, int] = (390, 285)):
        self.width, self.height = size
        data = json.loads(geojson_path.read_text("utf-8"))
        transformer = Transformer.from_crs(
            "EPSG:4326",
            "+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +datum=WGS84 +units=m +no_defs",
            always_xy=True,
        )
        self.transformer = transformer
        projected: list[list[tuple[float, float]]] = []
        all_x: list[float] = []
        all_y: list[float] = []
        for feature in data["features"]:
            geometry = feature["geometry"]
            polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
            for polygon in polygons:
                for ring in polygon:
                    if len(ring) < 2:
                        continue
                    xs, ys = transformer.transform([p[0] for p in ring], [p[1] for p in ring])
                    line = list(zip(xs, ys))
                    projected.append(line)
                    all_x.extend(xs)
                    all_y.extend(ys)
        self.min_x, self.max_x = min(all_x), max(all_x)
        self.min_y, self.max_y = min(all_y), max(all_y)
        self.pad = 12
        self.lines = [[self._screen(x, y) for x, y in line] for line in projected]
        self.base = Image.new("RGB", size, PANEL)
        draw = ImageDraw.Draw(self.base)
        # Radar rings sit behind the projected province boundaries.
        center = (self.width // 2, self.height // 2)
        for radius in (45, 90, 135, 180):
            draw.ellipse((center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius), outline=(38, 48, 54), width=1)
        draw.line((center[0], 5, center[0], self.height - 5), fill=(38, 48, 54))
        draw.line((5, center[1], self.width - 5, center[1]), fill=(38, 48, 54))
        for line in self.lines:
            draw.line(line, fill=(96, 105, 110), width=1, joint="curve")

    def _screen(self, x: float, y: float) -> tuple[int, int]:
        available_w = self.width - 2 * self.pad
        available_h = self.height - 2 * self.pad
        scale = min(available_w / (self.max_x - self.min_x), available_h / (self.max_y - self.min_y))
        used_w = (self.max_x - self.min_x) * scale
        used_h = (self.max_y - self.min_y) * scale
        sx = (self.width - used_w) / 2 + (x - self.min_x) * scale
        sy = (self.height - used_h) / 2 + (self.max_y - y) * scale
        return int(sx), int(sy)

    def render(self, lons: np.ndarray, lats: np.ndarray, frame_number: int) -> Image.Image:
        image = self.base.copy()
        draw = ImageDraw.Draw(image)
        center = (self.width // 2, self.height // 2)
        angle = frame_number / FPS * 1.7
        length = max(self.width, self.height)
        draw.line(
            (center[0], center[1], center[0] + math.cos(angle) * length, center[1] + math.sin(angle) * length),
            fill=(113, 62, 24),
            width=2,
        )
        xs, ys = self.transformer.transform(lons.tolist(), lats.tolist())
        for x, y in zip(xs, ys):
            sx, sy = self._screen(x, y)
            draw.ellipse((sx - 5, sy - 5, sx + 5, sy + 5), fill=ORANGE, outline=(255, 205, 132), width=1)
        return image


def _fit(image: Image.Image, size: tuple[int, int], fill: tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    result = Image.new("RGB", size, fill)
    copy = ImageOps.contain(image.convert("RGB"), size, Image.Resampling.LANCZOS)
    result.paste(copy, ((size[0] - copy.width) // 2, (size[1] - copy.height) // 2))
    return result


def _target(gray: Image.Image, size: int) -> np.ndarray:
    """Black/white silhouette mapped to the realistic Earth range, normalized by 255."""
    pixels = np.asarray(gray.resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return (TARGET_LOW + np.clip(pixels, 0.0, 1.0) * (TARGET_HIGH - TARGET_LOW)) / 255.0


def _queries(frame: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell targets: 16x16 for FAISS retrieval and 32x32 for stage-2 scoring."""
    gray = ImageOps.grayscale(frame)
    coarse = _target(gray, 64).reshape(4, 16, 4, 16).transpose(0, 2, 1, 3).reshape(16, 256)
    fine = _target(gray, 128).reshape(4, 32, 4, 32).transpose(0, 2, 1, 3).reshape(16, 1024)
    return coarse.astype(np.float32), fine.astype(np.float32)


def cell_metrics(result, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-cell binary match fraction, raw [0, 255] MAE, and cell-type index.

    One fixed global grayscale ``threshold`` binarizes target and matched pixels alike.
    """
    target = result.target.reshape(16, 256) * 255.0
    matched = result.matched.reshape(16, 256) * 255.0
    binary = np.mean((target >= threshold) == (matched >= threshold), axis=1)
    raw_mae = np.mean(np.abs(target - matched), axis=1)
    types = np.where(result.edge_cells, 2, np.where(target.mean(axis=1) < threshold, 0, 1))
    return binary, raw_mae, types


def _blocks_to_image(blocks: np.ndarray) -> np.ndarray:
    return blocks.transpose(0, 2, 1, 3).reshape(64, 64)


def _read_exact(stream, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def render_clip(
    data_dir: Path,
    feature_path: Path,
    geojson_path: Path,
    source_video: Path,
    output_video: Path,
    samples_dir: Path,
    start_frame: int = 900,
    end_frame: int = 1050,
    solid_top_k: int = 40,
    edge_top_k: int = 1,
    edge_candidates: int = 64,
    edge_std_threshold: float = 0.1,
    edge_cooldown_scale: float = 0.0,
    cooldown_frames: float = 45.0,
    cooldown_penalty: float = 0.045,
    hysteresis_penalty: float = 0.012,
    max_hold: int = 18,
) -> Path:
    if end_frame <= start_frame:
        raise ValueError("end_frame must be greater than start_frame")
    frame_count = end_frame - start_frame
    start_seconds = start_frame / FPS
    duration = frame_count / FPS
    started = time.monotonic()
    index = FeatureIndex(feature_path)
    matcher = TemporalMatcher(
        index,
        solid_top_k=solid_top_k,
        edge_top_k=edge_top_k,
        edge_candidates=edge_candidates,
        target_range=(TARGET_LOW, TARGET_HIGH),
        edge_std_threshold=edge_std_threshold,
        edge_cooldown_scale=edge_cooldown_scale,
        cooldown_frames=cooldown_frames,
        cooldown_penalty=cooldown_penalty,
        hysteresis_penalty=hysteresis_penalty,
        max_hold=max_hold,
    )
    cache = TileCache(data_dir)
    radar = RadarMap(geojson_path)
    samples_dir.mkdir(parents=True, exist_ok=True)
    output_video.parent.mkdir(parents=True, exist_ok=True)
    sample_offsets = set(np.linspace(0, frame_count - 1, 5, dtype=int).tolist())

    decoder_command = [
        "ffmpeg", "-loglevel", "error", "-ss", f"{start_seconds:.6f}", "-i", str(source_video),
        "-t", f"{duration:.6f}", "-vf", "fps=30,scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    encoder_command = [
        "ffmpeg", "-y", "-loglevel", "warning",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
        "-ss", f"{start_seconds:.6f}", "-t", f"{duration:.6f}", "-i", str(source_video),
        "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(output_video),
    ]
    decoder = subprocess.Popen(decoder_command, stdout=subprocess.PIPE)
    encoder = subprocess.Popen(encoder_command, stdin=subprocess.PIPE)
    if decoder.stdout is None or encoder.stdin is None:
        raise RuntimeError("could not open FFmpeg pipes")

    title_font, label_font = _font(32, True), _font(17, True)
    value_font, small_font = _font(27, True), _font(14)
    unique: set[int] = set()
    seen_provinces: set[str] = set()
    previous_locations: list[tuple[float, float] | None] = [None] * 16
    travelled = 0.0
    match_total = 0.0
    frame_matches: list[float] = []
    raw_mae_total = 0.0
    cell_counts = np.zeros(3)
    cell_binary = np.zeros(3)
    cell_mae = np.zeros(3)
    threshold = index.binary_threshold
    try:
        for offset in range(frame_count):
            data = _read_exact(decoder.stdout, 640 * 480 * 3)
            if len(data) != 640 * 480 * 3:
                raise RuntimeError(f"source ended after {offset} of {frame_count} requested frames")
            original = Image.fromarray(np.frombuffer(data, dtype=np.uint8).reshape(480, 640, 3))
            queries, fine_targets = _queries(original)
            absolute_frame = start_frame + offset
            result = matcher.match(queries, absolute_frame, fine_targets)
            selected = result.indices
            binary, raw_mae, cell_types = cell_metrics(result, threshold)
            match_percent = 100.0 * float(binary.mean())
            match_total += match_percent
            frame_matches.append(match_percent)
            raw_mae_total += float(raw_mae.mean())
            for kind in range(3):
                chosen = cell_types == kind
                cell_counts[kind] += chosen.sum()
                cell_binary[kind] += binary[chosen].sum()
                cell_mae[kind] += raw_mae[chosen].sum()

            canvas = Image.new("RGB", (WIDTH, HEIGHT), DARK)
            for cell, tile_index in enumerate(selected):
                row, col = divmod(cell, 4)
                canvas.paste(
                    cache.get(
                        str(index.paths[tile_index]),
                        int(index.transforms[tile_index]),
                        int(index.tile_ids[tile_index]),
                        int(index.crops[tile_index]),
                        float(result.angles[cell]) if result.fine[cell] else None,
                    ),
                    (28 + col * 256, 28 + row * 256),
                )
                location = (float(index.lons[tile_index]), float(index.lats[tile_index]))
                if previous_locations[cell] is not None and previous_locations[cell] != location:
                    travelled += haversine_km(previous_locations[cell], location)
                previous_locations[cell] = location
                unique.add(int(index.tile_ids[tile_index]))
                seen_provinces.add(str(index.provinces[tile_index]))

            draw = ImageDraw.Draw(canvas)
            draw.rectangle((1072, 28, 1892, 1052), fill=PANEL)
            draw.text((1100, 52), "BAD APPLE!! // CHINA EARTH MATCH", font=title_font, fill=WHITE)
            draw.text((1100, 100), "ORIGINAL FRAME", font=label_font, fill=MUTED)
            draw.text((1505, 100), "PIXEL DIFFERENCE", font=label_font, fill=MUTED)
            original_panel = _fit(original, (370, 208))
            canvas.paste(original_panel, (1100, 130))

            target_grid = _blocks_to_image(result.target)
            matched_grid = _blocks_to_image(result.matched)
            # Orange marks pixels where the fixed-threshold silhouettes disagree.
            mismatch = (target_grid * 255.0 >= threshold) != (matched_grid * 255.0 >= threshold)
            diff_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
            diff_rgb[mismatch] = ORANGE
            diff_panel = Image.new("RGB", (370, 208))
            diff_square = Image.fromarray(diff_rgb).resize((208, 208), Image.Resampling.NEAREST)
            diff_panel.paste(diff_square, (81, 0))
            canvas.paste(diff_panel, (1505, 130))

            draw = ImageDraw.Draw(canvas)
            draw.text((1100, 373), "CHINA ALBERS // ACTIVE TILE RADAR", font=label_font, fill=MUTED)
            canvas.paste(radar.render(index.lons[selected], index.lats[selected], absolute_frame), (1100, 405))

            stat_x = 1520
            stats = [
                ("MATCH %", f"{match_percent:.1f}%"),
                ("MEAN ALTITUDE", f"{np.mean(index.elevations[selected]):,.0f} m"),
                ("KM TRAVELLED", f"{travelled:,.0f}"),
                ("FRAME", f"{absolute_frame:05d}"),
                ("UNIQUE PLACES", f"{len(unique):,}"),
                ("PROVINCES / 34", f"{len(seen_provinces)} / 34"),
            ]
            for stat_number, (label, value) in enumerate(stats):
                y = 405 + stat_number * 82
                draw.text((stat_x, y), label, font=small_font, fill=MUTED)
                draw.text((stat_x, y + 23), value, font=value_font, fill=WHITE if stat_number else ORANGE)
            draw.text((1100, 731), "LIVE MATCH PARAMETERS", font=label_font, fill=MUTED)
            parameter_lines = (
                f"SOLID TOP-{solid_top_k} • EDGE TOP-{edge_candidates} + ROTATE ±30°",
                f"RAW TILES • TARGET {TARGET_LOW:.0f}–{TARGET_HIGH:.0f} • T={threshold:.0f}",
                "ESRI IMAGERY • AWS TERRARIUM",
                f"COOLDOWN {cooldown_frames:.0f}f • HOLD {max_hold}f • IVF-SQ8 • D4",
            )
            for line_number, line in enumerate(parameter_lines):
                draw.text((1100, 767 + line_number * 29), line, font=small_font, fill=WHITE if line_number < 2 else MUTED)
            draw.rectangle((1100, 920, 1864, 922), fill=ORANGE)
            draw.text((1100, 944), "REAL SATELLITE LOCATIONS • 30 FPS • FRAME-SYNCHRONIZED AUDIO", font=small_font, fill=WHITE)
            draw.text(
                (1100, 980),
                "Index library: {:,} tiles / {:,} descriptors".format(index.base_tile_count, index.descriptor_count),
                font=small_font,
                fill=MUTED,
            )

            if offset in sample_offsets:
                sample = samples_dir / f"frame_{absolute_frame:05d}.png"
                canvas.save(sample, optimize=True)
                print(f"sample {sample}", flush=True)
            encoder.stdin.write(np.asarray(canvas, dtype=np.uint8).tobytes())
            if (offset + 1) % 15 == 0 or offset + 1 == frame_count:
                print(f"render {offset + 1}/{frame_count}", flush=True)
    except BaseException:
        decoder.stdout.close()
        try:
            encoder.stdin.close()
        except OSError:
            pass
        for process in (decoder, encoder):
            if process.poll() is None:
                process.terminate()
            process.wait()
        output_video.unlink(missing_ok=True)
        raise
    decoder.stdout.close()
    try:
        encoder.stdin.close()
    except OSError:
        pass
    decoder_status = decoder.wait()
    encoder_status = encoder.wait()
    if decoder_status != 0 or encoder_status != 0:
        raise RuntimeError(f"FFmpeg failed: decoder={decoder_status}, encoder={encoder_status}")
    elapsed = time.monotonic() - started
    matches = np.asarray(frame_matches)
    summary = {
        "frames": frame_count,
        "binary_match_mean": float(matches.mean()),
        "binary_match_min": float(matches.min()),
        "binary_match_median": float(np.median(matches)),
        "binary_match_max": float(matches.max()),
        "raw_mae_255": raw_mae_total / frame_count,
        "unique_places": len(unique),
        "provinces_hit": len(seen_provinces),
        "km_travelled": travelled,
        "binary_threshold": threshold,
        "file_size_bytes": output_video.stat().st_size,
        "render_seconds": elapsed,
        "frames_per_second": frame_count / elapsed,
        "by_cell_type": {
            name: {
                "cells": int(cell_counts[kind]),
                "share": float(cell_counts[kind] / max(1.0, cell_counts.sum())),
                "binary_match": float(cell_binary[kind] / max(1.0, cell_counts[kind])),
                "raw_mae_255": float(cell_mae[kind] / max(1.0, cell_counts[kind])),
            }
            for kind, name in enumerate(CELL_TYPES)
        },
    }
    output_video.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(f"rendered {output_video}")
    print(
        f"summary average_binary_match={summary['binary_match_mean']:.3f}% "
        f"min/median/max={summary['binary_match_min']:.2f}/{summary['binary_match_median']:.2f}/{summary['binary_match_max']:.2f} "
        f"raw_mae={summary['raw_mae_255']:.2f}/255 unique_places={len(unique):,} "
        f"provinces={len(seen_provinces)}/34 km={travelled:,.0f} binary_threshold={threshold:.1f}"
    )
    print(
        f"summary file={summary['file_size_bytes'] / 1e6:.1f} MB render_time={elapsed:.0f}s "
        f"({summary['frames_per_second']:.1f} fps)"
    )
    total_cells = max(1.0, cell_counts.sum())
    print("summary by cell type: cells  share  binary_match%  raw_MAE[0-255]")
    for kind, name in enumerate(CELL_TYPES):
        count = max(1.0, cell_counts[kind])
        print(
            f"summary {name:12s} {int(cell_counts[kind]):5d}  {100 * cell_counts[kind] / total_cells:5.1f}%  "
            f"{100 * cell_binary[kind] / count:7.2f}  {cell_mae[kind] / count:7.2f}"
        )
    return output_video
