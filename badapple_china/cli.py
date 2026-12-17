from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
from pathlib import Path

from .catalog import build_catalog, build_targeted_catalog, connect, plan_range
from .features import append_features, build_features, diagnose_catalog
from .geo import CHINA_GEOJSON_URL, ChinaProvinces, download_geojson
from .matcher import BINARY_CANDIDATES, HYBRID_BINARY_WEIGHT
from .render import FPS, render_clip
from .targeted import PRESETS, sample_targeted, summarize_plan

DEFAULT_VIDEO_URL = "https://www.youtube.com/watch?v=FtutLA63Cp8"


def download_video(data_dir: Path, url: str = DEFAULT_VIDEO_URL) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    merged = data_dir / "bad_apple_source.mp4"
    if merged.exists():
        print(f"source video cached: {merged}")
        return merged
    template = str(data_dir / "bad_apple_source.%(ext)s")
    command = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "--format",
        "bv*[height<=1080]+ba/b[height<=1080]",
        "--merge-output-format",
        "mp4",
        "--output",
        template,
        url,
    ]
    subprocess.run(command, check=True)
    if not merged.exists():
        raise RuntimeError("yt-dlp exited successfully but the merged MP4 was not created")
    return merged


def source_frame_count(source: Path) -> int:
    """Count the actual output of the renderer's fps filter, including VFR input."""
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostats", "-progress", "pipe:1", "-i", str(source),
         "-map", "0:v:0", "-vf", f"fps={FPS}", "-f", "null", "-"],
        check=True, capture_output=True, text=True,
    )
    frames = [int(line.split("=")[1]) for line in result.stdout.splitlines() if line.startswith("frame=")]
    if not frames or frames[-1] <= 0:
        raise ValueError(f"No video frames in {source}")
    return frames[-1]


def add_common_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--geojson", type=Path, default=Path("data/china_provinces.geojson"))


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="badapple-china",
        description="Render Bad Apple!! with imagery of China, Mars, the Sun, Earth's weather or ocean waves.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sun = sub.add_parser("sun-video", help="preview continuous SDO/AIA 171 Å video tiles")
    sun.add_argument("--source-video", required=True, type=Path, help="local 30 fps source with audio")
    sun.add_argument("--data-dir", type=Path, default=Path("data/sun"))
    sun.add_argument("--output-dir", type=Path, default=Path("output/sun_v2"))
    sun.add_argument("--max-grid", choices=(32, 64), type=int, default=32)
    sun.add_argument("--start-frame", type=int, default=900)
    sun.add_argument("--end-frame", type=int, default=1050, help="exclusive; even length, 2–150 frames")

    wall = sub.add_parser("sun-v3", help="solar motion tests and 5 s continuous video walls")
    wall.add_argument("stage", choices=("motion", "fixed_grid", "stable_adaptive", "compare"))
    wall.add_argument("--source-video", type=Path, help="local original, required for both mosaic stages")
    wall.add_argument("--data-dir", type=Path, default=Path("data/sun"))
    wall.add_argument("--output-dir", type=Path, default=Path("output/sun_v3"))
    wall.add_argument("--baseline", type=Path, default=Path("output/sun_v2"))

    cd = sub.add_parser("sun-cd", help="V3-C quiet background / V3-D golden silhouette previews")
    cd.add_argument("stage", choices=("c", "d", "compare", "metrics"))
    cd.add_argument("--source-video", type=Path, required=True)
    cd.add_argument("--data-dir", type=Path, default=Path("data/sun"))
    cd.add_argument("--output-dir", type=Path, default=Path("output/sun_v3_cd"))

    experiments = sub.add_parser("sun-events", help="HD event library and V4 motion experiments")
    experiments.add_argument("stage", choices=("collect", "survey", "e1", "e2", "e3", "e4", "e4_short",
                                               "a", "b", "c", "fronts", "front-review", "compare", "report"))
    experiments.add_argument("--source-video", type=Path)

    camera = sub.add_parser("sun-camera", help="V5 continuous camera experiments, frames 900–1049")
    camera.add_argument("stage", choices=("plan", "render", "review", "all"))
    version = camera.add_mutually_exclusive_group()
    version.add_argument("--ensemble", action="store_true", help="V5-C coordinated tracks from V5-B3")
    version.add_argument("--detail", action="store_true", help="V5-D high-resolution contour fitting from V5-C")
    version.add_argument("--ridges", action="store_true", help="V5-D2 thin-structure search from V5-D")
    version.add_argument("--layout", action="store_true", help="V5-E fixed nonuniform layout from V5-D2")
    camera.add_argument("--source-video", type=Path, required=True)

    motion = sub.add_parser("sun-library", help="seven motion pools from 171 Å observations")
    motion.add_argument("stage", choices=("collect", "index", "list", "export", "preview", "render", "review",
                                         "eight", "eight-review"))
    motion.add_argument("--source-video", type=Path)
    motion.add_argument("--tag", choices=("filament", "outflow", "return", "dimming", "expansion", "loops", "corona"))
    motion.add_argument("--event")
    motion.add_argument("--frames", type=int)
    motion.add_argument("--limit", type=int, default=5)

    weather = sub.add_parser("weather-video", help="V6-A Earth Weather, default frames 900–1049")
    weather.add_argument("--data-dir", type=Path, default=Path("data/weather"))
    weather.add_argument("--output-dir", type=Path, default=Path("output/weather_v1"))
    experiments = weather.add_mutually_exclusive_group()
    experiments.add_argument("--pacific", action="store_true", help="Himawari-9 multi-event RGB and motion controls")
    experiments.add_argument("--flow", action="store_true", help="V3: contour retrieval and local flow-limited RGB cameras")
    experiments.add_argument("--joint", action="store_true", help="V4: stable clouds, fine contours and coordinated seams")
    experiments.add_argument("--scenes", action="store_true", help="test V4 on six independent three-second scenes")
    experiments.add_argument("--v5", action="store_true", help="test motion-aware V5 on the same six scenes")
    experiments.add_argument("--continuous", action="store_true", help="continuous V5 preview, frames 900–1799")
    experiments.add_argument("--full", action="store_true", help="render the entire local video with V5")
    weather.add_argument("--source-video", type=Path, default=Path("data/bad_apple_source.mp4"))
    weather.add_argument("--wall-only", action="store_true", help="render only the weather wall(s)")

    ocean = sub.add_parser("ocean-video", help="V6-B: strict 8x8 real surf, preview or resumable B1 render")
    ocean.add_argument("--data-dir", type=Path, default=Path("data/ocean"))
    ocean.add_argument("--output-dir", type=Path, help="override the per-mode output directory")
    ocean.add_argument("--source-video", type=Path, default=Path("data/bad_apple_source.mp4"))
    ocean_mode = ocean.add_mutually_exclusive_group()
    ocean_mode.add_argument("--wall-only", action="store_true", help="audit footage and preview it without matching")
    ocean_mode.add_argument("--detail", action="store_true", help="refine thin features in the V2 white surf preview")
    ocean_mode.add_argument("--shapes", action="store_true", help="match V3 shots against the foam shape catalogue")
    ocean_mode.add_argument("--motion", action="store_true", help="compare moving foam trajectories with V4 shots")
    ocean_mode.add_argument("--adaptive-time", action="store_true", help="allow short V6 takes around fast details")
    ocean_mode.add_argument("--continuity", action="store_true", help="V7: match ocean colour and cross-cell contours")
    ocean_mode.add_argument("--full", action="store_true", help="render the complete 30 fps original in resumable parts")
    ocean_mode.add_argument("--benchmark", action="store_true", help="time the production pipeline on the first 15 seconds")
    ocean.add_argument("--resume", action="store_true", help="reuse verified production checkpoints")
    ocean.add_argument("--backend", choices=("auto", "cpu", "metal"), default="auto", help="production descriptor search")
    ocean.add_argument("--encoder", choices=("auto", "x264", "videotoolbox"), default="auto", help="production H.264 encoder")
    ocean.add_argument("--baseline-dir", type=Path, help="override previous version's input directory")

    shapes = sub.add_parser("ocean-shapes", help="mine real surf geometry and export a contact sheet")
    shapes.add_argument("--data-dir", type=Path, default=Path("data/ocean"))
    shapes.add_argument("--output-dir", type=Path, default=Path("output/ocean_v4"))
    selection = shapes.add_mutually_exclusive_group()
    selection.add_argument("--kind", choices=("ribbon", "fork", "tip", "isolated", "arc", "filament"))
    selection.add_argument("--row", type=int, help="inspect one catalogue row and the surrounding 17 native frames")
    shapes.add_argument("--rebuild", action="store_true", help="rescan video even if a catalogue exists")

    mars = sub.add_parser("mars-color", help="render using the USGS Viking colour mosaic")
    mars.add_argument("--data-dir", type=Path, default=Path("data/mars"))
    mars.add_argument("--source-video", type=Path, help="full video (default: original panel in the bundled 5s preview)")
    mars.add_argument("--full", action="store_true", help="render the entire local --source-video at 30 fps")
    mars.add_argument("--start-frame", type=int, help="first frame (default 900)")
    mars.add_argument("--end-frame", type=int, help="exclusive end frame (default 1050)")
    mode = mars.add_mutually_exclusive_group()
    mode.add_argument("--detail", action="store_true", help="preserve 4:3 and subdivide contour cells into smaller crops")
    mode.add_argument("--terrain", action="store_true", help="4:3 contours with changing terrain and named crater close-ups")
    mode.add_argument("--atlas", action="store_true", help="4K strict 8x8: one continuous native crop per cell, map and globe")
    mode.add_argument("--adaptive", action="store_true", help="4K 8x8 fields, split only silhouette cells to 16x16 with gutters")
    mode.add_argument("--quadtree", action="store_true", help="1080p: merge flat terrain, split silhouettes up to 64x64")
    mode.add_argument("--quadtree-static", action="store_true", help="1080p: adaptive grid without timed terrain changes")
    mars.add_argument("--output", type=Path)
    mars.add_argument("--samples-dir", type=Path)

    geo = sub.add_parser("download-geo", help="download China province boundaries")
    geo.add_argument("--geojson", type=Path, default=Path("data/china_provinces.geojson"))
    geo.add_argument("--url", default=CHINA_GEOJSON_URL)

    scrape = sub.add_parser("scrape", help="build/resume the satellite and elevation catalog")
    add_common_paths(scrape)
    scrape.add_argument("--limit", type=int, default=3000)
    scrape.add_argument("--seed", type=int, default=2025)
    scrape.add_argument("--concurrency", type=int, default=16)
    scrape.add_argument("--rate", type=float, default=8.0, help="maximum requests per second per source")

    targeted = sub.add_parser(
        "scrape-targeted", help="append ~7,000 high-contrast edge and missing-province tiles (z13-16), resumable"
    )
    add_common_paths(targeted)
    targeted.add_argument("--preset", choices=sorted(PRESETS), default="main", help="main batch or the Shanxi top-up")
    targeted.add_argument("--edge-tiles", type=int, default=None, help="complex-edge tiles (default: the preset's)")
    targeted.add_argument("--province-tiles", type=int, default=None, help="tiles per province (default: the preset's)")
    targeted.add_argument("--seed", type=int, default=None)
    targeted.add_argument("--concurrency", type=int, default=32)
    targeted.add_argument("--rate", type=float, default=30.0, help="maximum requests per second per source")
    targeted.add_argument("--dry-run", action="store_true", help="print the plan without touching the catalog")

    append = sub.add_parser(
        "index-append", help="add a scrape-targeted preset's tiles to an existing index without a full rebuild"
    )
    append.add_argument("--data-dir", type=Path, default=Path("data"))
    append.add_argument("--features", type=Path, default=Path("data/features.npz"))
    append.add_argument("--preset", choices=sorted(PRESETS), default="shanxi")

    index = sub.add_parser("index", help="build fixed-luminance, contrast-filtered 16x16 descriptors")
    index.add_argument("--data-dir", type=Path, default=Path("data"))
    index.add_argument("--output", type=Path, default=Path("data/features.npz"))
    index.add_argument(
        "--augment-d4",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="index all eight rotations/reflections (default: enabled)",
    )
    index.add_argument("--dark-views", type=int, default=1500, help="darkest solid views to keep")
    index.add_argument("--bright-views", type=int, default=2500, help="maximum neutral-white solid views")
    index.add_argument("--no-view-cache", action="store_true", help="re-extract tile views instead of using data/views_cache.npz")

    diagnostics = sub.add_parser("diagnose-index", help="count the candidate view pool by class")
    diagnostics.add_argument("--data-dir", type=Path, default=Path("data"))

    video = sub.add_parser("download-video", help="download the source with yt-dlp")
    video.add_argument("--data-dir", type=Path, default=Path("data"))
    video.add_argument("--video-url", default=DEFAULT_VIDEO_URL)

    render = sub.add_parser("render", help="render a frame interval and pipe RGB into FFmpeg")
    add_common_paths(render)
    render.add_argument("--features", type=Path, default=Path("data/features.npz"))
    render.add_argument("--source-video", type=Path, required=True)
    render.add_argument("--output", type=Path, default=Path("output/prototype_sharp_900_1050.mp4"))
    render.add_argument("--samples-dir", type=Path, default=Path("output/samples_sharp"))
    render.add_argument("--start-frame", type=int, default=900)
    render.add_argument("--end-frame", type=int, default=1050, help="exclusive end frame")
    render.add_argument("--solid-top-k", type=int, default=90)
    render.add_argument("--edge-top-k", type=int, default=1)
    render.add_argument("--edge-candidates", type=int, default=128, help="FAISS Top-N scored by stage 2")
    render.add_argument(
        "--hybrid-binary-weight", type=float, default=HYBRID_BINARY_WEIGHT, help="stage-2 loss: MSE + w * binary mismatch"
    )
    render.add_argument(
        "--binary-candidates", type=int, default=BINARY_CANDIDATES, help="extra stage-2 candidates by Hamming distance (0 = off)"
    )
    render.add_argument("--grid", type=int, default=4, help="cells per side (4 = 16 tiles, 8 = 64 tiles)")
    render.add_argument(
        "--light",
        action="store_true",
        help="lighter stage 2 for big grids: all solid tiles, Top-64 shortlist, nprobe 48, 16 tiles x 5 angles, no shifts",
    )
    render.add_argument(
        "--solid-hold", type=int, default=None, help="frames a solid cell keeps its tile, staggered by cell (default 0; --light: 4)"
    )
    render.add_argument(
        "--bright-tiles", type=int, default=None,
        help="keep only the N cleanest neutral-white physical tiles at runtime (default off; --light: 120)",
    )
    render.add_argument(
        "--bright-tone",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="place bright solid cells outward from the edge cells, matching the colour of placed neighbours "
        "(default: on under --light when --grid > 4)",
    )
    render.add_argument(
        "--max-accuracy",
        action="store_true",
        help="the full matcher on any grid: Top-128 + 64 Hamming candidates, 48 tiles x 11 angles x 9 shifts, "
        "all solid tiles, no solid hold or colour filtering (alternative to --light)",
    )
    render.add_argument(
        "--pure-best",
        action="store_true",
        help="ablation ceiling: every cell takes its lowest-loss candidate; no uniqueness, cooldown or hysteresis",
    )
    render.add_argument("--nprobe", type=int, default=None, help="override the IVF probe count")
    render.add_argument("--stage2-tiles", type=int, default=None, help="distinct tiles scored by stage 2")
    render.add_argument(
        "--stage2-angles", type=lambda text: tuple(float(v) for v in text.split(",")), default=None,
        help="comma-separated rotations, a subset of -37.5..37.5 in 7.5 steps",
    )
    render.add_argument("--no-stage2-shifts", action="store_true", help="skip the +/-10 px window shifts")
    render.add_argument("--edge-std-threshold", type=float, default=0.1)
    render.add_argument("--edge-cooldown-scale", type=float, default=0.0)
    render.add_argument("--cooldown-frames", type=float, default=45.0)
    render.add_argument("--cooldown-penalty", type=float, default=0.045)
    render.add_argument("--hysteresis-penalty", type=float, default=0.012)
    render.add_argument("--max-hold", type=int, default=18)

    prototype = sub.add_parser("prototype", help="run the complete 3,000-tile, five-second Phase 1")
    add_common_paths(prototype)
    prototype.add_argument("--features", type=Path, default=Path("data/features.npz"))
    prototype.add_argument("--video-url", default=DEFAULT_VIDEO_URL)
    prototype.add_argument("--source-video", type=Path)
    prototype.add_argument("--output", type=Path, default=Path("output/prototype_sharp_900_1050.mp4"))
    prototype.add_argument("--samples-dir", type=Path, default=Path("output/samples_sharp"))
    prototype.add_argument("--seed", type=int, default=2025)
    prototype.add_argument("--concurrency", type=int, default=16)
    prototype.add_argument("--rate", type=float, default=8.0)
    prototype.add_argument(
        "--augment-d4",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="index all eight rotations/reflections (default: enabled)",
    )
    prototype.add_argument("--dark-views", type=int, default=1500)
    prototype.add_argument("--bright-views", type=int, default=2500)
    prototype.add_argument("--solid-top-k", type=int, default=90)
    prototype.add_argument("--edge-top-k", type=int, default=1)
    prototype.add_argument("--edge-candidates", type=int, default=128)
    prototype.add_argument("--edge-std-threshold", type=float, default=0.1)
    prototype.add_argument("--edge-cooldown-scale", type=float, default=0.0)
    prototype.add_argument("--cooldown-frames", type=float, default=45.0)
    prototype.add_argument("--cooldown-penalty", type=float, default=0.045)
    prototype.add_argument("--hysteresis-penalty", type=float, default=0.012)
    prototype.add_argument("--max-hold", type=int, default=18)
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    if args.command == "sun-camera":
        from .sun_camera import MODES as variants, ROOT as root, plan
        from .sun_camera_render import render
        from .sun_camera_review import review
        if args.layout:
            from .sun_layout import ROOT as root, plan
            variants = ("e",)
        elif args.ridges:
            from .sun_ridges import ROOT as root, plan
            variants = ("d2",)
        elif args.detail:
            from .sun_detail import ROOT as root, plan
            variants = ("d",)
        elif args.ensemble:
            from .sun_ensemble import ROOT as root, plan
            variants = ("c",)
        if args.stage in ("plan", "all"):
            plan(args.source_video)
        if args.stage in ("render", "all"):
            render(args.source_video,root,variants)
        if args.stage in ("review", "all"):
            review(args.source_video,root,mode=variants[0] if len(variants)==1 else None)
        return
    if args.command == "sun-library":
        from . import sun_library

        if args.stage in ("render", "eight"):
            if not args.source_video or not args.source_video.is_file():
                parser.error("Provide --source-video with the original local file")
            from .sun_event_render import render
            render(args.source_video, "eight" if args.stage == "eight" else "specialists")
        elif args.stage == "eight-review":
            from .sun_eight import review
            review()
        elif args.stage == "list":
            if args.limit <= 0:
                parser.error("--limit must be positive")
            for row in sun_library.clips(args.tag, length=args.frames, event=args.event, limit=args.limit):
                print(row)
        elif args.stage == "collect":
            sun_library.collect()
        elif args.stage == "index":
            sun_library.index()
        else:
            from . import sun_library_review
            if args.stage == "export":
                if not args.tag:
                    parser.error("export requires --tag")
                sun_library_review.export(args.tag,args.event,args.frames)
            elif args.stage == "preview":
                sun_library_review.preview()
            else:
                sun_library_review.review()
    elif args.command == "sun-events":
        from .sun_events import Archive, E, V

        if args.stage == "collect":
            Archive().collect()
        elif args.stage == "survey":
            from .sun_survey import survey
            survey()
        elif args.stage == "report":
            from .sun_event_report import report
            report()
        elif args.stage == "front-review":
            from .sun_fronts import review
            review()
        elif not args.source_video or not args.source_video.is_file():
            parser.error("Provide --source-video with the original local file")
        elif args.stage == "compare":
            from .sun_flow_compare import compare
            from .sun_event_metrics import evaluate
            from .sun_events import D

            evaluate(args.source_video, D.parent / "v3_d_golden_silhouette_900_1050.mp4", D,
                     report_dir=E / "baseline")
            compare(args.source_video, E, V)
        else:
            from .sun_event_render import render
            render(args.source_video, args.stage)
    elif args.command == "sun-cd":
        from .sun_cd import run

        run(args)
    elif args.command == "sun-v3":
        from .sun_v3 import run

        run(args)
    elif args.command == "sun-video":
        from .sun import render_sun

        render_sun(args.source_video, args.output_dir, args.data_dir, args.max_grid, args.start_frame, args.end_frame)
    elif args.command == "weather-video":
        from .weather import weather_video

        out = args.output_dir
        if args.full:
            from .weather_full import full_video

            if args.wall_only or not args.source_video.is_file():
                parser.error("weather --full requires an existing --source-video and does not support --wall-only")
            if out == Path("output/weather_v1"):
                out = Path("output/weather_full")
            full_video(args.data_dir, args.source_video, out)
            return
        if args.continuous:
            from .weather_long import continuous

            if args.wall_only:
                parser.error("--continuous cannot be combined with --wall-only")
            if out == Path("output/weather_v1"):
                out = Path("output/weather_30s")
            continuous(args.data_dir, args.source_video, out)
            return
        if args.scenes or args.v5:
            from .weather_scenes import generalization

            if args.wall_only:
                parser.error("scene tests cannot be combined with --wall-only")
            if out == Path("output/weather_v1"):
                out = Path("output/weather_v5" if args.v5 else "output/weather_scenes")
            generalization(args.data_dir, args.source_video, out, adaptive=args.v5)
            return
        if out == Path("output/weather_v1"):
            version = 4 if args.joint else 3 if args.flow else 2 if args.pacific else 1
            out = Path(f"output/weather_v{version}")
        weather_video(args.data_dir, args.source_video, out, wall_only=args.wall_only,
                      pacific=args.pacific, flow=args.flow, joint=args.joint)
    elif args.command == "ocean-shapes":
        from .ocean_shapes import catalogue

        catalogue(args.data_dir, args.output_dir, args.kind, args.rebuild, args.row)
    elif args.command == "ocean-video":
        if args.full or args.benchmark:
            if args.baseline_dir:
                parser.error("production mode uses the catalogues, not --baseline-dir")
            from .ocean_full import render_full

            folder = "ocean_benchmark" if args.benchmark else "ocean_full"
            render_full(args.data_dir, args.output_dir or Path("output") / folder, args.source_video,
                        benchmark=args.benchmark, resume=args.resume, backend=args.backend, encoder=args.encoder)
            return
        if args.resume or args.backend != "auto" or args.encoder != "auto":
            parser.error("--resume, --backend and --encoder require --benchmark or --full")
        from .ocean import render_ocean

        if args.continuity:
            from .ocean_continuity import render_continuity

            render_continuity(args.data_dir, args.output_dir or Path("output/ocean_v7"), args.source_video,
                              args.baseline_dir or Path("output/ocean_v6"))
        elif args.adaptive_time:
            from .ocean_time import render_adaptive

            render_adaptive(args.data_dir, args.output_dir or Path("output/ocean_v6"), args.source_video,
                            args.baseline_dir or Path("output/ocean_v5"))
        elif args.shapes or args.motion:
            from .ocean_shapes import render_shapes

            version = 5 if args.motion else 4
            render_shapes(args.data_dir, args.output_dir or Path(f"output/ocean_v{version}"), args.source_video,
                          args.baseline_dir or Path(f"output/ocean_v{version-1}"), motion=args.motion)
        elif args.detail:
            from .ocean_detail import render_detail

            render_detail(args.data_dir, args.output_dir or Path("output/ocean_v3"), args.source_video,
                          args.baseline_dir or Path("output/ocean_v2"))
        else:
            render_ocean(args.data_dir, args.output_dir or Path("output/ocean_v2"), args.source_video, args.wall_only)
    elif args.command == "mars-color":
        from .mars import render_mars

        version = next((name for name in ("quadtree_static", "quadtree", "adaptive", "terrain", "detail") if getattr(args, name)),
                       "refined64" if args.atlas else "fine")
        if args.full:
            if not args.source_video or not args.source_video.is_file():
                parser.error("--full requires an existing --source-video")
            if args.start_frame is not None or args.end_frame is not None:
                parser.error("--full cannot be combined with --start-frame or --end-frame")
            start, end = 0, source_frame_count(args.source_video)
            filename = f"mars_color_{version}_full.mp4"
        else:
            start = 900 if args.start_frame is None else args.start_frame
            end = 1050 if args.end_frame is None else args.end_frame
            filename = f"prototype_mars_color_{version}_{start}_{end}.mp4"
        output = args.output or Path("output") / filename
        samples = args.samples_dir or Path(f"output/samples_mars_color_{version}{'_full' if args.full else ''}")
        render_mars(args.data_dir, args.source_video, output, samples, start, end,
                    detail=args.detail, terrain=args.terrain, atlas=args.atlas, adaptive=args.adaptive,
                    quadtree=args.quadtree or args.quadtree_static, cycle_terrain=not args.quadtree_static)
    elif args.command == "download-geo":
        print(download_geojson(args.geojson, args.url))
    elif args.command == "scrape":
        download_geojson(args.geojson)
        asyncio.run(build_catalog(args.data_dir, args.geojson, args.limit, args.seed, args.concurrency, args.rate))
    elif args.command == "index-append":
        db = connect(args.data_dir / "catalog.sqlite3")
        since, until = plan_range(db, PRESETS[args.preset])
        db.close()
        append_features(args.data_dir, args.features, since, until)
    elif args.command == "scrape-targeted":
        download_geojson(args.geojson)
        preset = PRESETS[args.preset]
        edge_tiles = preset.edge_tiles if args.edge_tiles is None else args.edge_tiles
        province_tiles = preset.province_tiles if args.province_tiles is None else args.province_tiles
        seed = preset.seed if args.seed is None else args.seed
        if args.dry_run:
            db = connect(args.data_dir / "catalog.sqlite3")
            existing = {(z, x, y) for z, x, y in db.execute("SELECT z, x, y FROM tiles WHERE z >= 13")}
            db.close()
            plan = sample_targeted(
                ChinaProvinces(args.geojson), existing, edge_tiles, province_tiles, seed,
                preset.edge_features, preset.province_features,
            )
            print(summarize_plan(plan))
        else:
            asyncio.run(
                build_targeted_catalog(
                    args.data_dir, args.geojson, edge_tiles, province_tiles, seed,
                    args.concurrency, args.rate, preset,
                )
            )
    elif args.command == "index":
        build_features(
            args.data_dir, args.output, args.augment_d4, args.dark_views, args.bright_views, not args.no_view_cache
        )
    elif args.command == "diagnose-index":
        diagnose_catalog(args.data_dir)
    elif args.command == "download-video":
        print(download_video(args.data_dir, args.video_url))
    elif args.command == "render":
        render_clip(
            args.data_dir, args.features, args.geojson, args.source_video, args.output, args.samples_dir,
            args.start_frame, args.end_frame, args.solid_top_k, args.edge_top_k, args.edge_candidates,
            args.edge_std_threshold, args.edge_cooldown_scale, args.cooldown_frames,
            args.cooldown_penalty, args.hysteresis_penalty, args.max_hold, args.hybrid_binary_weight,
            args.binary_candidates, args.grid, args.light, args.nprobe, args.stage2_tiles, args.stage2_angles,
            (0,) if args.no_stage2_shifts else None, args.solid_hold, args.bright_tiles, args.bright_tone,
            args.max_accuracy, args.pure_best,
        )
    elif args.command == "prototype":
        download_geojson(args.geojson)
        asyncio.run(build_catalog(args.data_dir, args.geojson, 3000, args.seed, args.concurrency, args.rate))
        build_features(args.data_dir, args.features, args.augment_d4, args.dark_views, args.bright_views)
        source = args.source_video or download_video(args.data_dir, args.video_url)
        render_clip(
            args.data_dir, args.features, args.geojson, source, args.output, args.samples_dir,
            900, 1050, args.solid_top_k, args.edge_top_k, args.edge_candidates, args.edge_std_threshold,
            args.edge_cooldown_scale, args.cooldown_frames, args.cooldown_penalty,
            args.hysteresis_penalty, args.max_hold,
        )


if __name__ == "__main__":
    main()
