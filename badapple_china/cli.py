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
from .render import render_clip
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


def add_common_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--geojson", type=Path, default=Path("data/china_provinces.geojson"))


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="badapple-china",
        description="Render Bad Apple!! with a 4x4 grid of real satellite tiles from China.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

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
    args = make_parser().parse_args()
    if args.command == "download-geo":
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
