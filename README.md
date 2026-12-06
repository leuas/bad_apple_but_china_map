# Bad Apple!! — China Satellite Match

An end-to-end Python pipeline that recreates **Bad Apple!!** at 30 fps with a 4×4 grid of real satellite tiles whose centers lie inside China. The 1920×1080 composite includes the source frame, an orange descriptor-difference map, a China Albers radar, and live geographic/match statistics.

## Phase 1 preview

[Watch or download the five-second 1920×1080 prototype](output/prototype_900_1050.mp4)

![Prototype frame 974](output/samples/frame_00974.png)

## Phase 1 (the current stopping point)

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
python -m badapple_china.cli prototype
```

This resumably acquires exactly 3,000 candidate XYZ tiles, samples elevation, builds the index, downloads the source with `yt-dlp`, and produces:

- `output/prototype_900_1050.mp4` — frames 900–1049, exactly five seconds
- `output/samples/frame_*.png` — five inspection frames
- `data/catalog.sqlite3` — resumable metadata and geographic tags
- `data/features.npz` — globally stretched 16×16 descriptors and matching metadata

Stop here and inspect the five PNGs and clip. Do **not** start Phase 2 until contrast, cooldown, and HUD are approved.

## Individual stages

```bash
python -m badapple_china.cli download-geo
python -m badapple_china.cli scrape --limit 3000 --rate 8 --concurrency 16
python -m badapple_china.cli index
python -m badapple_china.cli download-video
python -m badapple_china.cli render --source-video data/bad_apple_source.mp4
```

Use `python -m badapple_china.cli <command> --help` for all controls. In particular, `render` exposes top-K, cooldown, hysteresis, and maximum hold. A local source can be supplied with `prototype --source-video /path/to/video` if YouTube requires cookies in your region.

## How it works

1. Province-level WGS-84 boundaries come from Aliyun DataV's China administrative-boundary GeoJSON. A deterministic sampler keeps every tile center inside one of those province geometries. Seventy-two percent of proposals target high-contrast coastlines, Qinghai/Namtso/Poyang lakes, Taklamakan edges, and Tianshan/Tibet glaciers; the remainder provides country-wide coverage.
2. Esri World Imagery uses public XYZ-equivalent REST tiles at zoom 10–12. `aiohttp` requests are globally rate-limited, retried with backoff, atomically cached, and recorded in WAL-mode SQLite. Re-running `scrape` resumes incomplete/error rows.
3. AWS Open Data Terrarium elevation tiles are cached at zoom 8 and sampled at each satellite tile center. Terrarium decoding is `R*256 + G + B/256 - 32768` metres.
4. Every satellite image is converted to grayscale and Lanczos-downsampled to 16×16. One shared 2nd–98th percentile stretch is applied to the entire library and incoming video patches. Matching uses FAISS when installed and a memory-bounded NumPy exact search otherwise.
5. Each of the 16 cells samples among top-K candidates. A global recent-use cooldown discourages repetition, hysteresis discourages edge strobe, and a maximum hold forces static black/white regions to rotate.
6. Python produces complete RGB frames and writes them directly to FFmpeg stdin. FFmpeg takes the matching time slice of the original audio as its second input.

## Phase 2 (only after visual approval)

The same catalog is extended in place; no completed downloads are repeated:

```bash
python -m badapple_china.cli scrape --limit 60000
python -m badapple_china.cli index
python -m badapple_china.cli render \
  --source-video data/bad_apple_source.mp4 \
  --start-frame 0 --end-frame 6570 \
  --output output/bad_apple_china_full.mp4
```

Set the final end frame from `ffprobe` rather than assuming `6570` for a different source upload.

## Data sources and operational notes

- Imagery: [Esri World Imagery](https://www.arcgis.com/home/item.html?id=10df2279f9684e4a9f6a7f08febac2a9). The rendered HUD retains source attribution. Respect Esri's service terms and keep the configured request rate conservative.
- Elevation: [AWS Open Data Terrain Tiles](https://registry.opendata.aws/terrain-tiles/), Terrarium encoding.
- Boundaries: [DataV GeoAtlas](https://datav.aliyun.com/portal/school/atlas/area_selector), `100000_full.json`.
- Source video: configured YouTube URL downloaded by `yt-dlp`; rights remain with its creators/rightsholders.
- All geographic input and catalog coordinates are WGS-84. Only HUD drawing is projected to a China-centered Albers equal-area CRS.

FAISS is optional because current Python versions may not have a wheel. On a supported interpreter, install `pip install -e '.[faiss]'`; output behavior is otherwise identical apart from speed and tiny nearest-neighbor tie differences.
