# Bad Apple!! — China Satellite Match

An end-to-end Python pipeline that recreates **Bad Apple!!** at 30 fps with a 4×4 grid of real satellite tiles whose centers lie inside China. The 1920×1080 composite includes the source frame, an orange descriptor-difference map, a China Albers radar, and live geographic/match statistics.

## Prototype progression (frames 900–1049)

| Version | Library | Avg Match | Clip |
| --- | --- | --- | --- |
| Baseline | 3,000 tiles | — | [video](output/prototype_900_1050.mp4) |
| Sharp matcher | 3,000 tiles, D4 | — | [video](output/prototype_sharp_900_1050.mp4) |
| Strict 60k | 60,000 tiles, 65k descriptors | 92.1% | [video](output/prototype_60k_900_1050.mp4) |
| Shifted crops | 60,000 tiles, 500k descriptors | **95.2%** | [video](output/prototype_crops_900_1050.mp4) |
| IVF-SQ + re-rank | 60,000 tiles, 1.19M descriptors | 94.5% | [video](output/prototype_ivf_900_1050.mp4) |
| S-curve + texture filter | same index, textureless solids removed | 94.5% (MAE-based) | [video](output/prototype_scurve_900_1050.mp4) |
| Raw imagery + exact L2 | same library, chroma-filtered solids, no color grade | **97.2%** (binary, T=118) | [video](output/prototype_raw_900_1050.mp4) |
| Authentic: artifact filters + 2-stage rotation (current) | 23,640 tiles, 1.15M descriptors, 35–205 target | **97.6%** (binary, T=120) | [video](output/prototype_authentic_900_1050.mp4) |

| Raw imagery | Authentic (current) |
| --- | --- |
| ![Raw frame 974](output/samples_raw/frame_00974.png) | ![Authentic frame 974](output/samples_authentic/frame_00974.png) |

Match % through the S-curve build is MAE-based; the raw build reports binary silhouette agreement at one fixed grayscale threshold, so the two are not directly comparable.

## Phase 1 (the current stopping point)

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
python -m badapple_china.cli prototype
```

This resumably acquires exactly 3,000 candidate XYZ tiles, samples elevation, builds the index, downloads the source with `yt-dlp`, and produces:

- `output/prototype_sharp_900_1050.mp4` — frames 900–1049, exactly five seconds
- `output/samples_sharp/frame_*.png` — five inspection frames
- `data/catalog.sqlite3` — resumable metadata, province tags, elevation, and JPEG BLOBs
- `data/features.npz` — filtered, fixed-luminance 16×16 descriptors and matching metadata

Stop here and inspect the five PNGs and clip. Do **not** start Phase 2 until contrast, cooldown, and HUD are approved.

## Individual stages

```bash
python -m badapple_china.cli download-geo
python -m badapple_china.cli scrape --limit 3000 --rate 8 --concurrency 16
python -m badapple_china.cli scrape-targeted --rate 30 --concurrency 32   # optional: ~6,800 z13-16 edge/missing-province tiles
python -m badapple_china.cli index --augment-d4
python -m badapple_china.cli download-video
python -m badapple_china.cli render --source-video data/bad_apple_source.mp4
```

`scrape-targeted` appends rows to the existing catalog (never touching old ones), records its plan in the `metadata` table, and resumes from that plan when re-run. `--dry-run` prints the plan. It honours `HTTP_PROXY`/`HTTPS_PROXY`. `--preset shanxi` adds a 380-tile Shanxi top-up as a second recorded batch. Afterwards `index-append --preset shanxi` adds just those tiles' edge and neutral-white views (with their stage-2 patches) to `data/features.npz` in seconds; a full `index` rebuild is only needed after changing the extraction rules.

`render --grid 8 --light` renders 64 tiles per frame (128 px cells) with a lighter stage 2 (all solid tiles, Top-64 shortlist, `nprobe` 48, 16 tiles × 5 angles, no shifts), a runtime-cleaned neutral-white pool (`--bright-tiles`, default 120 under `--light`: drops strong-chroma and blotchy-cloud views, then ranks by distance from luma 205, chroma and pixel std; every frame still shows distinct tiles) with neighbour tone matching (`--bright-tone`, on under `--light` when `--grid > 4`: bright cells are placed outward from the edge cells and pick the tile whose mean RGB is closest to their placed neighbours) and staggered solid persistence (`--solid-hold`, default 4 under `--light`). `--grid 4` without `--light` is the default and unchanged.

Use `python -m badapple_china.cli <command> --help` for all controls. `render` exposes separate solid/edge Top-K values, edge classification, cooldown, hysteresis, and maximum hold. D4 augmentation is enabled by default and can be disabled with `--no-augment-d4`. A local source can be supplied with `prototype --source-video /path/to/video` if YouTube requires cookies in your region.

## How it works

1. Province-level WGS-84 boundaries come from Aliyun DataV's China administrative-boundary GeoJSON. A deterministic sampler keeps every tile center inside one of those province geometries. Seventy-two percent of proposals target high-contrast coastlines, Qinghai/Namtso/Poyang lakes, Taklamakan edges, and Tianshan/Tibet glaciers; the remainder provides country-wide coverage.
2. Esri World Imagery uses public XYZ-equivalent REST tiles. The 60k sampler uses zoom 11–13 with exact 60% shore/coast/island, 20% dark water/forest, and 20% snow/salt/desert weighting while guaranteeing all 34 provinces. `aiohttp` requests are globally rate-limited, retried with backoff, atomically cached, and recorded as JPEG BLOBs in WAL-mode SQLite. Re-running `scrape` resumes incomplete/error rows.
3. AWS Open Data Terrarium elevation tiles are cached at zoom 8 and sampled at each satellite tile center. Terrarium decoding is `R*256 + G + B/256 - 32768` metres.
4. Every satellite tile contributes its full view plus, when `p05 < 70` or `p95 > 165`, nine 160×160 shifted crops (offsets 0/48/96). Each raw 16×16 grayscale view is classified: solid-dark (`mean < 60`, `std < 30`), solid-bright (`mean` 170–232, `std < 32`, RGB channel spread `< 26`), or edge (`p95 − p05 > 65`). Source artifacts are filtered on the native-resolution crop before indexing: views with >15% of pixels ≥248 or ≤6, tiles with a pure black/white nodata strip, views with Laplacian variance <12 (blurry/featureless), straight 1–2 px mosaic seams spanning ≥45% of a row, column, or 45° diagonal (stage-2 windows are checked in the tile frame before rotation, so a seam cannot reappear as an oblique line), and solid views with texture `std < 4`. The index keeps the 1,500 solid-dark views nearest a 35 mean, up to 2,500 neutral solid-bright views nearest 205 (1×), and every artifact-free edge view expanded 8× by D4. Descriptors are raw `[0, 255] → [0, 1]`; satellite pixels are displayed unmodified (crop / resize / rotate / flip only).
5. The Bad Apple silhouette is mapped to `[35, 205]` before matching so textured terrain beats blown-out whites and crushed blacks. Solid target cells use 90 distinct physical Top-K candidates from an exact flat index, with cooldown and a maximum hold. Edge target cells take the Top-128 from a FAISS `IndexIVFScalarQuantizer` (QT_8bit, 1024 lists, nprobe 128) (optionally united with the Top-N by Hamming distance from an exact `IndexBinaryFlat(256)`; `--binary-candidates`, off by default because it changed Match by <0.02 points), then score each candidate at 32×32 on windows cut from the full 256 px parent tile at 11 rotations (−37.5°…+37.5°, 7.5° steps) and ±2 patch-pixel (about ±10 px) shifts, with `MSE + 0.22 × binary mismatch`. Edge cells are assigned hardest-first so no physical tile repeats within a frame (solid cells avoid every tile already taken); no cooldown is applied to edges. HUD MATCH % and the orange Pixel Difference panel use one fixed grayscale threshold, `T = 120`.
6. Python produces complete RGB frames and writes them directly to FFmpeg stdin. FFmpeg takes the matching time slice of the original audio as its second input.

## Phase 2 (only after visual approval)

The same catalog is extended in place; no completed downloads are repeated:

```bash
python -m badapple_china.cli scrape --limit 60000
python -m badapple_china.cli index --augment-d4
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

FAISS CPU is installed as a required dependency; the production index uses exact `IndexFlatL2` search.
