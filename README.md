# Bad Apple!! — China Satellite Match

An end-to-end Python pipeline that recreates **Bad Apple!!** at 30 fps with a 4×4 grid of real satellite tiles whose centers lie inside China. The 1920×1080 composite includes the source frame, an orange descriptor-difference map, a China Albers radar, and live geographic/match statistics.

## Mars colour previews

After installing the dependencies below, run `python -m badapple_china.cli mars-color --quadtree-static` from the repository root with `curl` and FFmpeg on PATH. This generates a five-second preview from the bundled China clip. Generated Mars videos, samples and summaries stay local under `output/`.

`python -m badapple_china.cli mars-color --quadtree-static` keeps the adaptive grid and gutters below. Terrain selection depends on the local silhouette, not the frame number or which crops other cells have claimed. Large solid candidates are checked at native resolution to reduce bright holes in dark regions. The same crop can appear in multiple locations.

To render an entire local video instead of the bundled five-second inset, use:

```bash
python -m badapple_china.cli mars-color --quadtree-static --full --source-video data/bad_apple_source.mp4
```

`--full` counts decoded frames at 30 fps and writes `output/mars_color_quadtree_static_full.mp4`. It cannot be combined with explicit frame bounds. Both quadtree modes show an already-selected terrain crop in the sidebar without forcing a named crater or drawing a highlight on the mosaic.

### 1080p quadtree — 1×1 to 64×64

`python -m badapple_china.cli mars-color --quadtree` starts with the whole 1280×960 mosaic as one tile. Only regions containing both silhouette tones split into quadrants, down to 20×15 pixels. When a boundary leaves, uniform siblings merge back into one continuous Viking crop. The split depends on shape, not motion: stationary contours still retain detail. Large crops stay fixed while smaller ones refresh in staggered groups.

Each manifest entry is `[left, top, right, bottom, x, y, t]`. The first four numbers are the exclusive-end box relative to the mosaic origin. Crop that size at Viking `(x,y)`, mirror horizontally if `t >= 4`, then rotate counterclockwise by `(t % 4) * 90°`. Each tile gives up one pixel on each side for a 2 px shared gutter. Dark IoU is measured before gutters and encoding.

### 4K atlas — adaptive and strict

`python -m badapple_china.cli mars-color --adaptive` keeps each uniform 320×240 cell intact. A cell containing both silhouette tones splits into four 160×120 crops, then rejoins when the boundary moves away. Each crop is a single piece of Viking imagery. The internal 4 px gutters trim 2 px from each adjoining crop; there are no smaller hidden subdivisions. Each of the 64 entries in the `cells` manifest contains one or four `[x,y,t]` records in row order. Scores measure terrain before drawing gutters.

Both 4K modes refine the 48 nearest candidates at 32×24 with 25 whole-window shifts, scoring luminance error and silhouette mismatch.

`python -m badapple_china.cli mars-color --atlas` renders 3840×2160. All 64 cells, including those crossing the silhouette, are single continuous Viking map crops separated by 4 px gutters. No within-cell compositing, scaling or grading is applied. The matcher compares the **whole** shape in each edge cell against landscape and portrait crops, reserving distinct centres for the hardest cells first. White dots on the flat map mark base locations and orange dots mark edge tiles. The ring, globe and close-up locate the highlighted cell.

The renderer saves a lossless PNG and JSON manifest for frame 944 (or the first frame if 944 is outside the interval). Each entry in `crops[row][col]` gives `[x, y, t]`. Starting at `(x, y)` on the original JPEG, crop 320×240 for even `t` or 240×320 for odd `t`, mirror horizontally if `t >= 4`, then rotate counterclockwise by `90 * (t % 4)` degrees with expansion. Compare with the PNG, not the lossy H.264 stream. The manifest includes the JPEG URL and SHA-256.

### Changing terrain and contour detail

`python -m badapple_china.cli mars-color --terrain` keeps the 4:3 contour pass below but favours warm, textured terrain. Each base cell cycles through four pairs of real dark/light crops, changing every 12 frames with staggered phases. Only 5–6 base cells are scheduled to refresh per frame. The 100,000 candidates include 512 base crops, 13 named sites and 99,475 contour patches.

Once per second the renderer selects a named crater for each tone with a fully uniform cell. A crater moves or drops out if the silhouette reaches its cell. The sidebar magnifies an actual cell, with its row-major number and a globe centred on its coordinates from the [IAU/USGS Gazetteer of Planetary Nomenclature](https://planetarynames.wr.usgs.gov/SearchResults?Feature+Type=9_Crater%2C+craters&Target=20_Mars&pageSize=5000). Only the locator globe has simulated lighting. The extra relief trades some dark-region overlap for more visible geology (96.94% vs 98.84% dark IoU on this clip).

Run `python -m badapple_china.cli mars-color --detail` to keep the source's 4:3 proportions. This is **not** a strict 64-tile render. Each of the 8×8 base cells has a fixed dark and light 128×96 terrain crop. Uniform areas retain the same terrain across frames. Along the silhouette, mixed 16×16 squares are matched independently against 99,872 smaller Viking crops using all eight rotations/reflections. The map marks active base crops in white and contour crops in orange. No brightness grading or source pixels are applied to the mosaic.

`DARK IoU` measures the intersection divided by the union of the source and mosaic dark regions (thresholds 128 and 105 respectively) at 1024×768 before display resizing and encoding. It excludes correct white background pixels and is **not** the `MATCH` percentage below.

### Strict 64-tile mode (default)

The 100,000 crops have distinct positions on the same map, not necessarily disjoint footprints. The index keeps 384 dark and 384 bright crops and uses the remaining 99,232 for edges. Only edge descriptors are expanded eight ways. At this size FAISS switches from exact flat search to IVF-SQ8 for edge retrieval.

The fine pass scores the top 128 edge candidates at 11 rotations (−37.5° to +37.5° in 7.5° steps). For the best 32 distinct crops it also tries ±8 native pixels and zero on each axis at the best angle and its neighbours. It scores 32×32 previews by normalized MSE + 0.10 × binary mismatch. Rotated previews are cached on demand; the final 128×128 cells sample the original RGB map at the winning positions, without zoom or black corners. The map and distances use the shifted centres. On these 150 frames, binary agreement in edge cells rose from 94.63% to 96.92%.

After installing the Python dependencies below, run from the repository root with `curl` and FFmpeg on PATH:

```bash
python -m badapple_china.cli mars-color
```

This downloads and verifies the [USGS Viking MDIM 2.1 colour mosaic](https://astrogeology.usgs.gov/search/map/mars_viking_colorized_global_mosaic_232m) (NASA Ames / USGS, **1 km/px JPEG** derivative, 35 MiB) in `data/mars/`. The publisher combined Viking colour with MDIM terrain detail. The renderer uses the published RGB pixels without grading. It scans overlapping 128×128 crops outside the polar tips and indexes 16×16 luminance descriptors. `MATCH` measures binary agreement on the rendered RGB grid reduced to 16×16 per cell before video encoding (threshold 105, target 60–150), not full-resolution pixel accuracy or a direct comparison with the China scores.

The default input is the original-frame inset and audio of the bundled `prototype_authentic_900_1050.mp4`, so the available interval is `[900, 1050)`. To use a full local source instead, pass `--source-video path/to/source.mp4 --start-frame 900 --end-frame 1050`. Use `--output` and `--samples-dir` to keep alternate renders separate.

The map shows crop centres; the ring highlights the highest-contrast target cell (numbered from 1 in row-major order). `KM TRAVELLED` sums centre-to-centre changes for each cell on a sphere of radius 3,389.5 km. No Earth catalog or elevation data is used.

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
