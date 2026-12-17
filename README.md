# Bad Apple!! — China Satellite Match

An end-to-end Python pipeline that recreates **Bad Apple!!** at 30 fps with a 4×4 grid of real satellite tiles whose centers lie inside China. The 1920×1080 composite includes the source frame, an orange descriptor-difference map, a China Albers radar, and live geographic/match statistics.

## V5-E — one nonuniform layout for the full five-second preview

Requires the completed V5-D2 experiment, the same local video and cached AIA observations. No download.

```bash
python -m badapple_china.cli sun-camera all --layout --source-video "$source_video"
```

`output/sun_v5e/` contains the HUD master `e.mp4`, `e/main.mp4`, `layout.png`, the D2 vs E `comparison.mp4`, `details.mp4` (original and decoded closeups at 10 fps), `paths.mp4` and `report.json`. As with V5-B, use `plan`, `render` or `review` to run individual stages. Planning and rendering refuse to overwrite finished work.

The planner ranks the 8×8 reference cells by thin features and decoded D2 errors over frames 900–1049. It merges quiet 2×2 groups only if their mean and peak foreground coverage are low. It spends the recovered budget and up to 100 total tiles on fixed 80×60 cells. Unchanged 160×120 cells retain D2's original observations, cuts and poses. Each new 320×240 background cell holds one observation sequence throughout. Each small cell gets its own timeline. New simultaneous crops cannot repeat the same date and base field, even at different times. No seams appear or disappear.

`plan.json` stores `[col,row,span]` in 20×15 layout units. The order is the cell ID. In `e/frames.jsonl`, each `camera.affine` maps the actual local tile coordinates to 2048-wide detector coordinates. Paths use the 160×120 reference coordinate system; multiply translations by tile width / 160 for output pixels. For the detail comparison both sets of gutters are excluded. Compare `replacement_area` alongside raw cut counts: the layouts have different numbers and sizes of cells.

## V5-D and D2 — fine contours, still 64 cells

Run after V5-C using the same local source and 171 Å archive:

```bash
python -m badapple_china.cli sun-camera all --detail --source-video "$source_video"
python -m badapple_china.cli sun-camera all --ridges --source-video "$source_video"
```

The first command writes `output/sun_v5d/` (`d.mp4`, `d/main.mp4`), the second uses that plan and writes `output/sun_v5d2/` (`d2.mp4`, `d2/main.mp4`). The `plan`, `render`, `review` stages can also be run separately. Each `comparison.mp4` and `details.mp4` uses **V5-C** as the reference. The latter shows the original and two decoded panels at 10 fps; all annotations are outside the rendered mosaic. `paths.mp4` shows real and camera-only motion separately.

D scores continuous tracks on 64×48 target descriptors using a 1024-wide observation pyramid level. Thin strokes and gaps receive extra weight. The fit regularizes velocity and acceleration over the entire trajectory, and enforces the same pose limits as B3. A neighboring brightness reference, highlight penalty and texture preference rank candidate **shots**, never modify RGB. The baseline is always feasible. Whole-shot joins can span up to four adjacent takes and 60 frames; a bad join is rejected rather than forced.

D2 searches for bright ridges and dark channels using signed center-surround descriptors from additional spatial and time samples of the same archive. It reopens difficult takes only. Within long high-error takes, rapid target changes may propose additional cuts with a minimum duration of four frames and an edit penalty. Neither pass subdivides a cell. The 64×48 and 16×12 arrays are for candidate scoring only.

`report.json` includes the definitions of decoded thin-feature agreement, interior highlights, adjacent brightness differences, and the status of each weak V5-C interval. Thin-feature agreement measures pixel classifications, **not** how many fingers are recognizable; inspect the slow comparison before choosing a version.

## V5-C — coordinated motion, fixed 8×8

Requires the original video and completed V5-A/B3 experiments below. No new downloads.

```bash
python -m badapple_china.cli sun-camera all --ensemble --source-video "$source_video"
```

`--ensemble` selects `output/sun_v5c/` for the same `plan`, `render`, and `review` stages. Start with `comparison.mp4` (B3 left, C right), `c/main.mp4`, `merges.mp4` (all joined windows at 10 fps, orange marks the old cuts), and `paths.mp4` (source, time-only, camera-only and combined motion). `c.mp4` is the five-second HUD master.

The planner keeps B3 as a feasible starting point. It compares successive observations **through the same pose** before rewarding sustained structure change, discounts camera-dominated tracks and penalizes exposure spikes. These are selection scores only. Candidates must stay close to B3's whole-shot shape cost. Four-connected neighbors share target motion only with supported, similarly directed contours; the planner does not recognize body parts. Three alternating sweeps optimize each cell's complete edit sequence against its neighbors' proposed screen flow. B3 cuts can be removed, never added or shifted. A merge joins up to three shots within 36 frames, including at least one of seven frames or fewer, using one uninterrupted observation clock.

`report.json` compares against the unmodified B3 movie. `neighbors.matched` measures identical neighboring tile/time pairs on both **decoded** outputs, excluding weak flow and cut-crossing triples. Opposed means more than 90° apart. Check `c/attribution.json` separately: improved screen-flow agreement is not evidence of intrinsic solar motion. The V5-B coordinate, camera and attribution conventions below also apply here.

## V5-B — continuous camera, fixed 8×8

Requires the V5-A files below, the same motion index and the original local MP4. No network access or additional packages required.

```bash
python -m badapple_china.cli sun-camera all --source-video "$source_video"
```

`plan`, `render` and `review` are also individual stages. Planning and rendering refuse to replace completed experiments. Review regenerates derived comparisons and reports only. All outputs live under `output/sun_v5b/`. The shared raster pass groups jobs by exposure, using about 2.1 GiB of temporary memory-mapped files.

* B1 reuses the V5-A edit points, searches separate limb and non-limb indices, and fits a constant-velocity translation to each whole shot. B2 keeps B1's exposures and cuts but also fits small changes of angle and isotropic zoom. The fixed mirror may differ between shots, never during one.
* B3 additionally searches cubic trajectories and fits target contour velocities after estimating natural drift. Dynamic programming can join up to three adjacent V5-A shots (at most 26 frames for a merge, including a shot of at most eight frames). It can also keep the previous solution. The search is approximate, not an exhaustive optimum. Background and near-uniform holds preferentially retain V5-A framing.
* Travel is limited to 4 output pixels/frame, or 8 for a rapid silhouette change, with acceleration at most 1.25 pixels/frame². Relative angle stays within ±7.5° and changes by at most 1°/frame. Zoom stays in [0.9, 1.1], with native-to-output magnification at most 1.25. Every sampled footprint must pass the event mask and border checks. These masks reject persistently black regions, not all possible scientific data defects.

Each `b*/frames.jsonl` row has 64 parallel `crops`, `events`, `ids`, and `camera` entries. Crops give destination edges, **base** native x/y/width, event-local exposure index and D4. The exact inverse map `camera.affine = [a,b,c,d,e,f]` takes output tile edge coordinates `(u,v)` to native `(a*u+b*v+c,d*u+e*v+f)` including mirror. Zero poses use the V5-A crop plus Lanczos, moving poses use Pillow bicubic sampling. Shot offsets are zero-based, half-open from frame 900; `shots.json` uses 1024-space base rectangles and paths `[dx,dy,angle_deg,zoom]` in base screen pixels. `catalog.json` maps event/index to UTC, JPEG, URL and SHA-256.

`report.json` compares all four versions with a common decoded optical-flow method, including a matched-support subset. `visual.json` measures the decoded HUD mosaic; a continuation is a single tracked shot and clock, not necessarily a fixed view. For `attribution.json`, let A be the previous tile, H the current observation with the previous pose, B the current tile. Measure |H−A| and |B−H| separately. Their magnitudes need not add to |B−A|; the reported shares split the actual delta in their ratio per pixel, with all changes at cuts assigned to switching. This is a diagnostic convention, not a physical decomposition. `mostly_static_texture` flags camera-dominant shots with less than one luma unit of mean solar change. `paths.mp4` shows both frozen-time and locked-camera controls at 10 fps; `camera_ab.mp4` holds B3 exposures and cuts fixed while toggling tracking.

## Strict 8×8 Sun wall

After building the motion library below, run:

```bash
python -m badapple_china.cli sun-library eight --source-video "$source_video"
python -m badapple_china.cli sun-library eight-review
```

`output/sun_8x8/eight.mp4` is a separate 900–1049 preview. Every frame uses exactly 64 fixed 160×120 rectangles. No quadtree, subdivision or interior stitching. Each rectangle is one crop from one observation, trimmed by a pixel along each side. `eight-review` verifies all 150 layouts and exports `main.mp4` and a comparison with the existing `output/sun_motion_library/specialists.mp4`.

Instead of deciding every frame, each cell gets a timeline of shots minimizing shape variance plus a cut cost. A shot lasts at least four frames; there is no maximum hold within the preview. Adjacent, co-moving contour samples share a direction estimate. The surrounding change in foreground area guides a soft material preference, not semantic identification of body parts. Short front detections seed larger real fields of view, at least 128 native pixels wide. Candidate shots must fit entirely inside a single observation sequence. `eight/shots.json` records zero-based cell, half-open preview offsets, action preference, chosen pool and region motion. `frames.jsonl` records actual source geometry, IDs and per-frame vectors.

## Seven solar motion pools — searchable 171 Å video library

Requires the event cache and V4-D (`fronts`) below. All sources are NASA/SDO/AIA 171 Å false-colour observations from Helioviewer. New event references: [June 2011 eruption and fallback](https://svs.gsfc.nasa.gov/3839/), [September 2017 limb event](https://svs.gsfc.nasa.gov/4491/). The old eight-hour June listing was decimated. Two-hour listings give two usable June windows that are **never joined**. The additional 36 s August 2012 sequence partly overlaps the original 72 s sequence; the cache reuses matching observation IDs.

```bash
python -m badapple_china.cli sun-library collect
python -m badapple_china.cli sun-library index
python -m badapple_china.cli sun-library list --tag return --limit 5
python -m badapple_china.cli sun-library export --tag filament --event 20120831-fast --frames 12
python -m badapple_china.cli sun-library preview
python -m badapple_china.cli sun-library render --source-video "$source_video"
python -m badapple_china.cli sun-library review
```

`data/sun/events/motion_library/clips.sqlite` contains one row per tag and window, not independent MP4 copies. `event` and zero-based `start` address `catalog.json`; take the next `frames` consecutive exposures. `(x,y,width)` is a fixed 4:3 rectangle in **2048 px JPEG coordinates**. `export` writes the best candidate matching the filters and a JSON sidecar. Scores are relative within a tag. Overlapping windows, repeated tags and cadences are not independent physical events.

| Tag | Visual selection, not a physical diagnosis | Intended use |
|---|---|---|
| `filament` | August 2012 filament event sector, moving intensity boundary | appearance / sweeping gestures |
| `outflow` | Near the limb, outward crossing-time gradient | hair / skirt edges |
| `return` | Inward propagation during June 2011 fallback interval | descending / retracting contours |
| `dimming` | Propagating fall in mean Y of more than 30 | disappearance |
| `expansion` | Repeated, supported positive optical-flow divergence | expanding shapes |
| `loops` | Stable bright textured patches with low clipping | figure interior |
| `corona` | Faint textured fields outside the disk | dark background |

The first four pools contain 5–12-frame fronts; the other three cover 24–150-frame fields. Tags describe **candidate** motion: propagation of light or a dark feature does not establish plasma trajectory or magnetic topology. The 12 fps `output/sun_motion_library/library.mp4` shows 60 successive observations of a wider fixed field for each exemplar. Gold bars mark indexed intervals. `library.json` gives the exact crops and observation IDs.

`specialists.mp4` is a 150-frame controlled test, not a full MV. Keep V4-D's grid and previous front replacements locked. Search the four short pools for additional whole-run joins, leaving the longer interior and background tracks alone. `comparison.mp4` shows V4-D on the left and the new result on the right. `specialists/closeups.mp4` slows down five edited cells. `specialists/transitions.json` counts all detected transitions in the decoded result, including inherited ones. `specialists/fronts.json` lists only newly changed windows. As in previous modes the held clips and all color pixels are real observations, not motion-compensated imagery.

## Fast solar fronts — five-second V4-C follow-up

```bash
python -m badapple_china.cli sun-events fronts --source-video "$source_video"
python -m badapple_china.cli sun-events front-review
```

Requires the existing V4-C manifest, movie and event bank. `output/sun_v4/fronts.mp4` replays the same grid and clocks except where a **single fixed crop** can replace two or more complete runs. Search every possible start within one event for 5–12 consecutive samples. Fit crossing time versus location to reject simultaneous flashes, then match a sequence of spatial patterns with fixed reflections, not reversed playback. Reserve non-overlapping time ranges per destination and restrict simultaneous reuse of the same source neighbourhood. Counts in `fronts/fronts.json` include overlapping windows, not unique eruptions.

`front-review` checks that no new cuts or grid changes were introduced. It writes `fronts/transitions.json` using the V4 source and decoded brightness criteria, the music-backed `main.mp4`, and magnified decoded cell comparisons (`examples.png`, `closeups.mp4` at 10 fps for inspection). Crossing-time fits detect apparent motion of an intensity boundary, not a measurement of plasma speed.

## Sun V3-E / V4 — event bank and image-plane motion

Requires the earlier V3 `motion` cache, V3-D render and local 30 fps original. These are **preview experiments only**. From the project root, using the existing Python environment:

```bash
source_video="/path/to/original.mp4"
python -m badapple_china.cli sun-events collect
python -m badapple_china.cli sun-events survey
for stage in e1 e2 e3 e4 e4_short a b c compare; do
  python -m badapple_china.cli sun-events "$stage" --source-video "$source_video" || break
done
python -m badapple_china.cli sun-events report
```

Rendered directories are protected against accidental rerenders. `collect` resumes validated JPEGs under `data/sun/events/`, with a 3.6 GB archive ceiling and 5 GB free-space floor. It reads time listings and requests actual 2048 px colour derivatives of 4096 px observations by ID (not enlarged 1024 px images). See [SDO attribution terms](https://sdo.gsfc.nasa.gov/gallery/copyright) and [Helioviewer](https://api.helioviewer.org/docs/v2/api/index.html). All footage is **NASA/SDO/AIA 171 Å false colour**. Event references:

- [2012-08-31 filament](https://svs.gsfc.nasa.gov/11095), [2017-09-06 X9.3](https://science.nasa.gov/svs/a-powerful-sequence-of-flares-start-september-2017/)
- [2024-05-10 X3.9](https://svs.gsfc.nasa.gov/5286), [2024-05-14 X8.7](https://svs.gsfc.nasa.gov/14592/), [2024-10-03 X9.0](https://svs.gsfc.nasa.gov/14701/)

The two May flares are separate events from the same active region, not two unrelated solar regions. Reject the decimated June 2011 listing. Each event uses an independent regular UTC grid (72 or 144 s, nearest exposure within 18 s; additional step tolerance in `sun_events.clock`). These are sampled time series, not every detector exposure. A discontinuity fails acquisition rather than silently crossing a gap. `survey` uses fixed fields, and reuses the V3 four-speed control. `survey.json` records measured brightness, saturation, structural changes and temporal second differences. The latter is a jump proxy, not an instrument noise measurement.

- `output/sun_v3_e/`: E1 replays D's exact boxes and IDs at double spatial resolution. E2 uses all five events at nominal 288 s, E3 uses May 10 at 144 s, both reduced to 1024 for display. Windows and starts differ, so only E1 strictly isolates resolution. E4 uses all five at 2048 with their event-specific cadences. E1–3, E4_short and V4-A/B run on `[932,956)` with a fresh grid; E4 and V4-C use `[900,1050)`.
- `output/sun_v4/`: A reranks by motion, B searches for natural luminance transitions, C also scores motion coherence between neighbors. The V3-D matching geometry is normalized to 1024. Retrieval and confidence analysis use 512-wide luma, while displayed crops come from the actual RGB disks via a bounded LRU. Manifest `events`, `ids`, `resolutions` and `flow` parallel `crops`. Positions are in display-source pixels and `index` refers to the matching `catalog.json` event. The HUD clock is specific to the detail inset.
- Target flow measures **contour-normal** displacement, not tangential motion inside a flat silhouette. Flow on transformed 16×12 source samples is robust Lucas–Kanade over two successive intervals. Contrast, conditioning, residual and temporal agreement gate the estimate. No registration or optical warping is applied. The vectors include apparent motion from solar rotation and any residual pointing drift; they do not establish plasma velocity. Motion matching can only choose an existing clip. Transition claims require both the measured source and decoded output to cross threshold in an uninterrupted window, not just a promising candidate.
- `compare` exports comparison PNGs, a synchronized four-panel MP4, main-only videos and an arrow diagnostic. `report` writes `report.md` and `results.json`. Every experiment includes decoded `visual.json` metrics and heatmaps, `summary.json` with timings and flow coverage, `frames.jsonl` and `verification.json`. Decoder metrics exclude both frames' seams for transitions. Pre-gutter IoU and edge scores are preserved separately. Peak RSS is measured for Python, not external FFmpeg. Timing varies with concurrent experiments.

## Sun V3-C / D — quiet background and golden silhouette

The two experiments use **the same 200 observations** as V3-B. Run the V3 `motion` stage below first if `output/sun_v3/motion.json` or its image cache is missing. The comparison needs the existing B preview, and the five-way audit also needs V2 and A. No full-video option is provided.

```bash
source_video="/path/to/original.mp4"
python -m badapple_china.cli sun-cd c --source-video "$source_video"
python -m badapple_china.cli sun-cd d --source-video "$source_video"
python -m badapple_china.cli sun-cd compare --source-video "$source_video"
python -m badapple_china.cli sun-cd metrics --source-video "$source_video"
```

Use a fresh `--output-dir` (default `output/sun_v3_cd/`) for each experiment, shared by its four stages. The C/D folders include the original and main-only PNG samples, `summary.json`, `frames.jsonl` and `catalog.json`. Indices reference that catalog's `observations`, using the crop format below. The HUD always shows the original, non-inverted Bad Apple frame. The `compare` stage produces music-backed `v3_c_main.mp4`, `v3_d_main.mp4`, and `comparison_bcd.mp4` plus a frame-944 triptych and a separate green/red/blue motion diagnostic.

- **C** keeps the original target polarity. Prefer stable bright fields and low-contrast dark regions. **D** inverts the matching target globally, not the solar imagery. Prefer active, bright interiors with few dark holes and a faint off-limb background. Both score luminance tails, temporal variation, texture, opposite-tone area and connected components. All display pixels inside seams come from one ungraded published colour crop.
- 8×8 roots split near persistent boundaries. Split a 32×32-level cell to 64×64 only for repeated multiple crossings; a single diagonal can use a natural solar limb instead. Children try an exact subrectangle of the advancing parent where representable. Merges are delayed, with old clocks advancing while hidden. Held clips are checked for spatial errors. New contour tracks use FAISS retrieval, then fixed shifts and multi-frame directional/shape scoring. The selection accounts for native crop overlap, time overlap, neighbourhood tone and source concentration regardless of reflection.
- The Helioviewer JPEGs are display derivatives, **not** calibrated sky or pixel-validity maps. The disk radius is roughly 396 px in a 1024 px image. D favours fields wholly beyond 400 px. Exclude a 12 px detector border and any rectangle containing a pixel with zero luma in every observation. This avoids permanently black padding, but cannot prove the validity of every individual dark sample. No generated black fill is used inside the tiles.
- `{v2,a,b,c,d}_metrics.json` separates pre-encoding IoU/edge scores from decoded error statistics with seams removed. D uses light rather than dark IoU for the figure. Decoded region classes always refer to the **original** target before inversion. Component sizes are 4-connected errors in pixels; mean gradient is a texture-sensitive sharpness proxy. Spatial overlap counts destination area with any native crop IoU above 0.5. Temporal overlap compares co-visible runs' actual observation-index intervals. Joint area requires both IoUs above 0.5 for the same pair. `{mode}_heatmap.png` accumulates source-pixel visits and marks the top ten exact rectangles. See each report's `definitions` for denominators.

## Sun V3 — video wall experiments (frames 900–1049 only)

Use the existing Python environment, `curl`, `ffmpeg` and `ffprobe`. Keep the V2 output for the last command. Each stage runs in its own process:

```bash
python -m badapple_china.cli sun-v3 motion
python -m badapple_china.cli sun-v3 fixed_grid --source-video "/path/to/original.mp4"
python -m badapple_china.cli sun-v3 stable_adaptive --source-video "/path/to/original.mp4"
python -m badapple_china.cli sun-v3 compare --baseline output/sun_v2
```

The default directory is `output/sun_v3/`. Use a fresh `--output-dir` across stages for another experiment. `motion` writes a silent 3×3 fixed-region video (`solar_motion_preview.mp4`) and four simultaneous views of [AR 13664](https://svs.gsfc.nasa.gov/5286/) (`speed_comparison.mp4`). These are NASA/SDO AIA 171 Å **false-colour** images via Helioviewer. All four tests start at the same time; their **end** times differ. Clock steps are 36, 72, 144 and 288 seconds, selecting the nearest available observation within 18 seconds without repeats. Nominal speed is step × 30; the display uses actual timestamps. The selected 288-second series has 200 observations over nearly 16 hours. The separate tests and main sequence together require 335 JPEGs, not the entire archive. No looping, interpolation or grading. Downloads resume at completed images in `data/sun/aia171_20240510_v3/`.

`motion.json` records the clocks, image IDs, SHA-256, URLs, detector windows and structural-change measurements. These measure changes to spatial patterns and gradients after discounting local gain/offset on reduced luma, **not** physical velocities. The track ranker favours change sustained over both one and four steps. Spatial reduction and temporal medians reduce sensitivity to compression noise and single-frame spikes; not every change is solar motion.

V3-A fixes all 256 boxes at 80×60. V3-B starts with 160×120 boxes, subdivides to 80×60 and 40×30 only near sustained contours, and delays merging after the outline leaves. Children first try the exact reflected/rotated subrectangle of their parent's running clock. Parked parent clocks keep advancing. Both modes decide independently every frame using local polarity, age and solar drift. Candidate ranking considers offsets 0/2/4/8/12/16/24, with less weight after a predicted polarity reversal. Candidate clocks reserve enough real observations for the whole interval. A crop can stay for all 150 frames. No trajectory synthesis or direction matching.

The two named MP4s have the V2 HUD and synchronized audio. `fixed_grid/` and `stable_adaptive/` contain PNGs, `summary.json` and the V2-format `frames.jsonl` described below. For V3, use the **`observations` array in `motion.json`**, not the larger download cache, to resolve the zero-based index. `comparison.mp4` lines up V2, A and B with the source inset. `motion_sources.mp4` shows the same panels with green continuations, red replacements, and blue splits/merges. No diagnostic overlays are used on the main mosaics.

`metrics.json` and `metrics_frames.jsonl` classify all 149 transitions using decoded H.264 Y over the full 1280×960 mosaic including seams. A continuation requires an identical display box, crop and transform, with observation index +1. A split/merge is blue even when it inherits perfectly. Luma shares sum absolute differences by region; they are **not** a causal separation. Switch rate is by count among common boxes; grid change is by area. Shape metrics use the same pre-gutter thresholds as V2. Peak RSS measures Python (including mapped pages), excluding separate FFmpeg processes. The two V3 modes share a source clock; V2 differs in both imagery and cadence, so comparing it with V3 does not isolate algorithm effects.

## Sun V2 — continuous video tiles (preview only)

Use the existing environment, `curl`, `ffmpeg` and `ffprobe`. This mode requires the local original, not a downloaded copy or a previous render:

```bash
python -m badapple_china.cli sun-video --source-video "/path/to/original.mp4"
```

The default is decoded frames `[900,1050)` at 30 fps, with audio cut at the actual first frame PTS and re-encoded as AAC. Choose an empty `--output-dir` for another run. `--start-frame` and `--end-frame` accept an even interval of 2–150 frames. No full render is enabled.

**Observations.** Data courtesy of NASA/SDO and the AIA science team, via [Helioviewer](https://api.helioviewer.org/docs/v2/api/index.html). See [SDO usage and attribution](https://sdo.gsfc.nasa.gov/gallery/copyright). These are **false-colour** extreme-ultraviolet observations, not visible-light colours. The two-hour sample starts at noon UTC on 2024-05-10. `getJPX` supplies the observation timeline; `getClosestImage` must match each timestamp and band exactly. `downloadImage` supplies a 1024×1024 colour JPEG by ID (4096×4096 native observation). No screenshot labels or client colour mapping. The catalogue rejects gaps over 36 s, repeated IDs and duplicate decoded frames. Each completed file is a resume point in `data/sun/` (about 22 MB of JPEGs plus a 609 MiB RGB memory map). Requests are spaced by at least 400 ms with four workers and bounded retries.

**Playback.** One output frame per successive catalogue observation, not a uniform 12 s assumption. The typical 36 s step gives 1,080×; shorter steps give 360× or 720×. The disk, rectangle, UTC and speed refer **only to the sidebar crop**. Other cells can have different clocks. Playback never wraps. The 100,000 candidate 24-frame windows reserve enough observations to continue past their scoring window for the rest of the preview. This is a small sample, not 100,000 independent observing runs.

The Mars quadtree uses both frames of a pair to decide whether to split (default maximum 32×32, optional `--max-grid 64`). A selection plays for both frames, then continues unless the loss improves enough to justify a cut. This avoids one-frame stills at the cost of occasional softness in fast contours. Children can inherit a geometrically exact subrectangle; a returning parent can resume its advancing clock. Uniform regions use multiframe brightness, texture and motion pools. Edge search uses FAISS on 8×6 luma plus mean, then 16×12 luma and silhouette error at offsets 0, 1 and 4, with stability and reuse penalties. These are scoring operations only. RGB is cropped, reflected/rotated and resized once per leaf; one pixel is trimmed per side for black seams.

`output/sun_v2/` contains:

- `sun_video_900_1050.mp4`, five PNGs including `frame_00944.png`, and `observations.mp4` (all observations, silent).
- `comparison.mp4`: the selected source crop next to its position on the mosaic. Only this audit copy marks the mosaic.
- `catalog.json`: ordered observations, URLs, timestamps and SHA-256. Each `frames.jsonl` record includes `focus` and `crops` (`[left,top,right,bottom,x,y,width,index,t]`). Boxes are exclusive-end, relative to `(34,60)`. Crop `width × (3*width/4)` at `(x,y)` in observation `index` (zero-based); mirror horizontally for `t >= 4`, rotate `(t % 4)*90°` counterclockwise, resize with Pillow Lanczos, then inset each edge by 1 px. Compare against PNG, not lossy H.264.
- `summary.json`: pre-gutter full-resolution dark/light IoU and binary agreement (source 128, solar 63), mismatch within a 7×7 neighbourhood of a source transition, and timings. Mean run length counts uninterrupted appearances of the exact same box, crop, transform and next observation. Replacement rate excludes splits and merges. Static-region luma MAD compares only unchanged target masks in continuing boxes, excluding gutters; this includes sensor and JPEG noise and is not a physical velocity.

## V6-A Earth Weather

With `curl`, `ffmpeg` and `ffprobe` on PATH, install `pip install -e '.[weather]'`, then run
`python -m badapple_china.cli weather-video --source-video /path/to/local.mp4`.
This independent experiment uses consecutive NOAA GOES-16 visible observations during Hurricane Milton.
The default preview renders frames 900–1049, with fixed and moving cameras on the same strict 8×8 grid.
Add `--pacific` for the second experiment: four Himawari-9 weather sequences, fixed/linear/smooth
paths and a paired visible RGB control under `output/weather_v2/`. Alternatively use `--flow` for
nine AHI windows, contour retrieval and flow-limited RGB cameras under `output/weather_v3/`.
Use `--joint` to reuse that atlas with whole-shot exposure screening, narrow-feature
scoring and joint selection of neighboring camera paths under `output/weather_v4/`.
All four modes accept `--wall-only`.
Use `--scenes` instead to test unchanged V4 settings on six other three-second intervals.
`output/weather_scenes/compare.mp4` compares the original and the weather panel side by side.
`--v5` runs the same six tests with synchronized reversal cuts, motion-aware scheduling
and component weighting. Results go to `output/weather_v5/`; keep the sibling V4 results
to also generate `v4_vs_v5.mp4` and `comparison.json`.
Use `--continuous` for one 30-second V5 sequence (frames 900–1799). This is a
single timeline with resumable shot selection and encoding, not the six-scene reel.
Outputs are under `output/weather_30s/`.
For the complete V5 render, run `python -m badapple_china.cli weather-video --full --source-video /path/to/local.mp4`.
This writes `output/weather_full/joint.mp4` (1080p HUD), `joint_clean.mp4` (1280×960 mosaic),
and a lower-bitrate `preview.mp4`. Rerun the same command to resume a stopped render.
See [WEATHER.md](WEATHER.md) for the source survey, display rule, outputs, trajectory format and metrics.

## V6-B Ocean — production and previews

[Chinese covers](output/ocean_covers/) are available in 16:9 and 4:3. A compares the original with the rendered mosaic; B and C are artwork, not video frames.

### Production B1 and a 15-second speed test

These modes use the same integrated planner. They need the reviewed clips, the full 4:3 30 fps original, FFmpeg with `ffprobe`, and the two local catalogues `data/ocean/library_v2.npz` and `data/ocean/foam_shapes.npz`. For a fresh checkout, follow the footage instructions below and run `ocean-video --wall-only` and `ocean-shapes` once. No V2–V7 intermediate video is required.

```bash
pip install -e '.[ocean,ocean-metal]'   # on Apple Silicon; .[ocean] alone for CPU
python -m badapple_china.cli ocean-video --benchmark
python -m badapple_china.cli ocean-video --full
python -m badapple_china.cli ocean-video --full --resume
```

`--benchmark` takes the first 450 decoded frames (or the whole input if shorter) into `output/ocean_benchmark/`. `--full` uses all frames in `output/ocean_full/`. Override `--source-video`, `--data-dir` or `--output-dir` as needed. Keep different runs in separate directories. Each produces `b1.mp4` (1080p HUD), `b1_main.mp4` (1280×960), `b1_tracks.json`, `sources.json` and `report.json`. The per-part breakdown records actual search backends, H.264 encoder, match, native replay and encode timings. `projected_full_parts_s` scales only those per-part costs, excluding one-time preparation and final assembly. Results depend on scene complexity, storage and thermal throttling.

The integrated planner reuses the contour and shape indexes and the decoded proxies in memory. It selects the time intervals first, then compares moving crops, applies detail and seam priorities, and optimizes adjacent colours once. This is a faster search with different candidate budgets, **not** a pixel-identical rerun of every experimental stage. The grid and native crop rules are unchanged. Adaptive cut times are not subject to V6's five-cut cap, notably at full-screen inversions. The renderer uses five-second planning windows and commits four seconds per part, except at EOF, carrying active shots into the next window for staggered handoffs. The 6,573-frame original has 55 parts. Only verified parts with a matching input configuration, catalogue hashes, encoder and checkpoint chain are reused. Restart with the same flags and `--resume`; an invalid part and its suffix are recomputed. Keep `parts/` for recovery. The two silent H.264 streams are joined without video re-encoding and the original audio is trimmed once per output using the first video PTS.

**Acceleration:** `--backend auto` tries MLX/Metal for tiled float32 nearest-neighbour searches on Apple Silicon, falling back to FAISS CPU. `--backend metal` requires GPU access and fails rather than silently using CPU. `--encoder auto` separately probes two simultaneous hardware H.264 sessions via VideoToolbox, falling back to x264 if the probe fails. `--encoder videotoolbox` requires the hardware encoder. Neither option moves native video decoding or the entire trajectory solver to the GPU. To compare on the same machine, run in a terminal with GPU access:

```bash
python -m badapple_china.cli ocean-video --benchmark --backend cpu --encoder x264 --output-dir output/ocean_cpu
python -m badapple_china.cli ocean-video --benchmark --backend metal --encoder x264 --output-dir output/ocean_metal
python -m badapple_china.cli ocean-video --benchmark --backend metal --encoder videotoolbox --output-dir output/ocean_hw
```

### Preview inputs and V2

Install FFmpeg (including `ffprobe`) and `pip install -e '.[ocean]'`. From the repository root:

```bash
python -m badapple_china.cli ocean-video --wall-only
python -m badapple_china.cli ocean-video
```

The first command needs **only** the surf clips. On an empty checkout it writes the list `output/ocean_v2/sources.json` and stops. Open the listed Mixkit pages, check the [Free License](https://mixkit.co/license/modal/videoFree/) and [terms](https://mixkit.co/terms/), then save the Full HD versions in `data/ocean/<id>.mp4` and rerun. The 30 reviewed files total 2.58 GB; the renderer checks their SHA-256 hashes. No stock footage is bundled or automatically downloaded. Attribution is optional; the manifest records each contributor. These permissions do not cover Bad Apple!! or its music.

Use the supplied full 4:3 original at `data/bad_apple_source.mp4` or pass `--source-video PATH`. Only decoded frames **900–1049** are rendered. The opening timestamp is taken from frame 900, including any offset from the audio. Outputs are local and ignored by Git. New previews go to `output/ocean_v2/`, leaving the 11-clip `output/ocean_v1/` baseline untouched:

- `wall.mp4`: silent, unmatched 4×4 wall (in `wall_ids` order, starting at 3 s). `footage.json` measures luma, Laplacian variance and mean absolute change over three native frames at quarter resolution. `dark`/`bright` count five-second 256×192 windows passing sampled tone limits; `contours` counts high-contrast position/time/scale anchors, not independent films. `top` in the manifest excludes the upper part of selected oblique shots from matching.
- `b1.mp4` (inverted **target**, white surf figure), `b2.mp4` (original polarity), `*_main.mp4` (1280×960 without HUD), `camera.mp4` (B1 fixed vs moving), `sync.mp4` (original and both versions). The 1080p HUD uses a separate cell locator; no labels or outlines are drawn on the mosaic. All matched renders include the original interval re-encoded to AAC.
- `*_tracks.json`: row-major cells, zero-based `focus`, original frame index and PTS. Decode the indicated native `frame` of `<id>.mp4` at 24000/1001 fps. Crop `rect=[x,y,width,height]`, resize with OpenCV `INTER_AREA` to 160×120 (120×160 for odd quarter turns), rotate `ccw` degrees, then optionally mirror horizontally. Overwrite one pixel on each side of each internal seam with black. Compare to the lossless `*_main_944.png`, not H.264. Each cell has a distinct space-time crop; multiple cells may use the same film. `age=0` starts a shot; `velocity` is in native pixels per output frame.
- `report.json`: binary agreement before gutters/encoding (native 160×120 tiles at luma ≥126 vs 32×24 target cells at ≥128 repeated 5×), agreement on contour cells (target SD >20), bright IoU, cuts, hold times, camera speed, within-shot luma changes and actual source usage.

`data/ocean/library_v2.npz` stores 16×12 contour previews and metadata, not encoded subclips. Anchor columns are source index into `source_ids`, native frame, x, y, width, height, quarter turns. FAISS searches gray and binary descriptors. The second pass tests fixed and constant-velocity tracks at offsets 0/1/3/6/12/18/24/30/36/42/44 where available. The 32×24 pass measures each frame, including normal flow, edge orientation, tone change and neighbour consistency. Dynamic programming chooses whole shots, charging for cuts and forbidding direct jumps within the same source. Cuts are staggered across cells. The minimum hold is ten frames, with a penalty for holds under 15 frames. Contour shots can last 45 frames; interiors may hold all 150. Comparable interior takes from less-used sources are preferred. Translation is bounded to 6.4% of the crop per axis per frame; scale and orientation stay fixed within each shot. Native frames are repeated as needed for 30 fps, never blended or reversed.

### V3 — thin features and moving fingers

After the V2 render, run `python -m badapple_china.cli ocean-video --detail`. This refines **B1 only**, reading `data/ocean/library_v2.npz` and the B1 tracks and main video from `output/ocean_v2/` (`--baseline-dir`). It writes a new five-second `b1.mp4`, `b1_main.mp4`, lossless samples, tracks, attribution and metrics to `output/ocean_v3/` (`--output-dir`). It does not download more footage or change V2.

`detail.mp4` compares the original, V2 and V3 at normal speed with the same enlarged region underneath each. The last second shows the hand. `finger.json` measures foreground overlap in the two cells above the knuckles (zero-based 26 and 27, frames 1026–1049, excluding seams). It compares dark original pixels against bright surf in the decoded main videos, not an anatomical finger segmentation. Recall measures how much of the target was covered, precision penalizes stray foam, and IoU measures both. These review coordinates do not influence selection.

The matcher looks for narrow protrusions and gaps on the whole source silhouette **before** dividing it into cells. It gives these features extra weight during retrieval and path scoring, not during rendering. V2 takes remain candidates, with extra cut points around persistent details and a ten-frame minimum. For each new candidate, dynamic programming finds a single path of rigid translations through a lattice of source crops. Only the camera path is smoothed. Each lattice step is the crop's longer side divided by 24. Speed is limited to 2, 3 or 5 steps per axis per frame depending on detail and motion, acceleration to one third of that per frame, before pixel rounding. In V3 `velocity` is the actual displacement from the previous crop, zero at a cut. The native frame and `rect` remain authoritative for replay.

### V4 — searchable natural foam shapes

```bash
python -m badapple_china.cli ocean-shapes                 # build or reuse the local catalogue
python -m badapple_china.cli ocean-shapes --kind fork     # inspect balanced Y candidates only
python -m badapple_china.cli ocean-shapes --row 34379     # inspect a row number from the sheet
python -m badapple_china.cli ocean-video --shapes         # compare against the existing V3 B1 preview
```

`ocean-shapes` needs the reviewed clips but no Bad Apple input or previous index. It scans every eighth native frame at four scales in two orientations. `--rebuild` forces a new scan. `output/ocean_v4/shapes.png` pairs actual crops with their analysis diagrams (teal skeleton, white endpoints, orange junctions); `shapes.json` identifies the frames and rectangles. Single-category sheets use the category as filename. These are geometric candidates, not verified semantic labels: surf, reflections and light rock can all cross the brightness threshold.

`data/ocean/foam_shapes.npz` is a local NumPy archive. `anchor` uses the V2 column order, with time in native frames. `source_ids` and `hashes` link to `sources.json`. `gray` is a 32×24 preview; `mask`, `spine`, `endpoints` and `junctions` use `np.unpackbits(..., axis=2)`. `shape` stores principal-axis extent, area/extent width, angle in radians modulo π, relative bend, taper, junction and endpoint counts and support on both flanks. Bits of `shape["tags"]` follow `kinds`: `ribbon`, `fork`, `tip`, `isolated`, `arc`, `filament`. Tags overlap. `balanced_forks(bank)` narrows the broad fork class to three well-separated arms around one junction. `motion` is mean absolute luma change at +8 frames. `persistence` is the mean overlap of the anchor component with bright pixels in the same box at +4 and +8; it is not a guaranteed lifetime.

`usable(bank)` filters on motion, persistence and the component's approximate RGB (`foam_rgb`) to reduce static rocks and golden reflections. `shape_counts.json` reports raw counts by source and eligible counts by shape. `--row N` writes `shape_N.json` with the measurements and a lossless animated `shape_N.png` for visual inspection. It shows the same source rectangle from eight frames before the anchor to eight frames after it. Only requested examples are exported, not hundreds of thousands of encoded subclips.

V4 searches oriented masks, skeletons, endpoints, junctions and dimensions with FAISS. It uses V3's shot boundaries unchanged. A candidate must fit the whole take, stay near the hit at the query pose and improve the weighted path score. `shape_matches.json` records each winning seed and the affected cell and half-open original-frame interval. `b1_tracks.json` gives the **actual** camera positions. Only one original RGB rectangle is rendered per cell; the analysis diagrams never enter the mosaic. `detail.mp4` and `finger.json` now compare V3 with V4 using the same hand region. Pass `--baseline-dir` to select an alternative V3 directory.

### V5 — match crest motion

Run `python -m badapple_china.cli ocean-video --motion` after V4. It reads the same `foam_shapes.npz` and V4's B1 tracks and main video. `--baseline-dir` overrides the V4 input. Results go to `output/ocean_v5/` by default, without overwriting V4. The shot boundaries, 64-cell layout, source cadence and single-rectangle rendering are unchanged.

V5 first ranks shape hits by **native motion with the crop held still** over up to nine output ticks around the query pose. It measures changes of the dominant bright component's two principal-axis tips, orientation modulo 180°, length, effective width, presence and skeleton junctions. These are geometric proxies, not tracking of individual water particles. A beam search then optimizes position and velocity jointly, with a backward estimate of remaining error. New crest tracks move at most three lattice steps per axis per tick (five for fast poses), and velocity changes by at most one step per tick before integer rounding. One step equals the longer crop dimension divided by 24.

For fast reversals, a second search can keep the V4 source, timestamps and orientation and adjust only the pan at half-step precision. It scores motion on each transition and retains the V4 bounds of five steps of speed and 5/3 steps of acceleration per axis. `motion_matches.json` distinguishes `crest` (new catalogue hit) and `retrack` (reframed V4 take), recording half-open frame ranges and proxy scores. Motion and combined errors must fall and foreground IoU must not fall on the complete shot at 32×24.

The proxy scores are not a guarantee of higher decoded-video quality. Check `detail.mp4`, `hand_motion.png` and `finger.json` for the separate V4/V5 hand comparison on encoded frames 1026–1049. `hand_motion.json` measures the horizontal centre of **all** foreground pixels in the two-cell region, excluding seams. Its error is the mean absolute difference from the original's frame-to-frame displacement over consecutive pairs visible in all three videos. Missing observations are counted, not interpolated. The review coordinates are never used by the search.

### V6 — adaptive shot timing, fixed 8×8 grid

After V5, run `python -m badapple_china.cli ocean-video --adaptive-time`. This uses the same local clips and `foam_shapes.npz`, reads `output/ocean_v5/` (or `--baseline-dir`) and writes the five-second B1 experiment to `output/ocean_v6/`. No new downloads are needed.

V6 keeps each V5 take as a fallback. It detects short crossings from thin-feature weights, local foreground area and frame-to-frame change, without hand-specific coordinates. Fast crossings can use 3–9 frame takes, slower detail 6–12. A candidate must also have motion on a majority of visible poses with the sensor rectangle held still. Long nearly uniform runs (at least 60 frames of dark water or 30 frames of foam) can extend a fixed V5 crop across a cut when source time permits. These are eligibility thresholds, not hard minimums for every background fragment. In particular, an existing take may fill a shorter gap between crossings.

The edit minimizes total weighted frame error plus a cut cost, forbids back-to-back jumps within one film, and reserves at most five simultaneous cell cuts per frame. `timing.json` gives the half-open intervals for each zero-based cell: `baseline` (unchanged), `hold` (part of a previous shot), `stable` (extended), `fast` or `fine` (new catalogue takes). The V5/V6 comparisons use the same review regions and metrics as V5. Neither the number of cells nor the rendering rules change.

### V7 — natural colour and contour continuity across the grid

Run `python -m badapple_china.cli ocean-video --continuity` with the V6 B1 render and `data/ocean/library_v2.npz` available. It writes the same 150-frame interval to `output/ocean_v7/`. Use `--baseline-dir` and `--output-dir` to override the V6 input and V7 destination, respectively. No more footage is downloaded.

The V6 cut times stay fixed. Each take competes with fresh cool-water matches, alternative fixed interiors, whole-window shifts and continuous pans. The matcher gives extra weight to the positions where the reference crosses a shared edge. Alternating passes compare a take to its current neighbours over every overlapping frame. The cost rewards paired foam at intended crossings and similar natural colours where the reference has the same tone on both sides. It does not try to close real gaps. Bounds on shot error, foreground overlap and fast-detail movement protect the V6 solution. The renderer still uses single ungraded source rectangles and black 2 px seams.

`continuity_edits.json` lists changed shots; `b1_tracks.json` gives every native crop. `seams.json` independently compares the decoded main videos at all 112 internal boundaries. Each test point averages three visible pixels on either side, skipping gutters. A crossing requires both sides to be bright (dark in the original). `crossing_iou` measures overlap of observed and expected crossing positions, **not** connected-component identity. `chroma_mae` is the mean absolute difference of G−R and B−R across same-tone boundaries. `warm_fraction` counts samples on a five-pixel stride with R > 50 and R−B > 15, not classified objects. `upper` covers the first two rows of seams in frames 900–989; `hand` covers the seam below cells 26/27 in frames 1026–1049. Both are review regions only.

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
