"""V5 continuous matching. Plan shots globally, encode in bounded batches."""
from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import faiss
import numpy as np

from .weather import START, originals
from .weather_ahi import DISPLAY, FLOW_EVENTS, SIDE, Pacific, load_pacific, offsets
from .weather_flow import _candidates, _score, moving_camera, shot_clock
from .weather_joint import exposure_cost, joint_targets, optimize_grid
from .weather_match import THRESHOLD, Shot, blocks, inside, reversals, schedule

COUNT = 900
CHECKPOINT = 100


def continuous_shots(target):
    """Keep global DP boundaries; stagger extra cuts for fields longer than the atlas."""
    for shot in schedule(target, len(target), adaptive=True):
        length = len(shot.goal)
        # Two long sequences support 152 frames, but only 52 Yagi observations
        # reliably stay bright. Leave alternative views and avoid synchronized expiry.
        maximum = 100 + (shot.cell*17 + shot.start*7) % 35
        parts = (length+maximum-1)//maximum
        boundaries = np.linspace(shot.start, shot.stop, parts+1).round().astype(int)
        for i in range(1, parts):
            boundaries[i] += (shot.cell*13 + i*7) % 19 - 9
        for a, b in zip(boundaries, boundaries[1:]):
            yield Shot(shot.cell, int(a), int(b), 0, target[a:b, shot.cell])


def archive_clock(shot, event, start, duration, *, max_hold):
    """Select a contiguous scan interval. Only a new physical view can reuse a time."""
    clock = shot_clock(shot, event, start, duration, max_hold=max_hold)
    if clock is None:
        return None
    ids, hold = clock
    # Spread short shots across the available daylight record. Do not wrap a scan.
    slack = event.count - 1 - (ids[-1]-ids[0])
    first = start + (shot.cell*17 + shot.start*13 + start*7) % (slack+1)
    return ids - ids[0] + first, hold


def _save(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez(file, **arrays)
    tmp.replace(path)


def _read(plan):
    with np.load(plan, allow_pickle=False) as data:
        return tuple(data[k] for k in ("poses", "scans", "starts", "holds", "budgets"))


def atlas(root, cache):
    """Keep one decoded RGB copy locally for plan retries. Never mix atlas versions."""
    decoded = cache / "observations.npy"
    metadata = cache / "sources.json"
    if decoded.exists() and metadata.exists():
        manifest = json.loads(metadata.read_text())
        if manifest["events"] == [vars(e) for e in FLOW_EVENTS] and manifest["display"] == DISPLAY:
            scans = manifest["scans"]
            seconds = np.array([datetime.fromisoformat(s["utc"]).timestamp() for s in scans])
            images = np.load(decoded, mmap_mode="r")
            if images.shape != (len(scans), SIDE, SIDE, 3) or images.dtype != np.uint8:
                raise ValueError(f"Unexpected RGB cache: {decoded}")
            return Pacific(images, scans, seconds, FLOW_EVENTS)
    obs = load_pacific(root, FLOW_EVENTS)
    tmp = cache / "observations.tmp.npy"
    np.save(tmp, obs.images)
    tmp.replace(decoded)
    obs.write_manifest(cache)
    return obs


def plan_shots(source, images, folder, *, full=False):
    final = folder / "plan.npz"
    if final.exists():
        return _read(final)
    target = source.blocks() if full else blocks(source)
    timeline = schedule(target, len(target), adaptive=True, bounded=True) if full else continuous_shots(target)
    shots = sorted(timeline, key=lambda s: (s.start, -len(s.goal), s.cell))
    luma = np.stack([cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images])
    flips = reversals(target)
    first_frame = 0 if full else START
    print(f"Global plan: {len(shots)} shots, reversals {[first_frame+t for t in flips]}", flush=True)
    shape = target.shape[:2]
    progress = folder / "partial.npz"
    if progress.exists():
        poses, scans, starts, holds, budgets = _read(progress)
    else:
        poses = np.zeros((*shape, 5))
        scans = np.full(shape, -1, np.int32)
        starts = np.zeros(shape, bool)
        holds = np.zeros(shape, np.uint8)
        budgets = np.zeros(shape)
    # Restore history in the same order as the initial run. Encoding boundaries
    # have no influence on camera selection, cut placement or the weather clock.
    done = int(starts.sum())
    batch_end = done
    batch_size = 1200 if full else len(shots)
    choices = targets = None
    bases = offsets(FLOW_EVENTS)
    usage = np.zeros(len(bases))
    density = np.zeros((len(bases), SIDE//64+1, SIDE//64+1))
    occupied = defaultdict(set)
    history = defaultdict(list)
    for j, shot in enumerate(shots):
        sl, cell, n = slice(shot.start, shot.stop), shot.cell, len(shot.goal)
        if j < done:
            if not starts[shot.start, cell]:
                raise ValueError("Checkpoint does not match shot schedule")
            region = int(np.searchsorted(bases, scans[shot.start, cell], side="right")-1)
        else:
            if j == batch_end:
                batch_start = j
                batch_end = min(len(shots), j+batch_size)
                if full:
                    while shots[batch_end-1].start-shot.start >= 420:
                        batch_end -= 1
                    choices = targets = None
                batch = shots[j:batch_end]
                a, b = batch[0].start, max(s.stop for s in batch)
                targets = joint_targets(source[a:b] if full else source, adaptive=True,
                                        flips=[t-a for t in flips if a < t < b] if full else flips)
                if not full:
                    a = 0
                choices = _candidates(batch, luma, len(source), joint=True, clock_fn=archive_clock)
            weight = np.stack([cv2.resize(w, (16, 12), interpolation=cv2.INTER_AREA)
                               for w in targets[shot.start-a:shot.stop-a, cell, 1]])
            best = np.inf
            for region_id, views, uniform in choices[j-batch_start]:
                white = uniform and shot.goal.mean() > THRESHOLD
                ids, hold = archive_clock(shot, FLOW_EVENTS[region_id], bases[region_id], len(source),
                                          max_hold=3 if white else 2)
                costs = _score(luma, ids, views, shot, uniform, weight)
                if white:
                    costs += exposure_cost(luma, ids, views)
                taken = set().union(*(occupied[region_id, t] for t in range(shot.start, shot.stop)))
                costs[[tuple(p[:2]) in taken for p in views]] = np.inf
                # The archive is shorter than the preview. Require spatially
                # distinct shots even when returning to an earlier observation.
                past = history[cell, region_id]
                for center in past:
                    near = np.sum((views[:, :2]-center)**2, axis=1) < 48**2
                    costs[near] += .035 if full else np.inf
                if full:
                    # A finite atlas must allow a return after a long absence,
                    # but avoid recent similar windows and exact shot replays.
                    for center in past[-4:]:
                        near = np.sum((views[:, :2]-center)**2, axis=1) < 48**2
                        costs[near] += .25
                    costs[[tuple(p[:2]) in history[cell, region_id, int(ids[0])] for p in views]] = np.inf
                x, y = (views[:, :2]//64).astype(int).T
                costs += (.003 if uniform else .0007)*np.log1p(density[region_id, y, x])
                costs += .012*usage[region_id]/(usage.sum()+1) + .006*(hold-1)
                if costs.min() < best:
                    best = costs.min()
                    valid = np.flatnonzero(np.isfinite(costs))
                    seeds = views[valid[costs[valid].argsort()[:32]]]
                    pick = region_id, ids, hold, seeds, taken, uniform
            if not np.isfinite(best):
                raise ValueError(f"No continuous view for cell {cell}, frame {first_frame+shot.start}")
            region, ids, hold, seeds, taken, uniform = pick
            scans[sl, cell], holds[sl, cell] = ids, hold
            if uniform:
                poses[sl, cell] = seeds[0]
            else:
                _, path, budget = moving_camera(luma, ids, shot, seeds, taken, beam=6)
                poses[sl, cell], budgets[sl, cell] = path, budget
            starts[shot.start, cell] = True
        usage[region] += n
        center = poses[shot.middle, cell, :2].copy()
        history[cell, region].append(center)
        if full:
            history[cell, region, int(scans[shot.start, cell])].append(tuple(center))
        x, y = (center//64).astype(int)
        density[region, y, x] += n
        for t in range(shot.start, shot.stop):
            occupied[region, t].add(tuple(poses[t, cell, :2]))
        if j >= done and ((j+1) % CHECKPOINT == 0 or j+1 == len(shots)):
            _save(progress, poses=poses, scans=scans, starts=starts, holds=holds, budgets=budgets)
            print(f"Checkpoint: {j+1}/{len(shots)} shots", flush=True)
    del choices
    print("Joint edge and motion pass", flush=True)
    if full:
        del targets, occupied, history
        from .weather_full import refine_batches

        refine_batches(source, shots, luma, scans, poses, budgets, flips, folder)
    else:
        if targets is None:
            targets = joint_targets(source, adaptive=True, flips=flips)
        optimize_grid(targets, shots, luma, scans, poses[None], budgets, adaptive=True, moving_only=True)
    if not inside(poses, SIDE).all() or np.any(scans < 0):
        raise ValueError("Incomplete or out-of-bounds shot plan")
    _save(final, poses=poses, scans=scans, starts=starts, holds=holds, budgets=budgets)
    return poses, scans, starts, holds, budgets


def continuous(root, video, out):
    if not video.is_file():
        raise FileNotFoundError(video)
    cv2.setNumThreads(2)
    faiss.omp_set_num_threads(3)
    cache = root / "preview_30s"
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    obs = atlas(root, cache)
    obs.write_manifest(out)
    source = originals(video, START, COUNT)
    key = hashlib.sha256(source)
    key.update((out / "sources.json").read_bytes())
    key.update(b"continuous-v1")
    folder = cache / key.hexdigest()[:20]
    folder.mkdir(exist_ok=True)
    plan = plan_shots(source, obs.images, folder)
    print(f"Plan ready in {time.monotonic()-started:.1f}s: {folder}", flush=True)
    from .weather_long_render import deliver

    deliver(root, video, out, obs, source, plan, folder)
