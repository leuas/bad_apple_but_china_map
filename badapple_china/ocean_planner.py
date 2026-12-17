"""One in-memory B1 search for production. No intermediate preview encodes."""

from dataclasses import replace

import cv2
import faiss
import numpy as np

from .ocean import target_cells
from .ocean_continuity import measure, optimize, seam_weights
from .ocean_detail import candidate_shots, detail_weights, follow
from .ocean_match import (HORIZON, TICK, collect_solids, descriptor, footprint, select_masters)
from .ocean_motion import loss, motion_error, native_rank, previews, track, trajectory
from .ocean_search import make_index
from .ocean_shapes import load, shape_search, shape_vectors, usable
from .ocean_sources import COUNT, proxies
from .ocean_time import events, sustained_motion


def shot_ranges(target, weights, start, cell):
    """Split on silhouette changes, not on arbitrary frame-by-frame nearest hits."""
    count = len(target)
    fill = target.mean((1, 2))/255
    tone = np.where(fill < .02, 0, np.where(fill > .98, 1, -1))
    delta = np.abs(np.diff(target.astype(np.float32), axis=0)).mean((1, 2))/255
    # Stable interiors can hold for the rest of a window. Keep short flashes
    # inside the surrounding contour take unless marked as fine detail.
    cuts = {start, count}
    for white in (0, 1):
        for a, b in np.flatnonzero(np.diff(np.r_[False, tone == white, False])).reshape(-1, 2):
            if b-a >= 9:
                cuts.update(int(x) for x in (a, b) if start < x < count)
    for a, b, fast in events(target, weights):
        cuts.update(x for x in (a, b) if start < x < count)
        if fast and b-a >= 6:
            cuts.add((a+b)//2)
    # In long contour runs, limit accumulated change, with a small phase
    # offset to avoid scheduling every neighbouring take on the same tick.
    boundaries = [start]
    for end in sorted(cuts)[1:]:
        a = boundaries[-1]
        if end-a < 3 or 0 < count-end < 3:
            continue
        while end-a > 12 and np.any(tone[a:end] < 0):
            budget = 1.05 + .09*(cell % 5)
            length = np.searchsorted(delta[a:end-1].cumsum(), budget)+1
            if length >= end-a and end-a <= HORIZON:
                break
            a += int(np.clip(length, 6, min(HORIZON, end-a-6)))
            boundaries.append(a)
        boundaries.append(end)
    for a, b in zip(boundaries, boundaries[1:]):
        yield a, b


def handoff(plan, stop):
    """Carry a real shot across a checkpoint. Stagger new cuts across the overlap."""
    if stop == len(plan):
        return []
    carry = []
    for cell, (shot, age) in enumerate(plan[stop]):
        # A take that starts exactly at the checkpoint is itself committed.
        # Do not truncate it until at least three frames have played.
        limit = min(len(plan)-stop, 5+(cell*11) % 24)
        length = next((j for j in range(1, limit) if plan[stop+j][cell][1] == 0), limit)
        carry.append((shot, age, length))
    return carry


class Planner:
    """Reuse the proxy streams and both descriptor indexes across every window."""

    def __init__(self, data, records, backend):
        cv2.setNumThreads(1)
        faiss.omp_set_num_threads(4)
        self.records = records
        with np.load(data/"library_v2.npz") as bank:
            if bank["source_ids"].tolist() != [r["id"] for r in records]:
                raise ValueError("Rebuild the V2 catalogue with ocean-video --wall-only")
            self.contours = {"anchor": bank["anchor"]}
            gray = bank["gray"]
            vectors = np.empty((len(gray), 384), np.float32)
            for start in range(0, len(gray), 8192):
                vectors[start:start+8192] = descriptor(gray[start:start+8192])
            self.index = make_index(vectors, backend)
            del vectors, gray
        shapes = load(data, records)
        self.eligible = np.flatnonzero(usable(shapes))
        self.shapes = {"anchor": shapes["anchor"]}
        self.shape_index = make_index(np.concatenate(list(shape_vectors(shapes, self.eligible))), backend)
        del shapes
        print(f"Search: {self.backends()}. Decoding surf proxies once…", flush=True)
        self.gray, self.rgb = proxies(data, records)
        solids = [[], []]
        for s, stream in enumerate(self.gray):
            collect_solids(solids, s, stream, self.rgb[s], records[s]["top"])
        self.solids = [select_masters(group, min(384, len(group))) for group in solids]

    def backends(self):
        return dict(contours=self.index.backend, shapes=self.shape_index.backend)

    def proposals(self, ref, priority, poses, start, hits, shapes):
        rapid = len(ref) <= 9 or np.abs(np.diff(ref.astype(np.float32), axis=0)).mean((1, 2)).max() > 65
        for key in poses:
            pivot = key[1]-start
            ages = np.arange(max(0, pivot-4), min(len(ref), pivot+5))
            reference = trajectory(ref[ages], 128)
            for seeds in (hits.get(key, ()), [shot for _, shot in shapes.get(key, ())]):
                ranked = []
                for rank, seed in enumerate(seeds):
                    shot = replace(seed, first=seed.first-int(TICK[pivot]))
                    stream = self.gray[shot.source]
                    if shot.first < 0 or shot.first+TICK[len(ref)-1] >= len(stream):
                        continue
                    error = native_rank(shot, stream, ages, reference)
                    ranked.append((error+.008*rank, shot))
                for _, shot in sorted(ranked, key=lambda pair: pair[0])[:6 if rapid else 4]:
                    s = shot.source
                    stream, top = self.gray[s], self.records[s]["top"]
                    if rapid:
                        pan = track(shot, stream, top, ref, priority, pivot, True)
                        if pan and len(ref) <= 9 and not sustained_motion(pan, stream, ref):
                            continue
                    else:
                        pan = follow(shot, stream, top, ref, priority, True, pivot=pivot)
                    if pan is not None:
                        yield pan

    def plan(self, frames, carry, number):
        """Fuse retrieval, tracking, timing and colour/seam selection for one window."""
        target = 255-target_cells(frames)
        weights = detail_weights(frames)
        priority = seam_weights(target, weights)
        schedule, keys, fine = [], [], {}
        options = {}
        occupied = [set() for _ in frames]
        previous = [None]*64
        for cell, (shot, age, length) in enumerate(carry):
            s = shot.source
            options[cell, 0, length] = [measure(shot, "baseline", self.gray[s], self.rgb[s],
                                                target[:length, cell], weights[:length, cell], start_age=age)]
            previous[cell] = s
            for j in range(length):
                occupied[j].add(footprint(shot, age+j))
        for cell in range(64):
            start = carry[cell][2] if carry else 0
            for a, b in shot_ranges(target[:, cell], weights[:, cell], start, cell):
                ref = target[a:b, cell]
                contrast = ref.std((1, 2))/128
                detail = weights[a:b, cell].mean((1, 2))-1
                poses = []
                if len(ref) <= HORIZON and contrast.max() > .25:
                    for group in np.array_split(np.arange(len(ref)), 2 if len(ref) >= 6 else 1):
                        age = int(group[(contrast[group]+detail[group]*.3).argmax()])
                        if contrast[age] < .2:
                            continue
                        key = (cell, a+age)
                        poses.append(key)
                        if detail[age] > .35 and ref[age].mean() < 128:
                            fine[key] = ref[age]
                schedule.append((cell, a, b, poses))
                keys.extend(poses)
        hits = candidate_shots(self.contours, target, keys, index=self.index, limit=14)
        shapes = shape_search(self.shapes, fine, limit=12, index=self.shape_index, eligible=self.eligible)
        for cell, a, b, poses in schedule:
            ref, weight = target[a:b, cell], weights[a:b, cell]
            reference = trajectory(ref, 128) if poses else None
            choices = []

            def offer(shot):
                s = shot.source
                if s == previous[cell] or any(footprint(shot, j) in occupied[a+j] for j in range(b-a)):
                    return
                option = measure(shot, "alternative", self.gray[s], self.rgb[s], ref, weight)
                if reference is not None:
                    pixels = previews(shot, self.gray[s], range(b-a))
                    option.error += .25*loss(motion_error(reference, trajectory(pixels)))
                choices.append(option)

            if poses:
                for shot in self.proposals(ref, priority[a:b, cell], poses, a, hits, shapes):
                    offer(shot)
            # Keep several real solid takes as fallback even on a brief
            # transition. Rotate their order so adjacent chunks don't rewind.
            pool = self.solids[int(ref.mean() > 127)]
            begin = (cell*29+number*61+a*7) % len(pool)
            added = 0
            for i in range(len(pool)):
                shot = pool[(begin+i) % len(pool)]
                size = len(choices)
                offer(replace(shot, first=shot.first+int(TICK[a])))
                added += len(choices)-size
                if added >= (3 if poses else 6):
                    break
            if not choices:
                raise ValueError(f"No legal ocean shot at window {number}, cell {cell}, offset {a}")
            best = min(choices, key=lambda o: o.error+o.colour)
            best.kind = "baseline"
            options[cell, a, b] = choices
            previous[cell] = best.shot.source
            for j in range(b-a):
                occupied[a+j].add(footprint(best.shot, j))
        plan, _ = optimize(options, target)
        return plan, target
