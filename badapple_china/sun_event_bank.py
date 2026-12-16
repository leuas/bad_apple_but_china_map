"""Use a normalized 1024 coordinate system for matching; decode native RGB only for display."""

import hashlib
import json
from functools import lru_cache

import numpy as np
from PIL import Image

from .sun_events import D, EVENTS, ROOT, SEED
from .sun_matcher import Clip
from .sun_regions import SOLID_WIDTHS, Options, Regions, THRESHOLD, _fields, _limb, sample


def control():
    # Reuse the exact output boxes, observation IDs, transforms and field of view.
    original = json.loads((D/"catalog.json").read_text())["observations"]
    frames = [json.loads(line) for line in (D/"frames.jsonl").read_text().splitlines()][32:56]
    ids = [c[7] for r in frames for c in r["crops"]]
    first = min(ids)
    catalog = []
    for row in original[first:max(ids)+1]:
        path = ROOT / f"{row['id']}_2048.jpg"
        catalog.append(dict(epoch=row["epoch"], id=row["id"], utc=row["utc"], file=path.name,
                            url=row["url"].replace("width=1024", "width=2048"), width=2048,
                            sha256=path.with_suffix(".sha256").read_text()))
    plans = []
    for row in frames:
        current = {tuple(box[:4]): Clip(*box[4:7], box[7]-first, box[8]) for box in row["crops"]}
        plans.append((current, tuple(row["focus"])))
    return {"20240510": catalog}, plans


def timelines(mode):
    data = json.loads((ROOT/"catalog.json").read_text())
    groups = {}
    for date, (_, step, _) in EVENTS.items():
        event = date[:8]
        if mode == "e3" and event != "20240510":
            continue
        groups[event] = data[event][::288//step if mode == "e2" else 1]
    return groups


class Disks:
    """Compact luma per observation. At most 19 simultaneous starts per event."""

    def __init__(self, groups, width, *, fine=False):
        self.groups = groups
        self.rows = []
        self.keys = []
        self.local = []
        self.width = width
        self.scale = width//1024
        self.slices = {}
        for key, series in groups.items():
            self.slices[key] = slice(len(self.rows), len(self.rows)+len(series))
            for i, row in enumerate(series):
                self.keys.append(key)
                self.local.append(i)
                self.rows.append(row)
        self.shape = len(self.rows), width, width, 3
        self.gray = np.empty((len(self.rows), 512, 512), np.uint8)
        if fine:
            self.fine = np.empty((len(self.rows),1024,1024),np.uint8)
        self.invalid = {}
        for key, section in self.slices.items():
            maximum = np.zeros((1024, 1024), np.uint8)
            for i in range(section.start, section.stop):
                row = self.rows[i]
                path = ROOT/row["file"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError(f"Hash mismatch: {path}")
                with Image.open(path) as im:
                    if im.size != (2048, 2048):
                        raise ValueError(f"Invalid disk: {path}")
                    im.draft("L", (1024, 1024))
                    gray = im.convert("L")
                    if fine:
                        self.fine[i] = gray
                    np.maximum(maximum, np.asarray(gray), out=maximum)
                    self.gray[i] = gray.reduce(2)
            self.invalid[key] = np.pad((maximum == 0).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        # A per-render cache avoids keeping an old bank alive in the next run.
        self.load = lru_cache(maxsize=110)(self._load)

    def _load(self, index):
        with Image.open(ROOT/self.rows[index]["file"]) as image:
            if self.width != 2048:
                image = image.resize((self.width, self.width), Image.Resampling.LANCZOS)
            return np.asarray(image.convert("RGB"))

    def __getitem__(self, key):
        if isinstance(key, tuple):
            index, *rest = key
            return self.load(index)[tuple(rest)]
        return self.load(key)

    def native(self, clip):
        return Clip(clip.x*self.scale, clip.y*self.scale, clip.width*self.scale, clip.index, clip.turn)


class EventBank(Regions):
    """Same V3-D field and edge costs; clocks are disjoint slices of one luma array."""

    def __init__(self, disks, length):
        self.gray = disks.gray
        self.golden = True
        self.slices = disks.slices
        self.fields = {}
        limbs = []
        self.count = 0
        # A shift near a limb must be safe in its own event. A conservative
        # common intersection is sufficient for the small edge shortlist.
        bad = np.logical_or.reduce([np.diff(np.diff(v, axis=0), axis=1) > 0 for v in disks.invalid.values()])
        self.invalid = np.pad(bad.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        for n, (key, section) in enumerate(disks.slices.items()):
            gray = self.gray[section]
            if len(gray) < length:
                raise ValueError(f"{key} shorter than experiment")
            rng = np.random.default_rng(SEED+n)
            fields = {}
            for width in sorted({w for sizes in SOLID_WIDTHS.values() for w in sizes}):
                fields[width] = _fields(gray, disks.invalid[key], width, rng, True, duration=min(150, len(gray)-18))
            for span, sizes in SOLID_WIDTHS.items():
                for tone in (0, 1):
                    allowed = sizes[1:] if span == 8 and not tone else sizes
                    sites, cost = (np.concatenate(parts) for parts in zip(*(fields[w][tone] for w in allowed)))
                    sites[:, 3] += section.start
                    cost += 6*np.maximum(0, span*20/sites[:, 2]-1.3)**2
                    self.fields.setdefault((span, tone), []).append((sites, cost))
            limb = _limb(gray, self.invalid, rng, duration=min(150, len(gray)-18))
            limb[:, 3] += section.start
            limbs.append(limb)
            self.count += len(limb) + sum(len(s) for p in fields.values() for s, _ in p)
        self.limb = np.concatenate(limbs)
        for key, groups in self.fields.items():
            self.fields[key] = tuple(np.concatenate(parts) for parts in zip(*groups))

    def field(self, span, tone, times):
        # Reserve space for each event instead of globally pruning all but
        # one high-contrast active region before the diversity pass.
        sites, cost = self.fields[span, tone]
        views = sample(self.gray, sites, times)
        wrong = ((views >= THRESHOLD) != tone).mean((2, 3))
        loss = cost + 135*wrong[:, 0] + 115*wrong.mean(1)
        ids = []
        for section in self.slices.values():
            group = np.flatnonzero((sites[:, 3] >= section.start) & (sites[:, 3] < section.stop))
            take = (320 if tone else 640)//len(self.slices)
            ids.extend(group[np.argpartition(loss[group], take-1)[:take]])
        return Options(sites[ids], loss[ids], views[ids, 0].mean((1, 2)))
