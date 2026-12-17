"""Mine and search natural foam geometry. Masks here are descriptors, never render inputs."""

import json
from dataclasses import replace
from pathlib import Path

import cv2
import faiss
import numpy as np
from PIL import Image, ImageDraw

from .ocean import CYAN, INK, MUTED, WHITE, label
from .ocean_detail import detail_weights, export_detail, follow, score
from .ocean_match import HORIZON, THRESHOLD, TICK, Shot, footprint, grid
from .ocean_sources import COUNT, DIV, RATE, START, audit, proxies, read_video

KINDS = ("ribbon", "fork", "tip", "isolated", "arc", "filament")
INDEX = "foam_shapes.npz"
STRIDE = 9
FUTURE = 8  # native frames, roughly a third of a second
GEOMETRY = np.dtype([
    ("length", "f4"), ("width", "f4"), ("angle", "f4"), ("bend", "f4"),
    ("taper", "f4"), ("branches", "u1"), ("ends", "u1"), ("flanks", "f4"),
    ("tags", "u1"),
])


def thinning_tables():
    """Zhang–Suen deletion rules indexed by clockwise neighbours, starting north."""
    bits = (np.arange(256)[:, None] >> np.arange(8)) & 1
    transitions = ((bits == 0) & (np.roll(bits, -1, axis=1) == 1)).sum(1)
    n, e, s, w = bits[:, ::2].T.astype(bool)
    remove = (bits.sum(1) >= 2) & (bits.sum(1) <= 6) & (transitions == 1)
    return (np.uint8(~(remove & ~(n & e & s) & ~(e & s & w))),
            np.uint8(~(remove & ~(n & e & w) & ~(n & s & w))),
            np.uint8(transitions))


PASS1, PASS2, CROSSINGS = thinning_tables()
NEIGHBOURS = np.float32([[128, 1, 2], [64, 0, 4], [32, 16, 8]])


def skeletons(masks):
    """Thin a stack of 24x32 binary regions, separated by black padding."""
    batch = np.pad(masks, ((0, 0), (1, 1), (1, 1))).reshape(-1, 34)
    while True:
        before = cv2.countNonZero(batch)
        for table in (PASS1, PASS2):
            code = cv2.filter2D(batch, -1, NEIGHBOURS, borderType=cv2.BORDER_CONSTANT)
            batch &= cv2.LUT(code, table)
        if cv2.countNonZero(batch) == before:
            break
    code = cv2.filter2D(batch, -1, NEIGHBOURS, borderType=cv2.BORDER_CONSTANT)
    crossings = cv2.LUT(code, CROSSINGS) * batch
    return [v.reshape(-1, 26, 34)[:, 1:-1, 1:-1] for v in (batch, crossings)]


def dominant(preview):
    """Ignore disconnected flecks; do not join separate bands across a real gap."""
    mask = np.uint8(preview >= THRESHOLD)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count == 1:
        return None
    k = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    _, _, w, h, area = stats[k]
    if max(w, h) < 11 or area < 21 or area < .58 * mask.sum():
        return None
    return np.uint8(labels == k)


def geometry(masks):
    """Measurements in oriented 32x24 coordinates, including endpoint and junction maps."""
    spine, crossings = skeletons(masks)
    ends = crossings == 1
    forks = crossings >= 3
    result = np.zeros(len(masks), GEOMETRY)
    for i, mask in enumerate(masks):
        y, x = np.nonzero(mask)
        points = np.column_stack((x, y)).astype(np.float32)
        centre, axes = cv2.PCACompute(points, mean=None)
        along, across = ((points-centre) @ axes.T).T
        length = np.ptp(along)+1
        width = len(points)/length
        angle = np.arctan2(axes[0, 1], axes[0, 0])
        bins = np.minimum(4, ((along-along.min())*5/length).astype(int))
        sizes = np.bincount(bins, minlength=5)
        offsets = np.bincount(bins, weights=across, minlength=5)/np.maximum(sizes, 1)
        bend = abs(offsets[2] - .5*(offsets[0]+offsets[4]))/length
        taper = 1 - min(sizes[0], sizes[-1])/max(sizes[0], sizes[-1], 1)
        branches = cv2.connectedComponents(np.uint8(forks[i]))[0]-1
        tips = int(ends[i].sum())
        # A true free-standing line has water on *both* sides, unlike a
        # white half-plane or a feature squeezed against a crop edge.
        sy, sx = np.nonzero(spine[i])
        dx, dy = np.rint(axes[1]*(width*.65+2)).astype(int)
        surrounded = (sx >= abs(dx)) & (sx < 32-abs(dx)) & (sy >= abs(dy)) & (sy < 24-abs(dy))
        u, v = sx[surrounded], sy[surrounded]
        flanks = np.sum((mask[v+dy, u+dx] | mask[v-dy, u-dx]) == 0)/max(1, len(sx))
        slender = length >= 13 and length >= 2.45*width
        flags = (slender and branches <= 1, branches >= 1 and tips >= 3 and length >= 14,
                 slender and taper > .51 and tips >= 1, slender and flanks >= .7,
                 length >= 14 and bend >= .105 and branches <= 1,
                 slender and width <= 3.2 and flanks >= .55)
        tags = sum(1 << j for j, valid in enumerate(flags) if valid)
        result[i] = length, width, angle, bend, taper, branches, tips, flanks, tags
    return result, spine, ends, forks


def samples(frames, top):
    """New dense scan: all four scales, both orientations, with temporal context."""
    h, w = frames.shape[1:]
    for t in range(FUTURE, len(frames)-FUTURE, 8):
        for scale in (1, 2, 3, 4):
            rows, cols = h//scale, w//scale
            images = [cv2.resize(frames[t+dt, :rows*scale, :cols*scale], (cols, rows),
                                 interpolation=cv2.INTER_AREA) for dt in (0, 4, FUTURE)]
            g = images[0]
            channels = np.float32(np.stack((g >= THRESHOLD, g > 157, g < 92), axis=2))
            for turn, (cw, ch) in enumerate(((32, 24), (24, 32))):
                ratios = cv2.blur(channels, (cw, ch), anchor=(0, 0))[:rows-ch+1:STRIDE, :cols-cw+1:STRIDE]
                bright, white, dark = ratios.transpose(2, 0, 1)
                valid = (bright > .04) & (bright < .46) & (white > .025) & (dark > .5)
                unit = scale * DIV
                valid[np.arange(len(valid))*STRIDE*unit < top] = False
                y, x = np.where(valid)
                if not len(x):
                    continue
                crops = [np.rot90(grid(im, cw, ch, STRIDE)[y, x], turn, (1, 2)) for im in images]
                anchors = np.column_stack(np.broadcast_arrays(t, x*STRIDE*unit, y*STRIDE*unit,
                                                               cw*unit, ch*unit, turn))
                yield anchors, crops


def foam_colour(rgb, anchor, mask):
    """Mean colour on the bright component, not the surrounding water or sand."""
    t, x, y, w, h, turn = anchor
    step = DIV * 3
    crop = rgb[t, y//step:(y+h)//step, x//step:(x+w)//step]
    return cv2.resize(np.rot90(crop, turn), (32, 24), interpolation=cv2.INTER_LINEAR)[mask != 0].mean(0)


def mine(frames, source, top, rgb):
    for anchors, (g, mid, last) in samples(frames, top):
        # The shape need not stay still, but reject static glints and
        # single-frame flashes. Measure persistence over the same rectangle.
        change = np.abs(g.astype(np.int16)-last).mean((1, 2))
        still_bright = np.minimum((mid >= THRESHOLD).mean((1, 2)), (last >= THRESHOLD).mean((1, 2)))
        masks, indices = [], []
        for i in np.flatnonzero((change >= 4) & (still_bright > .025) & (still_bright < .75)):
            mask = dominant(g[i])
            if mask is not None:
                indices.append(i)
                masks.append(mask)
        if not masks:
            continue
        masks = np.stack(masks)
        shape, spine, ends, forks = geometry(masks)
        keep = shape["tags"] != 0
        if not keep.any():
            continue
        idx = np.array(indices)[keep]
        overlap = []
        for future in (mid[idx], last[idx]):
            bright = future >= THRESHOLD
            overlap.append((bright & masks[keep]).sum((1, 2))/(bright | masks[keep]).sum((1, 2)))
        colours = [foam_colour(rgb, anchor, mask) for anchor, mask in zip(anchors[idx], masks[keep])]
        yield dict(anchor=np.column_stack((np.full(len(idx), source), anchors[idx])).astype(np.int32),
                   foam_rgb=np.rint(colours).astype(np.uint8),
                   gray=g[idx], shape=shape[keep], motion=change[idx].astype(np.float32),
                   persistence=np.mean(overlap, axis=0).astype(np.float32),
                   **{key: np.packbits(val[keep], axis=2) for key, val in
                      zip(("mask", "spine", "endpoints", "junctions"), (masks, spine, ends, forks))})


def build(data, records):
    chunks = []
    for s, record in enumerate(records):
        gray, rgb = proxies(data, [record])
        parts = list(mine(gray[0], s, record["top"], rgb[0]))
        if parts:
            chunks.append({k: np.concatenate([part[k] for part in parts]) for k in parts[0]})
        print(f"{record['id']}: {sum(len(p['anchor']) for p in parts)} shapes", flush=True)
    if not chunks:
        raise ValueError("No usable natural foam shapes")
    arrays = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}
    temp = data / "foam_shapes.tmp.npz"
    np.savez(temp, source_ids=[r["id"] for r in records], hashes=[r["sha256"] for r in records],
             kinds=KINDS, **arrays)
    temp.replace(data / INDEX)
    print(f"{len(arrays['anchor'])} distinct position/time/scale anchors", flush=True)


def load(data, records):
    with np.load(data / INDEX, allow_pickle=False) as archive:
        if ("foam_rgb" not in archive or archive["source_ids"].tolist() != [r["id"] for r in records] or
                archive["hashes"].tolist() != [r["sha256"] for r in records] or
                archive["kinds"].tolist() != list(KINDS)):
            raise ValueError("Shape catalogue does not match the reviewed files; rebuild with ocean-shapes")
        return {key: archive[key] for key in archive.files}


def usable(bank):
    """Screen slow rock outlines and gold reflections without modifying colour."""
    red, green, blue = bank["foam_rgb"].astype(np.int16).T
    return ((bank["motion"] >= 9) & (red-blue < 30) & (green >= 126) &
            ((bank["persistence"] < .92) | (bank["motion"] >= 16)))


def vector(gray, shapes, masks, spines, ends, forks):
    """Pool geometry at several resolutions. Doubled angles identify an undirected axis."""
    def pool(images, size):
        return images.reshape(len(images), 24//size, size, 32//size, size).mean(
            (2, 4), dtype=np.float32).reshape(len(images), -1)

    angle = 2*shapes["angle"]
    stats = np.column_stack((shapes["length"]/10, shapes["width"]/3, np.cos(angle), np.sin(angle),
                             4*shapes["bend"], shapes["taper"], shapes["flanks"],
                             np.minimum(shapes["branches"], 3), np.minimum(shapes["ends"], 5)*.5))
    return np.hstack((pool(gray >= THRESHOLD, 2), pool(masks, 2), 3*pool(spines, 4),
                      10*pool(ends, 4), 10*pool(forks, 4), stats)).astype(np.float32)


def shape_vectors(bank, eligible):
    for start in range(0, len(eligible), 4096):
        sl = eligible[start:start+4096]
        bits = [np.unpackbits(bank[k][sl], axis=2) for k in ("mask", "spine", "endpoints", "junctions")]
        yield vector(bank["gray"][sl], bank["shape"][sl], *bits)


def shape_search(bank, queries, limit=24, *, index=None, eligible=None):
    """Return (catalogue row, anchored Shot) pairs. Only query descriptors are flipped."""
    if not queries:
        return {}
    entries = []
    for key, q in queries.items():
        mask = dominant(q)
        if mask is None or mask.mean() > .5:
            continue
        for transform, axes in enumerate(((), (1,), (0, 1), (0,))):
            entries.append((key, transform, np.flip(q, axes), np.flip(mask, axes)))
    if not entries:
        return {}
    gray = np.stack([e[2] for e in entries])
    masks = np.stack([e[3] for e in entries])
    shapes, spines, ends, forks = geometry(masks)
    query = vector(gray, shapes, masks, spines, ends, forks)
    if eligible is None:
        eligible = np.flatnonzero(usable(bank))
    if not len(eligible):
        return {}
    if index is None:
        index = faiss.IndexFlatL2(query.shape[1])
        for block in shape_vectors(bank, eligible):
            index.add(block)
    distance, indices = index.search(query, min(len(eligible), limit*3))
    indices = eligible[indices]
    ranked = {}
    for j, (key, flip, _, _) in enumerate(entries):
        if shapes[j]["tags"]:
            ranked.setdefault(key, []).extend(zip(distance[j], indices[j], [flip]*indices.shape[1]))
    results = {}
    for key, matches in ranked.items():
        selected = results[key] = []
        for _, idx, flip in sorted(matches):
            s, t, x, y, w, h, turn = bank["anchor"][idx].tolist()
            if any(old.source == s and abs(old.first-t) < 16 and abs(old.x-x) < w/3
                   and abs(old.y-y) < h/3 for _, old in selected):
                continue
            selected.append((int(idx), Shot(s, t, x, y, w, h, turn+2*(flip//2), bool(flip % 2))))
            if len(selected) == limit:
                break
    return results


def balanced_forks(bank):
    """Reject short burrs, nearly parallel arms and a junction far out on one limb."""
    shape = bank["shape"]
    ids = np.flatnonzero((shape["branches"] == 1) & (shape["ends"] == 3) & (shape["width"] < 8.5))
    endpoints = np.unpackbits(bank["endpoints"][ids], axis=2)
    junctions = np.unpackbits(bank["junctions"][ids], axis=2)
    tips = np.column_stack(np.where(endpoints)[1:]).reshape(-1, 3, 2)
    centre = np.column_stack([(junctions*axis).sum((1, 2))/junctions.sum((1, 2))
                              for axis in np.indices((24, 32))])
    arms = tips-centre[:, None]
    lengths = np.linalg.norm(arms, axis=-1)
    directions = arms/np.maximum(lengths[:, :, None], .1)
    cosine = (directions*np.roll(directions, 1, axis=1)).sum(-1)
    valid = (cosine.max(1) < .25) & (lengths.min(1) >= 5) & (lengths.max(1) < 3*lengths.min(1))
    return ids[valid]


def ranked_examples(bank, kind, limit, excluded=()):
    """Choose representative geometry with contrast, temporal support and source diversity."""
    shape = bank["shape"]
    ids = (balanced_forks(bank) if kind == "fork" else
           np.flatnonzero(shape["tags"] & (1 << KINDS.index(kind))))
    ids = ids[usable(bank)[ids]]
    m = shape[ids]
    ratio = m["length"]/m["width"]
    quality = np.minimum(1, ratio/6)
    if kind == "fork":
        quality = np.minimum(1, m["length"]/21) * np.minimum(1, 5/m["width"])
    elif kind == "tip":
        quality = m["taper"] * (m["branches"] == 0) * np.minimum(1, ratio/4) * (.5+.5*m["flanks"])
    elif kind == "arc":
        quality = np.minimum(1, m["bend"]*4) * (m["branches"] == 0) * (m["ends"] == 2) * np.minimum(1, 5/m["width"])
    else:
        quality *= (m["branches"] == 0) * (m["ends"] == 2) * m["flanks"]
        if kind == "ribbon":
            quality *= np.minimum(1, m["width"]/4) * (1-m["taper"]*.6)
        if kind == "isolated":
            quality *= (m["width"] > 4)
    gray = bank["gray"][ids]
    component = np.unpackbits(bank["mask"][ids], axis=2)
    edge = component[:, [0, -1]].sum((1, 2)) + component[:, :, [0, -1]].sum((1, 2))
    brightness = (component*gray).sum((1, 2))/component.sum((1, 2))
    # Prefer visible, well isolated foam. A partial rock boundary can also
    # produce a perfectly valid skeleton, but is a poor catalogue illustration.
    score = (quality + .4*np.clip((brightness-150)/50, 0, 1) + .25*m["flanks"]
             + .25*bank["persistence"][ids] + .25*np.minimum(1, bank["motion"][ids]/30)
             - .45*np.minimum(1, edge/16))
    chosen = []
    sources = {}
    for idx in ids[np.argsort(-score)]:
        source, t = bank["anchor"][idx, :2]
        if idx in excluded or sources.get(source, 0) >= max(1, limit//4):
            continue
        if any(source == bank["anchor"][other, 0] and abs(t-bank["anchor"][other, 1]) < 48 for other in chosen):
            continue
        chosen.append(int(idx))
        sources[source] = sources.get(source, 0)+1
        if len(chosen) == limit:
            break
    return chosen


def describe(bank, idx):
    s, t, x, y, w, h, turn = bank["anchor"][idx].tolist()
    shape = bank["shape"][idx]
    return dict(row=idx, id=str(bank["source_ids"][s]), frame=t, seconds=round(t/RATE, 4),
                rect=[x, y, w, h], ccw=90*turn, checked_frames=[t, t+4, t+FUTURE],
                kinds=[kind for j, kind in enumerate(KINDS) if shape["tags"] & (1 << j)],
                geometry={k: shape[k].item() for k in GEOMETRY.names if k != "tags"},
                endpoints_xy=np.argwhere(np.unpackbits(bank["endpoints"][idx], axis=1))[:, ::-1].tolist(),
                junctions_xy=np.argwhere(np.unpackbits(bank["junctions"][idx], axis=1))[:, ::-1].tolist(),
                foam_rgb=bank["foam_rgb"][idx].tolist(),
                persistence=float(bank["persistence"][idx]), motion=float(bank["motion"][idx]))


def gallery(data, output, bank, kinds=KINDS):
    """Unaltered RGB contact sheet with a separate descriptor alongside each crop."""
    sheet = Image.new("RGB", (1920, 115+len(kinds)*200), INK)
    draw = ImageDraw.Draw(sheet)
    label(draw, 42, 33, "OCEAN    /    FOAM SHAPES", 36, WHITE)
    label(draw, 1870, 43, "NATIVE CROP     +     SHAPE DESCRIPTOR     /     32 x 24", 19, CYAN, "rt")
    examples, used = {}, set()
    requests = {}
    for row, kind in enumerate(kinds):
        y = 110+row*200
        indices = ranked_examples(bank, kind, 5, used)
        used.update(indices)
        examples[kind] = [describe(bank, idx) for idx in indices]
        label(draw, 42, y+52, "Y-FORK" if kind == "fork" else kind.upper(), 22, CYAN)
        eligible = usable(bank)
        count = np.count_nonzero(eligible[balanced_forks(bank)]) if kind == "fork" else np.count_nonzero(
            bank["shape"]["tags"][eligible] & (1 << KINDS.index(kind)))
        label(draw, 42, y+88, f"{count:,}", 19)
        for col, idx in enumerate(indices):
            x = 200+col*336
            shot = Shot(*bank["anchor"][idx].tolist())
            source = bank["source_ids"][shot.source]
            requests.setdefault(source, {}).setdefault(shot.first, []).append((shot, x, y))
            diagram = np.zeros((24, 32, 3), np.uint8)
            for name, colour in (("mask", (36, 83, 106)), ("spine", (52, 225, 214)),
                                 ("endpoints", (255, 255, 255)), ("junctions", (255, 156, 61))):
                diagram[np.unpackbits(bank[name][idx], axis=1) > 0] = colour
            sheet.paste(Image.fromarray(diagram).resize((96, 72), Image.Resampling.NEAREST), (x+208, y+28))
            label(draw, x, y+155, f"{source}    /    {shot.first/RATE:.2f} s", 16, WHITE)
            label(draw, x+208, y+112, f"#{idx}", 14, MUTED)
    for source, queue in requests.items():
        cap = cv2.VideoCapture(str(data / f"{source}.mp4"))
        try:
            for t in range(max(queue)+1):
                if not cap.grab():
                    raise ValueError(f"Cannot read {source} frame {t}")
                if t not in queue:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode {source} frame {t}")
                for shot, x, y in queue[t]:
                    crop = shot.extract(frame, 0, size=(192, 144))
                    sheet.paste(Image.fromarray(crop[:, :, ::-1]), (x, y))
        finally:
            cap.release()
    name = "shapes" if len(kinds) > 1 else kinds[0]
    sheet.save(output / f"{name}.png")
    (output / f"{name}.json").write_text(json.dumps(examples, indent=2))


def inspect_row(data, output, bank, row):
    """Replay the actual anchor, with the same rectangle held throughout."""
    if not 0 <= row < len(bank["anchor"]):
        raise ValueError(f"Expected --row from 0 to {len(bank['anchor'])-1}")
    info = describe(bank, row)
    shot = Shot(*bank["anchor"][row].tolist())
    first = shot.first - FUTURE
    last = shot.first + FUTURE
    stills = []
    for t, frame in enumerate(read_video(data / f"{info['id']}.mp4")):
        if t < first:
            continue
        tile = shot.extract(frame, 0, size=(320, 240))
        stills.append(Image.fromarray(tile[:, :, ::-1]))
        if t == last:
            break
    if len(stills) != last-first+1:
        raise ValueError("Incomplete source for catalogue replay")
    info.update(first=first, last=last, eligible=bool(usable(bank)[row]))
    (output / f"shape_{row}.json").write_text(json.dumps(info, indent=2))
    # Lossless APNG inspector only, not a resampled source for the mosaic.
    stills[0].save(output / f"shape_{row}.png", save_all=True, append_images=stills[1:],
                   duration=round(1000/RATE), loop=0)


def catalogue(data, output, kind=None, rebuild=False, row=None):
    cv2.setNumThreads(1)
    records = audit(data, output)
    if rebuild or not (data / INDEX).exists():
        build(data, records)
    bank = load(data, records)
    if row is not None:
        inspect_row(data, output, bank, row)
        return
    tags = bank["shape"]["tags"]
    eligible = usable(bank)
    report = dict(anchors=len(tags), eligible=int(eligible.sum()),
                  by_kind={k: int(np.count_nonzero(tags[eligible] & (1 << i))) for i, k in enumerate(KINDS)},
                  balanced_forks=int(eligible[balanced_forks(bank)].sum()),
                  persistence_at_least_half=int((bank["persistence"][eligible] >= .5).sum()),
                  by_source={str(key): int(np.count_nonzero(bank["anchor"][:, 0] == s))
                             for s, key in enumerate(bank["source_ids"])})
    (output / "shape_counts.json").write_text(json.dumps(report, indent=2))
    print(report["by_kind"], flush=True)
    gallery(data, output, bank, (kind,) if kind else KINDS)


def windows(rows, target, weights):
    """Keep cut times fixed, choosing up to four query poses per V3 shot."""
    for cell in range(64):
        cuts = [i for i, row in enumerate(rows) if row["cells"][cell]["age"] == 0] + [COUNT]
        for a, b in zip(cuts, cuts[1:]):
            strength = weights[a:b, cell].mean((1, 2))-1
            active = (strength > .7) & (target[a:b, cell].mean((1, 2)) < 110)
            keys = []
            if b-a <= HORIZON and active.sum() >= 2:
                for group in np.array_split(np.flatnonzero(active), 4):
                    if len(group):
                        keys.append((cell, a+int(group[strength[group].argmax()])))
            yield cell, a, b, keys


def choose_shape(base, keys, a, ref, priority, hits, gray, colour, records, blocked, occupied):
    base_cost = score(base, gray[base.source], colour[base.source], ref, priority)
    best, best_cost, winner = base, base_cost, None
    rapid = np.abs(np.diff(ref.astype(np.float32), axis=0)).mean((1, 2)).max() > 75
    for key in keys:
        pivot = key[1]-a
        for idx, seed in hits.get(key, [])[:72 if rapid else 12]:
            s = seed.source
            if s in blocked:
                continue
            start = seed.first-int(TICK[pivot])
            candidate = follow(replace(seed, first=start), gray[s], records[s]["top"],
                               ref, priority, True, pivot=pivot)
            if candidate is None:
                continue
            _, x, y = candidate.at(pivot)
            if abs(x-seed.x) > .25*seed.width or abs(y-seed.y) > .25*seed.height:
                continue
            if any(footprint(candidate, j) in occupied[a+j] for j in range(len(ref))):
                continue
            cost = score(candidate, gray[s], colour[s], ref, priority)
            if cost < best_cost:
                best, best_cost = candidate, cost
                winner = dict(row=idx, pose=START+key[1], original_cost=base_cost, cost=cost)
    return best, winner


def match_shapes(rows, records, target, weights, hits, gray, colour, choose=choose_shape):
    """Substitute only winning whole takes. Reserve every other cell's fallback."""
    by_id = {r["id"]: i for i, r in enumerate(records)}
    plan = [[None]*64 for _ in range(COUNT)]
    occupied = [{(by_id[c["id"]], c["frame"], *c["rect"]) for c in r["cells"]} for r in rows]
    winners = []
    for cell, a, b, keys in windows(rows, target, weights):
        entries = [r["cells"][cell] for r in rows[a:b]]
        first = entries[0]
        best = Shot(by_id[first["id"]], first["frame"], *first["rect"], first["ccw"]//90, first["mirror"],
                    positions=tuple(tuple(c["rect"][:2]) for c in entries))
        for j in range(b-a):
            occupied[a+j].remove(footprint(best, j))
        if any(key in hits for key in keys):
            ref, priority = target[a:b, cell], weights[a:b, cell]
            blocked = set()
            if a:
                blocked.add(plan[a-1][cell][0].source)
            if b < COUNT:
                blocked.add(by_id[rows[b]["cells"][cell]["id"]])
            best, winner = choose(best, keys, a, ref, priority, hits, gray, colour, records, blocked, occupied)
            if winner:
                winners.append(dict(cell=cell, start=START+a, stop=START+b, **winner))
        for j in range(b-a):
            occupied[a+j].add(footprint(best, j))
            plan[a+j][cell] = (best, j)
        if cell % 8 == 7 and b == COUNT:
            print(f"Tracked {cell+1}/64 cells, {len(winners)} replacements", flush=True)
    return plan, winners


def render_shapes(data, output, source, baseline, *, motion=False):
    from .ocean import original

    if motion:
        from .ocean_motion import choose
        versions, limit, filename = ("v4", "v5"), 96, "motion_matches.json"
    else:
        choose = choose_shape
        versions, limit, filename = ("v3", "v4"), 72, "shape_matches.json"
    if output.resolve() == baseline.resolve():
        raise ValueError("Keep the experiment separate from its baseline")
    if not (data / INDEX).is_file() or not (baseline / "b1_tracks.json").is_file() or not (baseline / "b1_main.mp4").is_file():
        previous = "--shapes" if motion else "--detail"
        raise FileNotFoundError(f"Run ocean-shapes and ocean-video {previous} first")
    rows = json.loads((baseline / "b1_tracks.json").read_text())
    frames, cells, pts = original(source)
    if [row["pts"] for row in rows] != pts:
        raise ValueError("The baseline timeline and supplied original are not aligned")
    cv2.setNumThreads(1)
    faiss.omp_set_num_threads(4)
    records = audit(data, output)
    target, weights = 255-cells, detail_weights(frames)
    queries = {k: target[k[1], k[0]] for _, _, _, keys in windows(rows, target, weights) for k in keys}
    bank = load(data, records)
    hits = shape_search(bank, queries, limit=limit)
    print(f"Matching {len(hits)} poses against {usable(bank).sum()} shapes", flush=True)
    gray, colour = proxies(data, records)
    plan, winners = match_shapes(rows, records, target, weights, hits, gray, colour, choose)
    del gray, colour
    for entry in winners:
        if "row" in entry:
            entry["anchor"] = describe(bank, entry["row"])
    (output / filename).write_text(json.dumps(winners, indent=2))
    print(f"Replaced {len(winners)} complete shots without adding cuts", flush=True)
    export_detail(data, output, source, baseline, records, frames, cells, pts, plan, versions)
