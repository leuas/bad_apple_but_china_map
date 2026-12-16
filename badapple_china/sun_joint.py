"""V4 reranking and measurements. No RGB processing, synthesis or flow warps."""

from collections import Counter

import numpy as np

from .sun_flow import direction_loss, solar_flow, target_flow
from .sun_regions import Options, sample, valid_sites


def _active(v):
    return (v[..., 2] >= .1) & (np.linalg.norm(v[..., :2], axis=-1) >= .05)


def _cos(a, b):
    return np.clip((a*b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1), 1e-6), -1, 1)


def _average(a):
    return float(np.mean(a)) if len(a) else None


def score_playback(records, disks, originals):
    """Only credit motion observed inside actual uninterrupted output runs."""
    target = target_flow(originals)
    pairs, neighbor, runs = [], [], []
    previous = {}
    active = {}
    target_count = valid_count = both_count = 0
    hist = np.zeros(8)
    divergence, coherent = [], []
    for i, row in enumerate(records):
        boxes = [tuple(c[:4]) for c in row["crops"]]
        sites = np.array([(x//disks.scale, y//disks.scale, w//disks.scale,
                           disks.slices[event].start+j, t)
                          for event, (_,_,_,_,x,y,w,j,t) in zip(row["events"],row["crops"])])
        widths = np.array([b[2]-b[0] for b in boxes])
        # Track identity includes the event through its disjoint global clock.
        current = {b:(x,y,w,j-i,t) for b,(x,y,w,j,t) in zip(boxes,sites)}
        for box in list(active):
            if box not in current or current[box] != previous[box]:
                runs.append(active.pop(box))
        previous = current
        for box in current:
            active[box] = active.get(box,0)+1
        targets = np.stack([target(i, box) for box in boxes])
        # Use forward triples only where there are two more exposures.
        room = np.array([disks.slices[e].stop for e in row["events"]]) - sites[:, 3]
        safe = sites.copy()
        safe[:, 3] -= np.maximum(0,3-room)
        patches = sample(disks.gray, safe, np.arange(3), 2)
        sources, details = solar_flow(patches, widths, details=True)
        sources[room<3] = 0
        vectors = np.column_stack((targets, sources))
        row["flow"] = vectors.round(5).tolist()
        row["luma"] = sample(disks.gray, sites, np.array([0]), 2).mean((1,2,3)).round(2).tolist()
        original = np.asarray(originals[i])
        row["target_luma"] = [round(255 - float(original[y//2:b//2,x//2:r//2].mean()),2)
                              for x,y,r,b in boxes]
        if i+2 >= len(records):
            continue
        continuing = np.ones(len(boxes), bool)
        for offset in (1,2):
            other = records[i+offset]
            lookup = {tuple(c[:4]): (e, *c[4:]) for e,c in zip(other["events"],other["crops"])}
            continuing &= np.array([lookup.get(box)==(e,x,y,w,j+offset,t)
                                    for box,e,(_,_,_,_,x,y,w,j,t) in zip(boxes,row["events"],row["crops"])])
        row["flow_continues"] = continuing.tolist()
        moving = _active(targets)
        valid = continuing & _active(sources)
        both = moving & valid
        target_count += int(moving.sum())
        valid_count += int(valid.sum())
        both_count += int(both.sum())
        pairs.extend(vectors[both])
        coherent.extend(details["coherence"][valid])
        hist += details["direction_histogram"][valid].sum(0)
        divergence.extend(details["divergence"][valid & (details["divergence_confidence"]>.1)])
        by_box = {box:v for box,v,good in zip(boxes,sources,valid) if good}
        for (l,t,r,b), v in by_box.items():
            for adj in ((r,t,2*r-l,b),(l,b,r,2*b-t)):
                if adj in by_box:
                    neighbor.append(_cos(v[:2],by_box[adj][:2]))
    runs.extend(active.values())
    p = np.array(pairs).reshape(-1,6)
    cos = _cos(p[:,:2], p[:,3:5])
    speeds = np.linalg.norm(p[:,:2],axis=1), np.linalg.norm(p[:,3:5],axis=1)
    return dict(mean_run=float(np.mean(runs)), median_run=float(np.median(runs)), singletons=runs.count(1),
                pairs=both_count, reliable_target=target_count, reliable_solar=valid_count,
                coverage=both_count/max(1,target_count), cosine=_average(cos),
                angle_deg=_average(np.degrees(np.arccos(cos))),
                speed_mae_px=_average(abs(speeds[0]-speeds[1])), neighbor_cosine=_average(neighbor),
                neighbor_pairs=len(neighbor), coherence=_average(coherent), divergence=_average(divergence),
                direction_histogram=(hist/max(1,hist.sum())).tolist(),
                basis="One vote per moving box t→t+1 with unchanged source for t:t+3, confidence >=0.1 "
                      "and speed >=0.05 output px/frame on both sides. Coverage denominator: moving target boxes "
                      "excluding final two frames. Neighbors: same-size right/below, valid solar flow on both.")


def trend_cost(curves, target):
    """Amplitude, sign, timing and correlation, all in the inverted target domain."""
    centered = curves-curves.mean(1, keepdims=True)
    corr = _cos(centered, target-target.mean())
    step = min(3, len(target)//2)
    change = curves[:, -step:].mean(1) - curves[:, :step].mean(1)
    desired = target[-step:].mean()-target[:step].mean()
    error = abs(curves-target).mean(1)/110
    timing = abs(np.argmax(abs(np.diff(curves)),axis=1)-np.argmax(abs(np.diff(target)))) / len(target)
    return error + .55*(1-corr) + .45*abs(change-desired)/110 + .25*timing


def transient_sites(disks, time, span, horizon):
    """Search actual changes in local means, independently of the static shortlist."""
    width = 32 if span == 1 else 40
    rows = []
    for event, section in disks.slices.items():
        # A few fixed start offsets per event. Evaluate all local patches in
        # the early/later difference image with an integral image, not RGB copies.
        for shift in (0, 9, 18):
            start = section.start + shift
            i = start+time
            delta = disks.gray[i+horizon-1].astype(np.float32) - disks.gray[i]
            integral = np.pad(delta.cumsum(0).cumsum(1), ((1,0),(1,0)))
            w,h = width//2, 3*width//8
            diff = (integral[h:,w:]+integral[:-h,:-w]-integral[h:,:-w]-integral[:-h,w:])/(w*h)
            values = diff[::5,::5]
            y,x = np.nonzero(abs(values)>32)
            if not len(x):
                continue
            ids = np.argsort(-abs(values[y,x]))[:32]
            sites = np.column_stack((x[ids]*10, y[ids]*10, np.full(len(ids),width),
                                     np.full(len(ids),start), np.zeros(len(ids),int)))
            rows.extend(sites[valid_sites(disks.invalid[event],sites)])
    if not rows:
        return None
    sites = np.asarray(rows)
    views = sample(disks.gray, sites, time+np.arange(horizon), 2)
    curves = views.mean((2,3))
    use = (curves.min(1)<63) & (curves.max(1)>63)
    return (sites[use],views[use],curves[use]) if use.any() else None


class MotionPolicy:
    def __init__(self, mode, disks, frames):
        self.mode, self.disks = mode, disks
        self.target = target_flow(frames)
        self.end = len(frames)
        self.counts = Counter()

    def retention(self, keep, views, goals, ages):
        if self.mode == "c":
            # A brief hole in a moving edge is preferable to two hard cuts.
            error = ((views>=63) != (goals>=.5)).mean((2,3))
            coverage = goals[:,0].mean((1,2))
            edge = (coverage>.07) & (coverage<.93)
            keep |= edge & (ages<4) & (error[:,0]<.43) & (error[:,1]<.36)
        if self.mode in ("b", "c"):
            # Let a genuine threshold crossing finish when the observed shape
            # improves by itself over the next three exposures.
            error = ((views>=63) != (goals>=.5)).mean((2,3))
            improving = (error[:,0]<.43) & (error[:,2]<.19) & (error[:,1]<error[:,0])
            moving = abs(views[:,0].mean((1,2))-views[:,2].mean((1,2))) > 12
            keep = keep | (moving & improving)
        return keep

    def begin(self, time, goals, current):
        self.time, self.goals = time, goals
        self.transients = {}
        self.neighbors = {}
        if self.mode == "c" and current and time+2 < self.end:
            sites = np.array([(c.x,c.y,c.width,c.index,c.turn) for c in current.values()])
            widths = np.array([node.span*20 for node in current])
            flow = solar_flow(sample(self.disks.gray, sites, time+np.arange(3), 2),widths)
            self.neighbors = {n.box:f for n,f in zip(current,flow) if _active(f)}

    def forecast(self, node, options):
        if self.mode not in ("b","c") or node.span>2 or self.end-self.time<6:
            return options
        goal = self.goals[node][self.time:self.time+18].astype(np.float32)/255
        shape = goal.mean((1,2))
        if abs(shape[-3:].mean()-shape[:2].mean()) < .48:
            return options
        if node.span not in self.transients:
            self.transients[node.span] = transient_sites(self.disks, self.time, node.span, len(goal))
        candidates = self.transients[node.span]
        if candidates is None:
            return options
        sites, views, curves = candidates
        valid = ((curves[:,0]>=63) == (shape[0]>=.5)) & ((curves[:,-1]>=63) == (shape[-1]>=.5))
        wrong = ((views>=63) != (goal>=.5)).mean((2,3))
        valid &= (wrong[:,0]<.30) & (wrong.mean(1)<.35)
        if not valid.any():
            return options
        self.counts["transition_shortlists"] += 1
        loss = options.loss.min() + 18*wrong[valid,0] + 10*wrong[valid].mean(1)
        return Options(np.vstack((options.sites,sites[valid])), np.r_[options.loss,loss],
                       np.r_[options.mean,curves[valid,0]])

    def rerank(self, node, options, loss):
        if self.time+2 >= self.end:
            return loss
        goal = self.goals[node][self.time:self.time+20].mean((1,2))/255
        target = self.target(self.time, node.box)
        curve = self.mode in ("b","c") and len(goal)>=6 and np.ptp(goal)>.34
        direction = self.mode in ("a","c") and _active(target)
        adjacent = []
        if self.mode == "c" and goal[0]>.18:
            l,t,r,b = node.box
            for box in ((r,t,2*r-l,b),(l,b,r,2*b-t),(2*l-r,t,l,b),(l,2*t-b,r,t)):
                if box in self.neighbors:
                    adjacent.append(self.neighbors[box])
        if not (curve or direction or adjacent):
            return loss
        ids = np.argsort(loss)[:16]
        ids = ids[loss[ids] <= loss[ids[0]] + 10]
        views = sample(self.disks.gray, options.sites[ids], self.time+np.arange(len(goal) if curve else 3), 2)
        score = loss[ids].copy()
        if curve:
            history = views.mean((2,3))
            cost = trend_cost(history, 13+118*goal)
            score += (9 if self.mode=="b" else 7)*cost
            self.counts["curve_trials"] += 1
        if direction or adjacent:
            source = solar_flow(views[:,:3], np.full(len(ids),node.span*20))
            if direction:
                score += 15*direction_loss(target,source)
                if self.mode == "c":
                    # Avoid selecting accidental agreement at a single instant.
                    # Look ahead along the same source clock, not a warped ROI.
                    if self.time+4 < self.end:
                        later = self.target(self.time+2, node.box)
                        if _active(later):
                            future = sample(self.disks.gray, options.sites[ids], self.time+2+np.arange(3), 2)
                            score += 8*direction_loss(later, solar_flow(future,np.full(len(ids),node.span*20)))
                    score -= 4*source[:,2]*_active(source)
                self.counts["direction_trials"] += 1
            if adjacent:
                shared = np.mean(adjacent,axis=0)
                score += 9*direction_loss(shared,source)
                self.counts["neighbor_trials"] += 1
            self.neighbors[node.box] = source[score.argmin()]
        self.counts["changed_winner"] += int(score.argmin()!=0)
        result = np.full_like(loss, np.inf)
        result[ids] = score
        return result

    def report(self):
        return dict(self.counts)
