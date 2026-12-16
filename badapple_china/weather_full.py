"""Feature-length V5: one global shot schedule, bounded memory and resumable passes."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import cv2
import faiss
import numpy as np

from .render import FPS
from .weather_ahi import FLOW_EVENTS
from .weather_joint import _sides, _views, joint_targets, optimize_grid
from .weather_long import _save, atlas, plan_shots
from .weather_match import blocks


class Movie:
    """Use actual decoded ordinals, including the nonzero first video PTS."""

    def __init__(self, path):
        self.path = path
        data = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "frame=best_effort_timestamp_time", "-of", "json", str(path),
        ]))
        self.pts = np.array([float(f["best_effort_timestamp_time"]) for f in data["frames"]])
        if len(self.pts) < FPS or np.max(abs(self.pts-self.pts[0]-np.arange(len(self.pts))/FPS)) > .5/FPS:
            raise ValueError("Earth Weather needs a constant 30 fps video")

    def __len__(self):
        return len(self.pts)

    def frames(self, start, stop):
        cmd = ["ffmpeg", "-v", "error", "-threads", "2", "-i", str(self.path), "-vf",
               f"trim=start_frame={start}:end_frame={stop},scale=512:384",
               "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        size = 384*512*3
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as process:
            for i in range(start, stop):
                buf = process.stdout.read(size)
                if len(buf) != size:
                    raise ValueError(f"Source ended at frame {i}")
                yield np.frombuffer(buf, np.uint8).reshape(384, 512, 3)
        if process.returncode:
            raise RuntimeError("Source decoding failed")

    def __iter__(self):
        return self.frames(0, len(self))

    def __getitem__(self, interval):
        a, b, step = interval.indices(len(self))
        if step != 1:
            raise ValueError("Only continuous slices are supported")
        result = np.empty((b-a, 384, 512, 3), np.uint8)
        for i, rgb in enumerate(self.frames(a, b)):
            result[i] = rgb
        return result

    def blocks(self):
        return blocks(self)


def refine_batches(source, shots, luma, scans, poses, budgets, flips, folder):
    """Never split a path at a batch edge. Supply fixed borders of adjacent shots."""
    checkpoint = folder / "refining.npz"
    cursor = 0
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            cursor = int(saved["cursor"])
            poses[:] = saved["poses"]
            budgets[:] = saved["budgets"]
    while cursor < len(shots):
        a = shots[cursor].start
        end = cursor + 1
        while end < len(shots) and shots[end].start < a+150:
            end += 1
        batch = shots[cursor:end]
        b = max(s.stop for s in batch)
        local = [replace(s, start=s.start-a, stop=s.stop-a) for s in batch]
        targets = joint_targets(source[a:b], adaptive=True, flips=[t-a for t in flips if a < t < b])
        borders = [np.empty_like(side) for side in _sides(targets[:, :, 0])]
        # The shared edge cost must not see uninitialized data on either side of
        # the batch. Populate only the cells which won't be filled by descent.
        frozen = np.ones(scans[a:b].shape, bool)
        for s in local:
            frozen[s.start:s.stop, s.cell] = False
        for i, cell in zip(*np.nonzero(frozen)):
            t = a+i
            view = _views(luma[scans[t, cell]], poses[t, cell][None])[0]
            for dest, side in zip(borders, _sides(view)):
                dest[i, cell] = side
        optimize_grid(targets, local, luma, scans[a:b], poses[None, a:b], budgets[a:b],
                      adaptive=True, moving_only=True, borders=borders)
        del targets, borders
        cursor = end
        _save(checkpoint, poses=poses, budgets=budgets, cursor=cursor)
        print(f"Refined {cursor}/{len(shots)} shots", flush=True)


def check_space(path, minimum_mib):
    if shutil.disk_usage(path).free < minimum_mib << 20:
        raise OSError(f"Less than {minimum_mib} MiB free; free space and rerun --full to resume")


def full_video(root: Path, video: Path, out: Path):
    cv2.setNumThreads(2)
    faiss.omp_set_num_threads(3)
    out.mkdir(parents=True, exist_ok=True)
    cache = root / "preview_30s"
    cache.mkdir(parents=True, exist_ok=True)
    check_space(cache, 1024 if (cache / "observations.npy").is_file() else 3200)
    obs = atlas(root, cache)
    obs.write_manifest(out)
    source = Movie(video)
    digest = hashlib.sha256(video.read_bytes())
    digest.update((out / "sources.json").read_bytes())
    digest.update(b"full-v1")
    folder = root / "full" / digest.hexdigest()[:20]
    folder.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    print(f"V5 / {len(source)} frames / {len(FLOW_EVENTS)} regions / {folder}", flush=True)
    plan = plan_shots(source, obs.images, folder, full=True)
    print(f"Plan ready in {time.monotonic()-begin:.1f}s", flush=True)
    from .weather_long_render import deliver

    deliver(root, video, out, obs, source, plan, folder, full=True)
