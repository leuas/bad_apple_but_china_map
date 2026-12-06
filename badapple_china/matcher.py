from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MatchResult:
    indices: np.ndarray
    mean_absolute_error: float
    target: np.ndarray
    matched: np.ndarray


class FeatureIndex:
    def __init__(self, feature_path: Path):
        bundle = np.load(feature_path)
        self.features = bundle["features"].astype(np.float32)
        self.tile_ids = bundle["tile_ids"]
        self.paths = bundle["paths"]
        self.lons = bundle["lons"]
        self.lats = bundle["lats"]
        self.provinces = bundle["provinces"]
        self.elevations = bundle["elevations"]
        self.contrast = bundle["contrast"]
        self.faiss = None
        try:
            import faiss  # type: ignore

            self.faiss = faiss.IndexFlatL2(self.features.shape[1])
            self.faiss.add(self.features)
            print("matcher backend: FAISS")
        except ImportError:
            print("matcher backend: NumPy")

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, len(self.features))
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        if self.faiss is not None:
            distances, indices = self.faiss.search(queries, k)
            return distances / self.features.shape[1], indices
        # 16 queries x 60k x 256 stays bounded and avoids a giant broadcast tensor.
        query_norm = np.sum(queries * queries, axis=1, keepdims=True)
        feature_norm = np.sum(self.features * self.features, axis=1)[None, :]
        distances = np.maximum(0.0, query_norm + feature_norm - 2.0 * queries @ self.features.T)
        chosen = np.argpartition(distances, k - 1, axis=1)[:, :k]
        chosen_distances = np.take_along_axis(distances, chosen, axis=1) / self.features.shape[1]
        order = np.argsort(chosen_distances, axis=1)
        return np.take_along_axis(chosen_distances, order, axis=1), np.take_along_axis(chosen, order, axis=1)


class TemporalMatcher:
    """Top-K matcher with global cooldown, hysteresis, and forced slow rotation."""

    def __init__(
        self,
        index: FeatureIndex,
        top_k: int = 24,
        cooldown_frames: float = 45.0,
        cooldown_penalty: float = 0.045,
        hysteresis_penalty: float = 0.012,
        max_hold: int = 18,
        temperature: float = 0.0015,
        seed: int = 2025,
    ):
        self.index = index
        self.top_k = top_k
        self.cooldown_frames = cooldown_frames
        self.cooldown_penalty = cooldown_penalty
        self.hysteresis_penalty = hysteresis_penalty
        self.max_hold = max_hold
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        self.last_used = np.full(len(index.features), -1e9, dtype=np.float32)
        self.previous = np.full(16, -1, dtype=np.int64)
        self.hold = np.zeros(16, dtype=np.int32)

    def match(self, queries: np.ndarray, frame_number: int) -> MatchResult:
        if queries.shape != (16, 256):
            raise ValueError(f"expected (16, 256) queries, got {queries.shape}")
        distances, candidates = self.index.search(queries, self.top_k)
        selected = np.empty(16, dtype=np.int64)
        for cell in range(16):
            ids = candidates[cell]
            base = distances[cell]
            previous = self.previous[cell]
            if previous >= 0 and previous not in ids:
                exact = float(np.mean((queries[cell] - self.index.features[previous]) ** 2))
                ids = np.append(ids, previous)
                base = np.append(base, exact)
            age = frame_number - self.last_used[ids]
            cooldown = self.cooldown_penalty * np.exp(-age / self.cooldown_frames)
            if previous >= 0:
                # Recent-use cooldown prevents global repetition, but must not fight the
                # same cell's hysteresis on every consecutive frame.
                cooldown = np.where(ids == previous, 0.0, cooldown)
            cost = base + cooldown
            if previous >= 0:
                cost = cost + (ids != previous) * self.hysteresis_penalty
                # Even perfect static black/white cells rotate instead of freezing forever.
                if self.hold[cell] >= self.max_hold:
                    cost = cost + (ids == previous) * (0.25 + 0.02 * (self.hold[cell] - self.max_hold))
            shortlist = np.argsort(cost)[: min(6, len(cost))]
            local_cost = cost[shortlist]
            probabilities = np.exp(-(local_cost - local_cost.min()) / max(self.temperature, 1e-6))
            probabilities /= probabilities.sum()
            choice = int(self.rng.choice(shortlist, p=probabilities))
            picked = int(ids[choice])
            selected[cell] = picked
            if picked == previous:
                self.hold[cell] += 1
            else:
                self.hold[cell] = 1
            self.previous[cell] = picked
            self.last_used[picked] = frame_number
        matched = self.index.features[selected].reshape(4, 4, 16, 16)
        target = queries.reshape(4, 4, 16, 16)
        return MatchResult(selected, float(np.mean(np.abs(target - matched))), target, matched)
