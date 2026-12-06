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
        self.transforms = bundle["transforms"] if "transforms" in bundle else np.zeros(len(self.features), dtype=np.uint8)
        self.contrast = bundle["contrast"]
        if not np.allclose(self.contrast, [20.0, 235.0]):
            raise RuntimeError(
                f"feature index uses obsolete luminance range {self.contrast.tolist()}; rebuild it with the index command"
            )
        self.base_tile_count = int(bundle["base_tile_count"][0]) if "base_tile_count" in bundle else len(self.features)
        self.descriptors_per_tile = max(1, len(self.features) // self.base_tile_count)
        _, self.physical_indices = np.unique(self.tile_ids, return_inverse=True)
        self.physical_count = int(np.max(self.physical_indices)) + 1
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
        solid_top_k: int = 40,
        edge_top_k: int = 3,
        edge_std_threshold: float = 0.1,
        edge_cooldown_scale: float = 0.1,
        cooldown_frames: float = 45.0,
        cooldown_penalty: float = 0.045,
        hysteresis_penalty: float = 0.012,
        max_hold: int = 18,
        temperature: float = 0.0015,
        seed: int = 2025,
    ):
        if solid_top_k < 1 or edge_top_k < 1:
            raise ValueError("solid_top_k and edge_top_k must be at least 1")
        if edge_std_threshold < 0.0:
            raise ValueError("edge_std_threshold cannot be negative")
        if edge_cooldown_scale < 0.0:
            raise ValueError("edge_cooldown_scale cannot be negative")
        self.index = index
        self.solid_top_k = solid_top_k
        self.edge_top_k = edge_top_k
        self.edge_std_threshold = edge_std_threshold
        self.edge_cooldown_scale = edge_cooldown_scale
        self.cooldown_frames = cooldown_frames
        self.cooldown_penalty = cooldown_penalty
        self.hysteresis_penalty = hysteresis_penalty
        self.max_hold = max_hold
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        # D4 variants share cooldown state with their physical source tile.
        self.last_used = np.full(index.physical_count, -1e9, dtype=np.float32)
        self.previous = np.full(16, -1, dtype=np.int64)
        self.previous_edge = np.zeros(16, dtype=np.bool_)
        self.hold = np.zeros(16, dtype=np.int32)

    def match(self, queries: np.ndarray, frame_number: int) -> MatchResult:
        if queries.shape != (16, 256):
            raise ValueError(f"expected (16, 256) queries, got {queries.shape}")
        max_physical_candidates = max(self.solid_top_k, self.edge_top_k)
        # D4 variants must not consume eight Top-K slots for one source tile.
        # Search enough descriptors, then retain only each physical tile's best transform.
        search_k = max_physical_candidates * self.index.descriptors_per_tile
        distances, candidates = self.index.search(queries, search_k)
        edge_cells = np.std(queries, axis=1) >= self.edge_std_threshold
        selected = np.empty(16, dtype=np.int64)
        used_this_frame: set[int] = set()
        for cell in range(16):
            is_edge = bool(edge_cells[cell])
            candidate_count = self.edge_top_k if is_edge else self.solid_top_k
            unique_positions: list[int] = []
            seen_physical: set[int] = set()
            for position, candidate in enumerate(candidates[cell]):
                physical_candidate = int(self.index.physical_indices[candidate])
                if physical_candidate in seen_physical:
                    continue
                seen_physical.add(physical_candidate)
                unique_positions.append(position)
                if len(unique_positions) == candidate_count:
                    break
            ids = candidates[cell, unique_positions]
            base = distances[cell, unique_positions]
            previous = self.previous[cell]
            if previous >= 0 and bool(self.previous_edge[cell]) != is_edge:
                self.hold[cell] = 0
            # Solid fields retain their current tile until max-hold rotation. On an
            # edge, a tile that fell outside the accuracy-first Top-K is discarded.
            if not is_edge and previous >= 0 and previous not in ids:
                exact = float(np.mean((queries[cell] - self.index.features[previous]) ** 2))
                previous_physical = self.index.physical_indices[previous]
                same_tile = np.flatnonzero(self.index.physical_indices[ids] == previous_physical)
                if len(same_tile):
                    ids = ids.copy()
                    base = base.copy()
                    ids[same_tile[0]] = previous
                    base[same_tile[0]] = exact
                else:
                    ids = np.append(ids, previous)
                    base = np.append(base, exact)
            physical = self.index.physical_indices[ids]
            age = frame_number - self.last_used[physical]
            penalty = self.cooldown_penalty * (self.edge_cooldown_scale if is_edge else 1.0)
            cooldown = penalty * np.exp(-age / self.cooldown_frames)
            if previous >= 0:
                # Recent-use cooldown prevents global repetition, but must not fight the
                # same cell's hysteresis on every consecutive frame.
                cooldown = np.where(ids == previous, 0.0, cooldown)
            if not is_edge and used_this_frame:
                # A strong same-frame cooldown prevents one exceptional snow/water
                # tile from filling every solid cell through its D4 variants.
                cooldown = cooldown + np.isin(physical, list(used_this_frame)).astype(np.float32)
            cost = base + cooldown
            if previous >= 0:
                hysteresis = self.hysteresis_penalty * (0.25 if is_edge else 1.0)
                cost = cost + (ids != previous) * hysteresis
                # Rotate only solid fields. Edge cells never sacrifice shape accuracy
                # merely because a hold timer elapsed.
                if not is_edge and self.hold[cell] >= self.max_hold:
                    cost = cost + (ids == previous) * (0.25 + 0.02 * (self.hold[cell] - self.max_hold))
            shortlist = np.argsort(cost)[: min(3 if is_edge else 6, len(cost))]
            local_cost = cost[shortlist]
            temperature = self.temperature * (0.2 if is_edge else 1.0)
            probabilities = np.exp(-(local_cost - local_cost.min()) / max(temperature, 1e-6))
            probabilities /= probabilities.sum()
            choice = int(self.rng.choice(shortlist, p=probabilities))
            picked = int(ids[choice])
            selected[cell] = picked
            if picked == previous:
                self.hold[cell] += 1
            else:
                self.hold[cell] = 1
            self.previous[cell] = picked
            self.previous_edge[cell] = is_edge
            picked_physical = int(self.index.physical_indices[picked])
            self.last_used[picked_physical] = frame_number
            used_this_frame.add(picked_physical)
        matched = self.index.features[selected].reshape(4, 4, 16, 16)
        target = queries.reshape(4, 4, 16, 16)
        return MatchResult(selected, float(np.mean(np.abs(target - matched))), target, matched)
