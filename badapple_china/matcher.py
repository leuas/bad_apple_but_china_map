from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import LUMINANCE_HIGH, LUMINANCE_LOW, SCHEMA_VERSION, d4_variants

MAX_SEARCH_K = 4096
IVF_THRESHOLD = 500_000


@dataclass(frozen=True)
class MatchResult:
    indices: np.ndarray
    mean_absolute_error: float
    target: np.ndarray
    matched: np.ndarray


class FeatureIndex:
    def __init__(self, feature_path: Path):
        bundle = np.load(feature_path)
        if "schema_version" not in bundle or int(bundle["schema_version"][0]) != SCHEMA_VERSION:
            raise RuntimeError("feature index schema is obsolete; rebuild it with the index command")
        self.contrast = bundle["contrast"]
        if not np.allclose(self.contrast, [LUMINANCE_LOW, LUMINANCE_HIGH]):
            raise RuntimeError(
                f"feature index uses obsolete luminance range {self.contrast.tolist()}; rebuild it with the index command"
            )
        views = bundle["views"].reshape(-1, 16, 16)
        self.augment_d4 = bool(bundle["augment_d4"][0])
        repeat = 8 if self.augment_d4 else 1
        if self.augment_d4:
            views = d4_variants(views)
        self.features = np.clip(
            (views.reshape(len(views), 256).astype(np.float32) - LUMINANCE_LOW) / (LUMINANCE_HIGH - LUMINANCE_LOW),
            0.0,
            1.0,
        )
        self.tile_ids = np.repeat(bundle["tile_ids"], repeat)
        self.paths = np.repeat(bundle["paths"], repeat)
        self.lons = np.repeat(bundle["lons"], repeat)
        self.lats = np.repeat(bundle["lats"], repeat)
        self.provinces = np.repeat(bundle["provinces"], repeat)
        self.elevations = np.repeat(bundle["elevations"], repeat)
        self.crops = np.repeat(bundle["crops"], repeat)
        self.tile_classes = np.repeat(bundle["tile_classes"], repeat)
        self.transforms = (
            np.tile(np.arange(8, dtype=np.uint8), len(self.features) // 8)
            if self.augment_d4
            else np.zeros(len(self.features), dtype=np.uint8)
        )
        self.base_tile_count = int(bundle["base_tile_count"][0])
        _, self.physical_indices = np.unique(self.tile_ids, return_inverse=True)
        self.physical_count = int(np.max(self.physical_indices)) + 1
        self.max_variants = int(np.bincount(self.physical_indices).max())
        import faiss  # type: ignore

        dimension = self.features.shape[1]
        if len(self.features) > IVF_THRESHOLD:
            lists = int(4 * len(self.features) ** 0.5)
            quantizer = faiss.IndexFlatL2(dimension)
            self.faiss = faiss.IndexIVFFlat(quantizer, dimension, lists)
            rng = np.random.default_rng(2025)
            train = self.features[rng.choice(len(self.features), size=min(len(self.features), lists * 40), replace=False)]
            self.faiss.train(train)
            self.faiss.add(self.features)
            self.faiss.nprobe = 32
            print(f"matcher backend: FAISS IndexIVFFlat ({lists} lists, nprobe 32)")
        else:
            self.faiss = faiss.IndexFlatL2(dimension)
            self.faiss.add(self.features)
            print("matcher backend: FAISS IndexFlatL2")

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, len(self.features))
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        distances, indices = self.faiss.search(queries, k)
        return distances / self.features.shape[1], indices


class TemporalMatcher:
    """Top-K matcher with global cooldown, hysteresis, and forced slow rotation."""

    def __init__(
        self,
        index: FeatureIndex,
        solid_top_k: int = 40,
        edge_top_k: int = 1,
        edge_std_threshold: float = 0.1,
        edge_cooldown_scale: float = 0.0,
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
        edge_cells = np.std(queries, axis=1) >= self.edge_std_threshold
        # Edge Top-K can be tiny; solid Top-K needs many descriptors because the
        # crops/D4 variants of one tile are collapsed to one physical candidate.
        found: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for want_edge in (False, True):
            cells = np.flatnonzero(edge_cells == want_edge)
            if len(cells) == 0:
                continue
            physical_k = self.edge_top_k if want_edge else self.solid_top_k
            search_k = min(physical_k * self.index.max_variants, MAX_SEARCH_K)
            distances, candidates = self.index.search(queries[cells], search_k)
            for offset, cell in enumerate(cells):
                found[int(cell)] = (distances[offset], candidates[offset])
        selected = np.empty(16, dtype=np.int64)
        used_this_frame: set[int] = set()
        for cell in range(16):
            is_edge = bool(edge_cells[cell])
            candidate_count = self.edge_top_k if is_edge else self.solid_top_k
            cell_distances, cell_candidates = found[cell]
            unique_positions: list[int] = []
            seen_physical: set[int] = set()
            for position, candidate in enumerate(cell_candidates):
                if candidate < 0:
                    continue
                physical_candidate = int(self.index.physical_indices[candidate])
                if physical_candidate in seen_physical:
                    continue
                seen_physical.add(physical_candidate)
                unique_positions.append(position)
                if len(unique_positions) == candidate_count:
                    break
            ids = cell_candidates[unique_positions]
            base = cell_distances[unique_positions]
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
