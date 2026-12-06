from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import (
    BINARY_THRESHOLD,
    EDGE,
    FINE_ANGLES,
    FINE_PATCH,
    LUMINANCE_HIGH,
    LUMINANCE_LOW,
    SCHEMA_VERSION,
    apply_d4,
    d4_variants,
)

IVF_LISTS = 1024
IVF_NPROBE = 96
IVF_MIN_DESCRIPTORS = 100_000
EDGE_CANDIDATES = 64
HYBRID_BINARY_WEIGHT = 0.08
MAX_SOLID_SEARCH_K = 4096
MIDTONE_RANGE = (0.15, 0.85)


@dataclass(frozen=True)
class MatchResult:
    indices: np.ndarray
    mean_absolute_error: float
    target: np.ndarray
    matched: np.ndarray
    edge_cells: np.ndarray
    angles: np.ndarray
    fine: np.ndarray


class Mapped:
    """Read-only view that expands a per-base-view array to per-descriptor lookups."""

    def __init__(self, base: np.ndarray, mapping: np.ndarray):
        self.base = base
        self.mapping = mapping

    def __getitem__(self, index):
        return self.base[self.mapping[index]]

    def __len__(self) -> int:
        return len(self.mapping)


def _normalize(views: np.ndarray) -> np.ndarray:
    values = (views.reshape(len(views), 256).astype(np.float32) - LUMINANCE_LOW) / (LUMINANCE_HIGH - LUMINANCE_LOW)
    return np.clip(values, 0.0, 1.0)


class FeatureIndex:
    """Solid descriptors (1x, exact flat search) plus edge descriptors (D4 8x, IVF-SQ search).

    Descriptor ids are global: ``[0, solid_count)`` are solids and the rest are edges.
    Float vectors are never materialized for the whole library; they are rebuilt on
    demand from the compact uint8 base views.
    """

    def __init__(self, feature_path: Path):
        bundle = np.load(feature_path)
        if "schema_version" not in bundle or int(bundle["schema_version"][0]) != SCHEMA_VERSION:
            raise RuntimeError("feature index schema is obsolete; rebuild it with the index command")
        self.contrast = bundle["contrast"]
        if not np.allclose(self.contrast, [LUMINANCE_LOW, LUMINANCE_HIGH]):
            raise RuntimeError(
                f"feature index uses obsolete luminance range {self.contrast.tolist()}; rebuild it with the index command"
            )
        self.base_views = bundle["views"].reshape(-1, 16, 16)
        kinds = bundle["kinds"]
        self.augment_d4 = bool(bundle["augment_d4"][0])
        multiplier = 8 if self.augment_d4 else 1
        solid_base = np.flatnonzero(kinds != EDGE)
        edge_base = np.flatnonzero(kinds == EDGE)
        self.solid_count = len(solid_base)
        self.edge_count = len(edge_base) * multiplier
        self.descriptor_count = self.solid_count + self.edge_count
        self.base_of = np.concatenate([solid_base, np.repeat(edge_base, multiplier)]).astype(np.int32)
        self.transforms = np.concatenate(
            [
                np.zeros(self.solid_count, dtype=np.uint8),
                np.tile(np.arange(8, dtype=np.uint8), len(edge_base)) if self.augment_d4
                else np.zeros(len(edge_base), dtype=np.uint8),
            ]
        )
        self.binary_threshold = float(bundle["binary_threshold"][0])
        self.fine_patches = bundle["fine_patches"] if "fine_patches" in bundle else None
        self.fine_valid = bundle["fine_valid"] if "fine_valid" in bundle else None
        self.fine_row_of_base = np.full(len(kinds), -1, dtype=np.int32)
        self.fine_row_of_base[edge_base] = np.arange(len(edge_base), dtype=np.int32)
        self.tile_ids = Mapped(bundle["tile_ids"], self.base_of)
        self.paths = Mapped(bundle["paths"], self.base_of)
        self.lons = Mapped(bundle["lons"], self.base_of)
        self.lats = Mapped(bundle["lats"], self.base_of)
        self.provinces = Mapped(bundle["provinces"], self.base_of)
        self.elevations = Mapped(bundle["elevations"], self.base_of)
        self.crops = Mapped(bundle["crops"], self.base_of)
        self.tile_classes = Mapped(np.asarray(["", "solid_dark", "solid_bright", "edge"])[kinds], self.base_of)
        self.base_tile_count = int(bundle["base_tile_count"][0])
        _, physical_of_base = np.unique(bundle["tile_ids"], return_inverse=True)
        self.physical_indices = Mapped(physical_of_base.astype(np.int32), self.base_of)
        self.physical_count = int(physical_of_base.max()) + 1
        solid_physical = physical_of_base[solid_base]
        self.solid_max_variants = int(np.bincount(solid_physical).max()) if self.solid_count else 1
        self._build_faiss(solid_base, edge_base)

    def _expanded(self, base_indices: np.ndarray) -> np.ndarray:
        views = self.base_views[base_indices]
        return _normalize(d4_variants(views) if self.augment_d4 else views)

    def _build_faiss(self, solid_base: np.ndarray, edge_base: np.ndarray) -> None:
        import faiss  # type: ignore

        self.solid_index = faiss.IndexFlatL2(256)
        if self.solid_count:
            self.solid_index.add(_normalize(self.base_views[solid_base]))
        self.edge_index = None
        if self.edge_count == 0:
            print("matcher backend: FAISS IndexFlatL2 (solids only)")
            return
        if self.edge_count >= IVF_MIN_DESCRIPTORS:
            quantizer = faiss.IndexFlatL2(256)
            self.edge_index = faiss.IndexIVFScalarQuantizer(
                quantizer, 256, IVF_LISTS, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2
            )
            rng = np.random.default_rng(2025)
            sample = rng.choice(len(edge_base), size=min(len(edge_base), max(IVF_LISTS * 8, 12_000)), replace=False)
            self.edge_index.train(self._expanded(edge_base[np.sort(sample)]))
            chunk = 20_000
            for start in range(0, len(edge_base), chunk):
                self.edge_index.add(self._expanded(edge_base[start : start + chunk]))
            self.edge_index.nprobe = IVF_NPROBE
            print(
                f"matcher backend: FAISS IndexIVFScalarQuantizer QT_8bit "
                f"({IVF_LISTS} lists, nprobe {IVF_NPROBE}, {self.edge_count:,} edge descriptors) + "
                f"IndexFlatL2 ({self.solid_count:,} solids)"
            )
        else:
            self.edge_index = faiss.IndexFlatL2(256)
            self.edge_index.add(self._expanded(edge_base))
            print("matcher backend: FAISS IndexFlatL2 (small index)")

    def features_of(self, indices) -> np.ndarray:
        """Exact normalized descriptors for global descriptor ids."""
        indices = np.atleast_1d(np.asarray(indices, dtype=np.int64))
        out = np.empty((len(indices), 256), dtype=np.float32)
        for row, descriptor in enumerate(indices):
            view = self.base_views[self.base_of[descriptor]][None]
            variant = d4_variants(view)[self.transforms[descriptor]] if self.augment_d4 and descriptor >= self.solid_count else view[0]
            out[row] = _normalize(variant[None])[0]
        return out

    def search_solid(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, self.solid_count)
        distances, indices = self.solid_index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
        return distances / 256.0, indices

    def search_edge(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, self.edge_count)
        distances, indices = self.edge_index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
        indices = np.where(indices >= 0, indices + self.solid_count, -1)
        return distances / 256.0, indices


class TemporalMatcher:
    """Edge cells: exact-L2 Top-1 of the IVF-SQ Top-32. Solid cells: Top-K with cooldown/hold."""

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
        edge_candidates: int = EDGE_CANDIDATES,
        target_range: tuple[float, float] = (LUMINANCE_LOW, LUMINANCE_HIGH),
        hybrid_binary_weight: float = HYBRID_BINARY_WEIGHT,
    ):
        if solid_top_k < 1 or edge_top_k < 1:
            raise ValueError("solid_top_k and edge_top_k must be at least 1")
        if edge_candidates < edge_top_k:
            raise ValueError("edge_candidates must be at least edge_top_k")
        if edge_std_threshold < 0.0:
            raise ValueError("edge_std_threshold cannot be negative")
        if edge_cooldown_scale < 0.0:
            raise ValueError("edge_cooldown_scale cannot be negative")
        self.index = index
        self.solid_top_k = solid_top_k
        self.edge_top_k = edge_top_k
        self.edge_candidates = edge_candidates
        self.target_range = target_range
        self.hybrid_binary_weight = hybrid_binary_weight
        self.edge_std_threshold = edge_std_threshold
        self.edge_cooldown_scale = edge_cooldown_scale
        self.cooldown_frames = cooldown_frames
        self.cooldown_penalty = cooldown_penalty
        self.hysteresis_penalty = hysteresis_penalty
        self.max_hold = max_hold
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        # Variants and crops share cooldown state with their physical source tile.
        self.last_used = np.full(index.physical_count, -1e9, dtype=np.float32)
        self.previous = np.full(16, -1, dtype=np.int64)
        self.previous_edge = np.zeros(16, dtype=np.bool_)
        self.hold = np.zeros(16, dtype=np.int32)

    def _is_edge_cell(self, queries: np.ndarray) -> np.ndarray:
        # Classify in silhouette space so the realistic-luminance target mapping
        # (e.g. 35..205) cannot turn a white cell into a "mid-tone" edge.
        low, high = self.target_range
        silhouette = (queries * 255.0 - low) / (high - low)
        means = silhouette.mean(axis=1)
        midtone = (means > MIDTONE_RANGE[0]) & (means < MIDTONE_RANGE[1])
        edge = (np.std(silhouette, axis=1) >= self.edge_std_threshold) | midtone
        if self.index.solid_count == 0:
            edge[:] = True
        if self.index.edge_count == 0:
            edge[:] = False
        return edge

    def _rerank_edge(self, query: np.ndarray, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Order approximate Top-N candidates by exact float L2 (removes SQ error)."""
        valid = candidates[candidates >= 0]
        exact = self.index.features_of(valid)
        l2 = np.mean((exact - query[None, :]) ** 2, axis=1)
        order = np.argsort(l2, kind="stable")
        return valid[order], l2[order]

    def _stage2(self, target32: np.ndarray, candidates: np.ndarray) -> tuple[int, float, np.ndarray]:
        """Best (candidate, fine rotation) by MSE + weighted binary mismatch at 32x32.

        ``target32`` is the cell target in [0, 1]. Returns the descriptor id, the rotation
        in degrees, and the winning raw patch (32x32 uint8 after the D4 transform).
        """
        valid = candidates[candidates >= 0]
        rows = self.index.fine_row_of_base[self.index.base_of[valid]]
        patches = self.index.fine_patches[rows]  # (n, angles, 32, 32)
        slots = self.index.fine_valid[rows]
        transforms = self.index.transforms[valid]
        for transform in range(1, 8):
            chosen = transforms == transform
            if chosen.any():
                patches[chosen] = apply_d4(patches[chosen], transform)
        target = target32.reshape(FINE_PATCH, FINE_PATCH)
        mse = np.mean((patches.astype(np.float32) / 255.0 - target) ** 2, axis=(2, 3))
        threshold = BINARY_THRESHOLD
        mismatch = np.mean((patches >= threshold) != (target * 255.0 >= threshold), axis=(2, 3))
        loss = np.where(slots, mse + self.hybrid_binary_weight * mismatch, np.inf)
        candidate, slot = np.unravel_index(int(np.argmin(loss)), loss.shape)
        return int(valid[candidate]), float(FINE_ANGLES[slot]), patches[candidate, slot]

    def match(self, queries: np.ndarray, frame_number: int, fine_targets: np.ndarray | None = None) -> MatchResult:
        if queries.shape != (16, 256):
            raise ValueError(f"expected (16, 256) queries, got {queries.shape}")
        edge_cells = self._is_edge_cell(queries)
        found: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        solid_cells = np.flatnonzero(~edge_cells)
        if len(solid_cells):
            search_k = min(self.solid_top_k * self.index.solid_max_variants, MAX_SOLID_SEARCH_K)
            distances, candidates = self.index.search_solid(queries[solid_cells], search_k)
            for offset, cell in enumerate(solid_cells):
                found[int(cell)] = (distances[offset], candidates[offset])
        use_fine = fine_targets is not None and self.index.fine_patches is not None
        fine_choice: dict[int, tuple[float, np.ndarray]] = {}
        for cell in np.flatnonzero(edge_cells):
            _, candidates = self.index.search_edge(queries[cell : cell + 1], self.edge_candidates)
            if use_fine:
                best, angle, patch = self._stage2(fine_targets[cell], candidates[0])
                found[int(cell)] = (np.asarray([best]), np.zeros(1, dtype=np.float32))
                fine_choice[int(cell)] = (angle, patch)
            else:
                found[int(cell)] = self._rerank_edge(queries[cell], candidates[0])
        selected = np.empty(16, dtype=np.int64)
        used_this_frame: set[int] = set()
        for cell in range(16):
            is_edge = bool(edge_cells[cell])
            candidate_count = self.edge_top_k if is_edge else self.solid_top_k
            cell_candidates, cell_distances = found[cell] if is_edge else (found[cell][1], found[cell][0])
            unique_positions: list[int] = []
            seen_physical: set[int] = set()
            for position, candidate in enumerate(cell_candidates):
                if candidate < 0:
                    continue
                physical_candidate = int(self.index.physical_indices[candidate])
                if not is_edge:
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
            # edge, a tile that fell outside the accuracy-first candidates is discarded.
            if not is_edge and previous >= 0 and previous not in ids:
                exact = float(np.mean((queries[cell] - self.index.features_of(previous)[0]) ** 2))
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
                # tile from filling every solid cell.
                cooldown = cooldown + np.isin(physical, list(used_this_frame)).astype(np.float32)
            cost = base + cooldown
            if previous >= 0:
                hysteresis = self.hysteresis_penalty * (0.25 if is_edge else 1.0)
                cost = cost + (ids != previous) * hysteresis
                # Rotate only solid fields. Edge cells never sacrifice shape accuracy
                # merely because a hold timer elapsed.
                if not is_edge and self.hold[cell] >= self.max_hold:
                    cost = cost + (ids == previous) * (0.25 + 0.02 * (self.hold[cell] - self.max_hold))
            if is_edge:
                # Candidates are already ordered by exact L2; never reshuffle edges stochastically.
                choice = 0
            else:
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
            self.previous_edge[cell] = is_edge
            picked_physical = int(self.index.physical_indices[picked])
            self.last_used[picked_physical] = frame_number
            used_this_frame.add(picked_physical)
        matched_cells = self.index.features_of(selected)
        angles = np.zeros(16, dtype=np.float32)
        fine = np.zeros(16, dtype=np.bool_)
        for cell, (angle, patch) in fine_choice.items():
            # The displayed tile is the stage-2 window, so score its own 16x16 luminance.
            matched_cells[cell] = (
                patch.astype(np.float32).reshape(16, 2, 16, 2).mean(axis=(1, 3)).reshape(256) / 255.0
            )
            angles[cell] = angle
            fine[cell] = True
        matched = matched_cells.reshape(4, 4, 16, 16)
        target = queries.reshape(4, 4, 16, 16)
        return MatchResult(
            selected, float(np.mean(np.abs(target - matched))), target, matched, edge_cells, angles, fine
        )
