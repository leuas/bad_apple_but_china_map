from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import (
    EDGE,
    FINE_ANGLES,
    FINE_PAD,
    FINE_PATCH,
    FINE_SHIFTS,
    LUMINANCE_HIGH,
    LUMINANCE_LOW,
    SCHEMA_VERSION,
    apply_d4,
    d4_variants,
)

IVF_LISTS = 1024
IVF_NPROBE = 128
IVF_MIN_DESCRIPTORS = 100_000
EDGE_CANDIDATES = 128
# Extra Top-N by Hamming distance on the thresholded 16x16 descriptors. Off by default: on the
# 28k-tile library it changed Binary Match by under 0.02 points and cost 10-25% more time per frame.
BINARY_CANDIDATES = 0
STAGE2_TILES = 48
HYBRID_BINARY_WEIGHT = 0.22  # benchmarked 0.08 / 0.15 / 0.22 on 200 stratified frames
MAX_SOLID_SEARCH_K = 4096
TONE_WEIGHT = 0.5  # cost per unit of RGB distance / 255 for bright cells next to placed neighbours
TONE_HOLD_TOLERANCE = 30.0  # RGB distance beyond which a held bright tile is re-picked next to an edge cell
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
    shifts: np.ndarray


@dataclass(frozen=True)
class EdgeRanking:
    """One edge cell's distinct candidate tiles, best (lowest loss) first."""

    descriptors: np.ndarray
    physical: np.ndarray
    loss: np.ndarray
    angles: np.ndarray
    shifts: np.ndarray  # (x, y) in patch pixels, untransformed window frame
    patches: np.ndarray | None  # the winning 32x32 uint8 windows (None without stage-2 data)
    matched: np.ndarray  # (n, 256) 16x16 luminance in [0, 1] of each candidate as displayed


class FrameUse:
    """Which physical tiles the current frame already shows, and the colour of each placed cell."""

    def __init__(self, grid: int):
        self.grid = grid
        self.used: set[int] = set()  # every tile shown so far this frame
        self.edge_cells: set[int] = set()
        self.rgb: dict[int, np.ndarray] = {}  # mean colour of cells placed with a known tone

    def add(self, cell: int, tile: int, rgb: np.ndarray | None = None, edge: bool = False) -> None:
        self.used.add(tile)
        if edge:
            self.edge_cells.add(cell)
        if rgb is not None:
            self.rgb[cell] = rgb

    def neighbors(self, cell: int) -> list[int]:
        """The (up to 8) cells touching ``cell``."""
        row, col = divmod(cell, self.grid)
        return [
            r * self.grid + c
            for r in range(max(row - 1, 0), min(row + 2, self.grid))
            for c in range(max(col - 1, 0), min(col + 2, self.grid))
            if (r, c) != (row, col)
        ]

    def neighbor_rgb(self, cell: int, edge_only: bool = False) -> np.ndarray | None:
        """Mean colour of the placed neighbours with a known tone (edge cells only if asked)."""
        colours = [
            self.rgb[n] for n in self.neighbors(cell) if n in self.rgb and (not edge_only or n in self.edge_cells)
        ]
        return np.mean(colours, axis=0) if colours else None

    def edge_distance(self, cell: int) -> int:
        """Chebyshev distance to the nearest edge cell (``grid`` when the frame has none)."""
        row, col = divmod(cell, self.grid)
        return min(
            (max(abs(row - e // self.grid), abs(col - e % self.grid)) for e in self.edge_cells), default=self.grid
        )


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


class DescriptorIndex:
    """Solid descriptors (1x, exact flat search) plus edge descriptors (D4 8x, IVF-SQ search).

    Descriptor ids are global: ``[0, solid_count)`` are solids and the rest are edges.
    Float vectors are never materialized for the whole library; they are rebuilt on
    demand from the compact uint8 base views.
    """

    def __init__(
        self, views: np.ndarray, kinds: np.ndarray, tile_ids: np.ndarray, binary_threshold: float, augment_d4: bool = True
    ):
        self.base_views = views.reshape(-1, 16, 16)
        self.augment_d4 = augment_d4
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
        self.binary_threshold = binary_threshold
        self.fine_patches = None
        self.fine_valid = None
        self.fine_row_of_base = np.full(len(kinds), -1, dtype=np.int32)
        self.fine_row_of_base[edge_base] = np.arange(len(edge_base), dtype=np.int32)
        self.tile_ids = Mapped(tile_ids, self.base_of)
        self.tile_classes = Mapped(np.asarray(["", "solid_dark", "solid_bright", "edge"])[kinds], self.base_of)
        _, physical_of_base = np.unique(tile_ids, return_inverse=True)
        self.physical_indices = Mapped(physical_of_base.astype(np.int32), self.base_of)
        self.physical_count = int(physical_of_base.max()) + 1
        solid_physical = physical_of_base[solid_base]
        self.solid_max_variants = int(np.bincount(solid_physical).max()) if self.solid_count else 1
        self._build_faiss(solid_base, edge_base)

    def _expanded(self, base_indices: np.ndarray) -> np.ndarray:
        views = self.base_views[base_indices]
        return _normalize(d4_variants(views) if self.augment_d4 else views)

    def fine_windows(self, descriptors: np.ndarray, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Untransformed (candidate, angle, 36, 36) patches and their validity mask."""
        if self.fine_patches is None:
            return None
        rows = self.fine_row_of_base[self.base_of[descriptors]]
        selector = (rows[:, None], slots[None, :])
        valid = self.fine_valid[selector]
        if not valid.any():
            valid = np.ones_like(valid)  # every window crosses a seam: score them anyway
        return self.fine_patches[selector], valid

    def _build_faiss(self, solid_base: np.ndarray, edge_base: np.ndarray) -> None:
        import faiss  # type: ignore

        self.solid_index = faiss.IndexFlatL2(256)
        if self.solid_count:
            self.solid_index.add(_normalize(self.base_views[solid_base]))
        self.edge_index = None
        self.edge_binary_index = None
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
        self._build_binary(edge_base)

    def _pack_binary(self, views: np.ndarray) -> np.ndarray:
        """Threshold raw luminance at the fixed binary threshold and pack to 32 bytes per view."""
        return np.packbits(views.reshape(len(views), 256) >= self.binary_threshold, axis=1)

    def _build_binary(self, edge_base: np.ndarray) -> None:
        """Exact Hamming index over the same descriptors the metric binarizes (about 32 B each)."""
        import faiss  # type: ignore

        self.edge_binary_index = faiss.IndexBinaryFlat(256)
        chunk = 20_000
        for start in range(0, len(edge_base), chunk):
            views = self.base_views[edge_base[start : start + chunk]]
            self.edge_binary_index.add(self._pack_binary(d4_variants(views) if self.augment_d4 else views))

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

    def search_edge_binary(self, queries: np.ndarray, k: int) -> np.ndarray:
        """Global ids of the ``k`` edge descriptors nearest in Hamming distance to each query."""
        bits = np.packbits(np.asarray(queries) * 255.0 >= self.binary_threshold, axis=1)
        _, indices = self.edge_binary_index.search(np.ascontiguousarray(bits), min(k, self.edge_count))
        return np.where(indices >= 0, indices + self.solid_count, -1)


class FeatureIndex(DescriptorIndex):
    """China catalog metadata and optional stage-2 patches from the on-disk index."""

    def __init__(self, feature_path: Path):
        with np.load(feature_path) as bundle:
            if "schema_version" not in bundle or int(bundle["schema_version"][0]) != SCHEMA_VERSION:
                raise RuntimeError("feature index schema is obsolete; rebuild it with the index command")
            self.contrast = bundle["contrast"]
            if not np.allclose(self.contrast, [LUMINANCE_LOW, LUMINANCE_HIGH]):
                raise RuntimeError(
                    f"feature index uses obsolete luminance range {self.contrast.tolist()}; rebuild it with the index command"
                )
            super().__init__(
                bundle["views"], bundle["kinds"], bundle["tile_ids"],
                float(bundle["binary_threshold"][0]), bool(bundle["augment_d4"][0]),
            )
            self.fine_patches = bundle.get("fine_patches")
            self.fine_valid = bundle.get("fine_valid")
            self.paths = Mapped(bundle["paths"], self.base_of)
            self.lons = Mapped(bundle["lons"], self.base_of)
            self.lats = Mapped(bundle["lats"], self.base_of)
            self.provinces = Mapped(bundle["provinces"], self.base_of)
            self.elevations = Mapped(bundle["elevations"], self.base_of)
            self.crops = Mapped(bundle["crops"], self.base_of)
            self.base_tile_count = int(bundle["base_tile_count"][0])


class TemporalMatcher:
    """Edge cells: IVF-SQ shortlist, stage-2 rotation/shift scoring, unique-tile assignment.

    Solid cells: Top-K distinct tiles with cooldown, hysteresis, and a maximum hold.
    """

    def __init__(
        self,
        index: DescriptorIndex,
        solid_top_k: int = 90,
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
        stage2_tiles: int = STAGE2_TILES,
        unique_edge_tiles: bool = True,
        binary_candidates: int = BINARY_CANDIDATES,
        cells: int = 16,
        stage2_angles: tuple[float, ...] | None = None,
        stage2_shifts: tuple[int, ...] = FINE_SHIFTS,
        nprobe: int | None = None,
        solid_allowed: np.ndarray | None = None,
        solid_hold: int = 0,
        tones: object | None = None,
        tone_weight: float = TONE_WEIGHT,
        tone_hold_tolerance: float = TONE_HOLD_TOLERANCE,
        pure_best: bool = False,
    ):
        """``solid_top_k=0`` lets a solid cell draw from every distinct solid tile.

        ``cells`` is ``grid * grid``. ``stage2_angles``/``stage2_shifts`` restrict the stage-2
        search (default: all fine angles and shifts); ``nprobe`` overrides the IVF probe count
        on the shared index. ``solid_allowed`` is an optional boolean mask over descriptor ids that
        removes solid tiles from consideration. ``solid_hold=N`` keeps a solid cell's tile for
        up to N frames while it stays the same kind of solid (dark or bright), with cells
        refreshing in turn (``(frame + cell) % N == 0``) so only about 1/N of them change per frame.
        ``tones`` (a ``solids.ToneModel``) turns on tone matching for bright solid cells: they are
        placed outward from the edge cells, each choosing the unused tile whose mean colour is
        closest to its already-placed neighbours (cost ``tone_weight * RGB distance / 255``), and a
        held tile is dropped when it drifts more than ``tone_hold_tolerance`` RGB units from a
        newly adjacent edge cell. ``pure_best`` is an ablation ceiling: every cell takes its single
        lowest-loss candidate, with no uniqueness, cooldown, hysteresis or hold.
        """
        if solid_top_k < 0 or edge_top_k < 1:
            raise ValueError("solid_top_k cannot be negative and edge_top_k must be at least 1")
        if solid_top_k == 0:
            solid_top_k = max(1, index.solid_count)
        angles = FINE_ANGLES if stage2_angles is None else tuple(float(a) for a in stage2_angles)
        if not angles or any(a not in FINE_ANGLES for a in angles):
            raise ValueError(f"stage2_angles must be a non-empty subset of {FINE_ANGLES}")
        if not stage2_shifts or any(abs(shift) > FINE_PAD for shift in stage2_shifts):
            raise ValueError(f"stage2_shifts must be non-empty with |shift| <= {FINE_PAD}")
        if cells < 1:
            raise ValueError("cells must be at least 1")
        if solid_hold < 0:
            raise ValueError("solid_hold cannot be negative")
        if edge_candidates < edge_top_k:
            raise ValueError("edge_candidates must be at least edge_top_k")
        if edge_std_threshold < 0.0:
            raise ValueError("edge_std_threshold cannot be negative")
        if edge_cooldown_scale < 0.0:
            raise ValueError("edge_cooldown_scale cannot be negative")
        self.index = index
        self.cells = cells
        self.solid_allowed = solid_allowed
        self.solid_hold = solid_hold
        self.tones = tones
        self.tone_weight = tone_weight
        self.tone_hold_tolerance = tone_hold_tolerance
        self.pure_best = pure_best
        if pure_best:
            self.solid_hold = 0
        self.stage2_slots = np.asarray([FINE_ANGLES.index(a) for a in angles], dtype=np.int64)
        self.stage2_shifts = tuple(int(shift) for shift in stage2_shifts)
        if nprobe is not None and getattr(index.edge_index, "nprobe", None) is not None:
            index.edge_index.nprobe = nprobe
        self.solid_top_k = solid_top_k
        self.edge_top_k = edge_top_k
        self.edge_candidates = edge_candidates
        self.target_range = target_range
        self.hybrid_binary_weight = hybrid_binary_weight
        self.stage2_tiles = stage2_tiles
        self.unique_edge_tiles = unique_edge_tiles and not pure_best
        self.binary_candidates = binary_candidates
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
        self.previous = np.full(cells, -1, dtype=np.int64)
        self.previous_edge = np.zeros(cells, dtype=np.bool_)
        self.hold = np.zeros(cells, dtype=np.int32)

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

    # -- edge candidates ------------------------------------------------------------

    def edge_shortlist(self, queries: np.ndarray) -> list[np.ndarray]:
        """Per query: the Top-N by L2 (IVF-SQ) united with the Top-M by Hamming distance.

        The L2 list finds similar luminance; the Hamming list finds the same silhouette even
        when its grey levels differ. Both feed stage 2, which scores the metric directly.
        """
        _, by_l2 = self.index.search_edge(queries, self.edge_candidates)
        if not self.binary_candidates or self.index.edge_binary_index is None:
            return [row[row >= 0] for row in by_l2]
        by_hamming = self.index.search_edge_binary(queries, self.binary_candidates)
        merged = []
        for l2_row, hamming_row in zip(by_l2, by_hamming):
            row = np.concatenate([l2_row, hamming_row])
            row = row[row >= 0]
            _, first = np.unique(row, return_index=True)
            merged.append(row[np.sort(first)])
        return merged

    def _l2_ranked(self, query: np.ndarray, candidates: np.ndarray) -> "EdgeRanking":
        """Distinct tiles ordered by exact float L2 (fallback when no stage-2 patches exist)."""
        valid = candidates[candidates >= 0]
        exact = self.index.features_of(valid)
        loss = np.mean((exact - query[None, :]) ** 2, axis=1)
        order = np.argsort(loss, kind="stable")
        valid, loss = valid[order], loss[order]
        physical = self.index.physical_indices[valid]
        _, first = np.unique(physical, return_index=True)
        keep = np.sort(first)
        count = len(keep)
        return EdgeRanking(
            descriptors=valid[keep],
            physical=physical[keep],
            loss=loss[keep],
            angles=np.zeros(count, dtype=np.float32),
            shifts=np.zeros((count, 2), dtype=np.int8),
            patches=None,
            matched=exact[order][keep],
        )

    def _loss(self, patches: np.ndarray, target: np.ndarray, target_bin: np.ndarray) -> np.ndarray:
        """MSE(raw/255, target) + lambda * binary mismatch rate over the trailing 32x32 axes."""
        mse = np.mean((patches.astype(np.float32) * (1.0 / 255.0) - target) ** 2, axis=(-2, -1))
        mismatch = np.mean((patches >= self.index.binary_threshold) != target_bin, axis=(-2, -1))
        return mse + self.hybrid_binary_weight * mismatch

    @staticmethod
    def _d4_groups(patches: np.ndarray, transforms: np.ndarray) -> np.ndarray:
        out = patches.copy()
        for transform in range(1, 8):
            chosen = transforms == transform
            if chosen.any():
                out[chosen] = apply_d4(patches[chosen], transform)
        return out

    def _stage2_ranked(
        self, target32: np.ndarray, valid: np.ndarray, windows: tuple[np.ndarray, np.ndarray]
    ) -> "EdgeRanking":
        """Score each shortlisted tile over every fine rotation and shift; rank distinct tiles.

        Phase A scores all candidates at every rotation with the window unshifted. Phase B
        slides the window by the shifts at the best rotation (and its neighbours) for the
        best ``STAGE2_TILES`` distinct tiles. Shifts are applied to the untransformed
        window and the descriptor's D4 transform afterwards, exactly as the renderer does.
        """
        index = self.index
        slot_ids = self.stage2_slots
        raw, slots = windows
        transforms = index.transforms[valid]
        target = target32.reshape(FINE_PATCH, FINE_PATCH)
        target_bin = target * 255.0 >= index.binary_threshold
        pad = FINE_PAD
        centre = self._d4_groups(raw[:, :, pad : pad + FINE_PATCH, pad : pad + FINE_PATCH], transforms)
        loss_a = np.where(slots, self._loss(centre, target, target_bin), np.inf)
        best_slot = np.argmin(loss_a, axis=1)
        best_loss = loss_a[np.arange(len(valid)), best_slot]
        physical = index.physical_indices[valid]
        order = np.argsort(best_loss, kind="stable")
        order = order[np.isfinite(best_loss[order])]  # candidates whose every window crosses a seam drop out
        if not len(order):
            order = np.argsort(best_loss, kind="stable")
        _, first = np.unique(physical[order], return_index=True)
        chosen = order[np.sort(first)][: self.stage2_tiles]
        count = len(chosen)
        if self.stage2_shifts == (0,):
            # No shifts: the unshifted scores above already decide, so phase B has nothing to add.
            best = best_loss[chosen]
            slot_of = best_slot[chosen]
            best_patch = centre[chosen, slot_of]
            best_choice = np.zeros((count, 3), dtype=np.int64)
        else:
            neighbours = np.clip(best_slot[chosen, None] + np.asarray([-1, 0, 1]), 0, len(slot_ids) - 1)
            neighbour_valid = slots[chosen[:, None], neighbours]
            window = raw[chosen[:, None], neighbours]  # (m, 3, 36, 36)
            best = np.full(count, np.inf)
            best_choice = np.zeros((count, 3), dtype=np.int64)  # neighbour, shift y, shift x
            best_patch = np.zeros((count, FINE_PATCH, FINE_PATCH), dtype=np.uint8)
            chosen_transforms = transforms[chosen]
            for dy in self.stage2_shifts:
                for dx in self.stage2_shifts:
                    shifted = window[:, :, pad + dy : pad + dy + FINE_PATCH, pad + dx : pad + dx + FINE_PATCH]
                    shifted = self._d4_groups(shifted, chosen_transforms)
                    loss = np.where(neighbour_valid, self._loss(shifted, target, target_bin), np.inf)
                    pick = np.argmin(loss, axis=1)
                    value = loss[np.arange(count), pick]
                    better = value < best
                    best[better] = value[better]
                    best_choice[better] = np.stack([pick, np.full(count, dy), np.full(count, dx)], axis=1)[better]
                    best_patch[better] = shifted[np.arange(count), pick][better]
            slot_of = neighbours[np.arange(count), best_choice[:, 0]]
        ranking = np.argsort(best, kind="stable")
        patches = best_patch[ranking]
        return EdgeRanking(
            descriptors=valid[chosen][ranking],
            physical=physical[chosen][ranking],
            loss=best[ranking],
            angles=np.asarray(FINE_ANGLES, dtype=np.float32)[slot_ids[slot_of]][ranking],
            shifts=np.stack([best_choice[:, 2], best_choice[:, 1]], axis=1).astype(np.int8)[ranking],  # (x, y)
            patches=patches,
            matched=patches.reshape(count, FINE_PATCH // 2, 2, FINE_PATCH // 2, 2).mean(axis=(2, 4)).reshape(count, 256)
            / 255.0,
        )

    # -- matching -------------------------------------------------------------------

    def _held_solids(
        self, solid_cells: np.ndarray, frame_number: int, frame: FrameUse, is_bright: np.ndarray
    ) -> dict[int, int]:
        """Solid cells that keep last frame's tile (``solid_hold``), claiming those tiles first.

        A cell holds while it is still the same kind of solid and its tile is free: tiles taken
        by this frame's edge cells (or by another held cell) force a normal re-pick, as does a
        bright tile whose colour clashes with an adjacent edge cell (tone matching only).
        Cell ``c`` refreshes on frames where ``(frame + c) % solid_hold == 0``, so the
        refreshes are spread out rather than strobing together.
        """
        held: dict[int, int] = {}
        if not self.solid_hold:
            return held
        index = self.index
        for cell in solid_cells.tolist():
            previous = int(self.previous[cell])
            if previous < 0 or self.previous_edge[cell] or (frame_number + cell) % self.solid_hold == 0:
                continue
            if index.tile_classes[previous] != ("solid_bright" if is_bright[cell] else "solid_dark"):
                continue
            if self.solid_allowed is not None and not self.solid_allowed[previous]:
                continue
            tile = int(index.physical_indices[previous])
            if tile in frame.used:
                continue
            rgb = None
            if self.tones is not None and is_bright[cell]:
                rgb = self.tones.solid_rgb[previous]
                edge_colour = frame.neighbor_rgb(cell, edge_only=True)
                if edge_colour is not None and np.linalg.norm(rgb - edge_colour) > self.tone_hold_tolerance:
                    continue  # the held tile clashes with an edge cell that is now beside it
            held[cell] = previous
            frame.add(cell, tile, rgb)
        return held

    def match(self, queries: np.ndarray, frame_number: int, fine_targets: np.ndarray | None = None) -> MatchResult:
        cells = self.cells
        if queries.shape != (cells, 256):
            raise ValueError(f"expected ({cells}, 256) queries, got {queries.shape}")
        index = self.index
        edge_cells = self._is_edge_cell(queries)
        selected = np.empty(cells, dtype=np.int64)
        angles = np.zeros(cells, dtype=np.float32)
        shifts = np.zeros((cells, 2), dtype=np.int8)
        fine = np.zeros(cells, dtype=np.bool_)
        matched_cells = np.zeros((cells, 256), dtype=np.float32)
        frame = FrameUse(int(round(cells**0.5)))
        used_this_frame = frame.used

        # Edge cells first: rank each cell's distinct tiles, then give the hardest cells
        # (highest best loss) first pick, so no physical tile repeats within the frame.
        edge_list = np.flatnonzero(edge_cells)
        rankings: dict[int, EdgeRanking] = {}
        shortlists: dict[int, np.ndarray] = {}
        if len(edge_list):
            shortlist = self.edge_shortlist(queries[edge_list])
            for offset, cell in enumerate(edge_list):
                candidates = shortlist[offset]
                shortlists[int(cell)] = candidates
                windows = index.fine_windows(candidates, self.stage2_slots) if fine_targets is not None else None
                rankings[int(cell)] = (
                    self._stage2_ranked(fine_targets[cell], candidates, windows)
                    if windows is not None
                    else self._l2_ranked(queries[cell], candidates)
                )
        for cell in sorted(rankings, key=lambda c: -rankings[c].loss[0]):
            ranking = rankings[cell]
            taken = used_this_frame if self.unique_edge_tiles else ()
            free = [k for k, tile in enumerate(ranking.physical.tolist()) if tile not in taken]
            if not free and self.cells > 16:
                # Past 4x4 the best few tiles of a cell can all be taken: fall back to its wider shortlist
                # (plain L2, unrotated window) so the frame still shows distinct tiles. 4x4 keeps its
                # original behaviour.
                wider = self._l2_ranked(queries[cell], shortlists[cell])
                free_wider = [k for k, tile in enumerate(wider.physical.tolist()) if tile not in taken]
                if free_wider:
                    ranking, free = wider, free_wider
            pick = free[0] if free else 0  # every shortlisted tile is taken: reuse the best one
            picked = int(ranking.descriptors[pick])
            selected[cell] = picked
            matched_cells[cell] = ranking.matched[pick]
            angles[cell] = ranking.angles[pick]
            shifts[cell] = ranking.shifts[pick]
            fine[cell] = ranking.patches is not None
            self._record(cell, picked, True, frame_number)
            frame.add(
                cell,
                int(ranking.physical[pick]),
                None if self.tones is None else self.tones.bright_pixel_rgb(picked),
                edge=True,
            )

        # Solid cells: Top-K distinct tiles with cooldown, hysteresis, and a maximum hold.
        # Tiles already taken this frame (by any cell) are penalised out of contention.
        low, high = self.target_range
        is_bright = ((queries * 255.0 - low) / (high - low)).mean(axis=1) >= 0.5
        solid_cells = np.flatnonzero(~edge_cells)
        held = self._held_solids(solid_cells, frame_number, frame, is_bright)
        searched = np.asarray([cell for cell in solid_cells.tolist() if cell not in held], dtype=np.int64)
        found: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if len(searched):
            search_k = min(self.solid_top_k * index.solid_max_variants, max(MAX_SOLID_SEARCH_K, index.solid_count))
            distances, candidates = index.search_solid(queries[searched], search_k)
            for offset, cell in enumerate(searched):
                found[int(cell)] = (distances[offset], candidates[offset])
        order = solid_cells.tolist()
        if self.tones is not None:  # outward from the edge cells, so tones spread from the silhouette
            order.sort(key=lambda c: (frame.edge_distance(c), c))
        for cell in order:
            tone_cell = self.tones is not None and bool(is_bright[cell])
            if cell in held:
                selected[cell] = held[cell]
                matched_cells[cell] = index.features_of(held[cell])[0]
                self._record(cell, held[cell], False, frame_number)
                continue
            cell_distances, cell_candidates = found[cell]
            unique_positions: list[int] = []
            seen_physical: set[int] = set()
            for position, candidate in enumerate(cell_candidates):
                if candidate < 0:
                    continue
                if self.solid_allowed is not None and not self.solid_allowed[candidate]:
                    continue
                if tone_cell and index.tile_classes[candidate] != "solid_bright":
                    continue  # a tone-matched bright cell chooses among bright views only
                physical_candidate = int(index.physical_indices[candidate])
                if physical_candidate in seen_physical and not tone_cell:
                    continue
                seen_physical.add(physical_candidate)
                unique_positions.append(position)
                if len(unique_positions) == self.solid_top_k:
                    break
            ids = cell_candidates[unique_positions]
            base = cell_distances[unique_positions]
            previous = self.previous[cell]
            if previous >= 0 and bool(self.previous_edge[cell]):
                self.hold[cell] = 0
            # Solid fields retain their current tile until max-hold rotation.
            if previous >= 0 and previous not in ids:
                exact = float(np.mean((queries[cell] - index.features_of(previous)[0]) ** 2))
                previous_physical = index.physical_indices[previous]
                same_tile = np.flatnonzero(index.physical_indices[ids] == previous_physical)
                if len(same_tile):
                    ids = ids.copy()
                    base = base.copy()
                    ids[same_tile[0]] = previous
                    base[same_tile[0]] = exact
                else:
                    ids = np.append(ids, previous)
                    base = np.append(base, exact)
            if self.pure_best:
                picked = int(ids[int(np.argmin(base))])
                selected[cell] = picked
                self._record(cell, picked, False, frame_number)
                frame.add(cell, int(index.physical_indices[picked]))
                matched_cells[cell] = index.features_of(picked)[0]
                continue
            physical = index.physical_indices[ids]
            age = frame_number - self.last_used[physical]
            cooldown = self.cooldown_penalty * np.exp(-age / self.cooldown_frames)
            if previous >= 0:
                # Recent-use cooldown prevents global repetition, but must not fight the
                # same cell's hysteresis on every consecutive frame.
                cooldown = np.where(ids == previous, 0.0, cooldown)
            if used_this_frame:
                cooldown = cooldown + np.isin(physical, list(used_this_frame)).astype(np.float32)
            cost = base + cooldown
            if tone_cell:
                reference = frame.neighbor_rgb(cell)
                if reference is not None:
                    colours = self.tones.solid_rgb[ids]
                    distance = np.nan_to_num(np.linalg.norm(colours - reference, axis=1), nan=255.0)
                    cost = cost + self.tone_weight * distance / 255.0
            if previous >= 0:
                cost = cost + (ids != previous) * self.hysteresis_penalty
                if self.hold[cell] >= self.max_hold:
                    cost = cost + (ids == previous) * (0.25 + 0.02 * (self.hold[cell] - self.max_hold))
            shortlist_cells = np.argsort(cost)[: min(6, len(cost))]
            local_cost = cost[shortlist_cells]
            probabilities = np.exp(-(local_cost - local_cost.min()) / max(self.temperature, 1e-6))
            probabilities /= probabilities.sum()
            choice = int(self.rng.choice(shortlist_cells, p=probabilities))
            picked = int(ids[choice])
            selected[cell] = picked
            self._record(cell, picked, False, frame_number)
            frame.add(
                cell, int(index.physical_indices[picked]), self.tones.solid_rgb[picked] if tone_cell else None
            )
            matched_cells[cell] = index.features_of(picked)[0]
        grid = int(round(cells**0.5))
        matched = matched_cells.reshape(grid, grid, 16, 16)
        target = queries.reshape(grid, grid, 16, 16)
        return MatchResult(
            selected, float(np.mean(np.abs(target - matched))), target, matched, edge_cells, angles, fine, shifts
        )

    def _record(self, cell: int, picked: int, is_edge: bool, frame_number: int) -> None:
        if picked == self.previous[cell]:
            self.hold[cell] += 1
        else:
            self.hold[cell] = 1
        self.previous[cell] = picked
        self.previous_edge[cell] = is_edge
        self.last_used[int(self.index.physical_indices[picked])] = frame_number
