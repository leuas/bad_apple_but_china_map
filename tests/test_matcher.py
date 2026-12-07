from pathlib import Path

import numpy as np
import pytest

from badapple_china import matcher
from badapple_china.features import BRIGHT, DARK, EDGE, FINE_ANGLES, FINE_EXT, FINE_PAD, LUMINANCE_HIGH, LUMINANCE_LOW, write_feature_bundle
from badapple_china.matcher import FeatureIndex, FrameUse, TemporalMatcher


def to_view(value: float) -> int:
    return int(round(LUMINANCE_LOW + value * (LUMINANCE_HIGH - LUMINANCE_LOW)))


def split_views(left: float, right: float) -> np.ndarray:
    view = np.empty((16, 16), dtype=np.uint8)
    view[:, :8], view[:, 8:] = to_view(left), to_view(right)
    return view.reshape(256)


def write_index(
    path: Path,
    views: np.ndarray,
    kinds: np.ndarray,
    augment_d4: bool = True,
    fine_patches: np.ndarray | None = None,
    fine_valid: np.ndarray | None = None,
) -> FeatureIndex:
    count = len(views)
    write_feature_bundle(
        path,
        views,
        kinds,
        {
            "tile_ids": np.arange(count),
            "paths": np.asarray([f"{i}.jpg" for i in range(count)]),
            "lons": np.zeros(count),
            "lats": np.zeros(count),
            "provinces": np.asarray(["test"] * count),
            "elevations": np.zeros(count),
            "crops": np.zeros(count, dtype=np.uint8),
            "warmth": np.zeros(count, dtype=np.float32),
        },
        count,
        augment_d4,
        fine_patches=fine_patches,
        fine_valid=fine_valid,
    )
    return FeatureIndex(path)


def make_solid_index(path: Path) -> FeatureIndex:
    values = np.linspace(0, 1, 32)
    views = np.repeat([to_view(v) for v in values], 256).reshape(32, 256)
    return write_index(path, views, np.full(32, DARK, dtype=np.uint8))


def test_static_cells_eventually_rotate(tmp_path):
    index = make_solid_index(tmp_path / "features.npz")
    matcher_ = TemporalMatcher(index, solid_top_k=8, max_hold=2, seed=7)
    queries = np.zeros((16, 256), dtype=np.float32)
    history = [matcher_.match(queries, frame).indices.copy() for frame in range(6)]
    assert any(np.any(frame != history[0]) for frame in history[3:])


def test_static_cells_stay_stable_before_max_hold(tmp_path):
    index = make_solid_index(tmp_path / "features.npz")
    matcher_ = TemporalMatcher(index, solid_top_k=8, max_hold=18, seed=7)
    queries = np.zeros((16, 256), dtype=np.float32)
    history = np.stack([matcher_.match(queries, frame).indices for frame in range(12)])
    assert np.mean(history[1:] != history[:-1]) < 0.02


def test_solids_stay_1x_and_edges_expand_d4(tmp_path):
    solids = np.repeat([to_view(0.0), to_view(0.02)], 256).reshape(2, 256)
    edge = split_views(0.0, 1.0)[None]
    views = np.concatenate([solids, edge, edge])
    kinds = np.asarray([DARK, DARK, EDGE, EDGE], dtype=np.uint8)
    index = write_index(tmp_path / "features.npz", views, kinds)
    assert index.solid_count == 2
    assert index.edge_count == 16
    assert index.descriptor_count == 18
    assert np.all(index.transforms[:2] == 0)
    assert np.array_equal(index.transforms[2:10], np.arange(8))
    # A top/bottom query is matched by a rotated variant of the left/right edge tile.
    query = np.zeros((16, 16), dtype=np.float32)
    query[8:, :] = 1.0
    queries = np.repeat(query.reshape(1, 256), 16, axis=0)
    result = TemporalMatcher(index, solid_top_k=2).match(queries, 0)
    assert result.mean_absolute_error < 1e-6
    assert np.all(index.transforms[result.indices] != 0)


def test_edge_cells_pick_exact_best_without_cooldown(tmp_path):
    views = np.stack([split_views(0.0, 1.0)] + [np.full(256, to_view(0.0))] * 3)
    kinds = np.asarray([EDGE, DARK, DARK, DARK], dtype=np.uint8)
    index = write_index(tmp_path / "edge.npz", views, kinds)
    matcher_ = TemporalMatcher(index, solid_top_k=2, edge_top_k=1, cooldown_penalty=10.0, seed=3)
    query = np.zeros((16, 16), dtype=np.float32)
    query[:, 8:] = 1.0
    queries = np.repeat(query.reshape(1, 256), 16, axis=0)
    for frame in range(5):
        result = matcher_.match(queries, frame)
        assert np.all(index.tile_ids[result.indices] == 0)
        assert result.mean_absolute_error < 1e-6


def test_edge_cells_use_plain_exact_l2_not_binary_match(tmp_path):
    binary_exact = split_views(0.49, 0.51)  # perfect binary match, worse L2
    lower_l2 = split_views(0.0, 1.0).reshape(16, 16).copy()
    lower_l2[0, :8] = to_view(0.6)  # 8 binary mismatches, much lower L2
    views = np.stack([binary_exact, lower_l2.reshape(256)])
    index = write_index(tmp_path / "l2.npz", views, np.full(2, EDGE, dtype=np.uint8), augment_d4=False)
    query = np.zeros((16, 16), dtype=np.float32)
    query[:, 8:] = 1.0
    queries = np.repeat(query.reshape(1, 256), 16, axis=0)
    result = TemporalMatcher(index, edge_candidates=32).match(queries, 0)
    assert index.tile_ids[result.indices[0]] == 1  # the lower-L2 tile wins the first pick
    assert index.tile_ids[result.indices[1]] == 0  # ...and a tile is never repeated within a frame
    assert result.edge_cells.all()


def test_ivf_scalar_quantizer_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(matcher, "IVF_LISTS", 8)
    monkeypatch.setattr(matcher, "IVF_NPROBE", 8)
    monkeypatch.setattr(matcher, "IVF_MIN_DESCRIPTORS", 200)
    rng = np.random.default_rng(1)
    views = rng.integers(35, 196, size=(100, 256), dtype=np.uint8)
    index = write_index(tmp_path / "ivf.npz", views, np.full(100, EDGE, dtype=np.uint8))
    assert type(index.edge_index).__name__ == "IndexIVFScalarQuantizer"
    assert index.edge_count == 800
    query = ((views[17].astype(np.float32) - LUMINANCE_LOW) / (LUMINANCE_HIGH - LUMINANCE_LOW))[None]
    _, ids = index.search_edge(query, 32)
    assert any(int(index.tile_ids[i]) == 17 for i in ids[0])


def test_faiss_solid_search_returns_nearest(tmp_path):
    index = make_solid_index(tmp_path / "features.npz")
    distances, indices = index.search_solid(np.full((1, 256), 0.51, dtype=np.float32), 3)
    assert distances.shape == indices.shape == (1, 3)
    assert int(indices[0, 0]) in {15, 16}


def fine_bundle(tmp_path, patch_sets, zero_only=False, name="fine.npz"):
    """Edge-only index whose stage-2 patches are given directly: (n, angles, 32, 32) uint8.

    Each 32x32 window is placed in the middle of a 36x36 patch (edge-replicated padding).
    """
    patch_sets = np.asarray(patch_sets, dtype=np.uint8)
    if patch_sets.shape[-1] == 32:
        patch_sets = np.pad(patch_sets, ((0, 0), (0, 0), (FINE_PAD, FINE_PAD), (FINE_PAD, FINE_PAD)), mode="edge")
    count = len(patch_sets)
    views = np.stack([split_views(0.0, 1.0)] * count)
    valid = np.ones((count, len(FINE_ANGLES)), dtype=bool)
    if zero_only:
        valid[:] = False
        valid[:, FINE_ANGLES.index(0.0)] = True
    return write_index(
        tmp_path / name, views, np.full(count, EDGE, dtype=np.uint8), augment_d4=False,
        fine_patches=patch_sets, fine_valid=valid,
    )


def split_target32() -> np.ndarray:
    target = np.zeros((32, 32), dtype=np.float32)
    target[:, 16:] = 1.0
    return target


def fine_queries(target32: np.ndarray):
    coarse = target32.reshape(16, 2, 16, 2).mean(axis=(1, 3)).reshape(1, 256)
    return np.repeat(coarse, 16, axis=0), np.repeat(target32.reshape(1, 1024), 16, axis=0)


def test_stage2_picks_the_best_fine_rotation(tmp_path):
    exact = (split_target32() * 255).astype(np.uint8)
    wrong = (255 - exact).astype(np.uint8)
    patches = np.stack([wrong] * len(FINE_ANGLES))
    patches[FINE_ANGLES.index(15.0)] = exact  # only the +15 degree window matches the silhouette
    index = fine_bundle(tmp_path, [patches])
    queries, fine_targets = fine_queries(split_target32())
    result = TemporalMatcher(index).match(queries, 0, fine_targets)
    assert result.edge_cells.all() and result.fine.all()
    assert np.all(result.angles == 15.0)
    assert result.mean_absolute_error < 1e-6  # matched luminance is the displayed stage-2 window


def test_stage2_respects_invalid_rotations(tmp_path):
    exact = (split_target32() * 255).astype(np.uint8)
    patches = np.stack([exact] * len(FINE_ANGLES))
    index = fine_bundle(tmp_path, [patches], zero_only=True)
    queries, fine_targets = fine_queries(split_target32())
    result = TemporalMatcher(index).match(queries, 0, fine_targets)
    assert np.all(result.angles == 0.0)  # slots that would need black corners are never scored


def test_stage2_hybrid_loss_weighs_binary_mismatch(tmp_path):
    soft = np.zeros((32, 32), dtype=np.uint8)
    soft[:, :16], soft[:, 16:] = 26, 230  # perfect silhouette, soft levels: MSE ~0.0104, 0 mismatches
    crisp = (split_target32() * 255).astype(np.uint8)
    crisp.reshape(-1)[480:521] = 122  # 41 mid-window px (shifts cannot slide them out) just across T=120: MSE ~0.0092, 4% mismatches
    patches = np.zeros((2, len(FINE_ANGLES), 32, 32), dtype=np.uint8)
    patches[0], patches[1] = soft, crisp
    index = fine_bundle(tmp_path, patches, zero_only=True)
    queries, fine_targets = fine_queries(split_target32())
    hybrid = TemporalMatcher(index).match(queries, 0, fine_targets)
    assert index.tile_ids[hybrid.indices[0]] == 0  # the binary term flips the choice
    mse_only = TemporalMatcher(index, hybrid_binary_weight=0.0).match(queries, 0, fine_targets)
    assert index.tile_ids[mse_only.indices[0]] == 1


def test_target_range_keeps_white_cells_solid(tmp_path):
    solids = np.stack([np.full(256, 60, dtype=np.uint8), np.full(256, 200, dtype=np.uint8)])
    edge = split_views(0.0, 1.0)[None]
    views = np.concatenate([solids, edge])
    kinds = np.asarray([DARK, DARK, EDGE], dtype=np.uint8)
    index = write_index(tmp_path / "range.npz", views, kinds, augment_d4=False)
    white = np.full((16, 256), 205.0 / 255.0, dtype=np.float32)  # silhouette white mapped to 205
    black = np.full((16, 256), 35.0 / 255.0, dtype=np.float32)
    plain = TemporalMatcher(index)
    assert plain._is_edge_cell(white).all()  # without the range, 0.8 looks like a mid-tone edge
    mapped = TemporalMatcher(index, target_range=(35.0, 205.0))
    assert not mapped._is_edge_cell(white).any()
    assert not mapped._is_edge_cell(black).any()
    half = white.copy()
    half[:, :128] = black[:, :128]
    assert mapped._is_edge_cell(half).all()


def test_solid_cooldown_falls_back_to_least_recently_used_when_pool_is_exhausted(tmp_path):
    # Five identical white tiles but sixteen solid cells: the pool can never satisfy every cell.
    views = np.full((5, 256), to_view(1.0), dtype=np.uint8)
    index = write_index(tmp_path / "pool.npz", views, np.full(5, DARK, dtype=np.uint8))
    matcher_ = TemporalMatcher(index, solid_top_k=40, max_hold=6, seed=11)
    queries = np.ones((16, 256), dtype=np.float32)
    usage = np.zeros(5)
    last_seen = {}
    gaps = []
    for frame in range(400):
        chosen = matcher_.match(queries, frame).indices
        assert np.all((chosen >= 0) & (chosen < index.solid_count))  # always a valid tile, never an error
        for tile in set(index.tile_ids[chosen].tolist()):
            usage[tile] += 1
            if tile in last_seen and last_seen[tile] != frame - 1:
                gaps.append(frame - last_seen[tile])
            last_seen[tile] = frame
    assert usage.min() > 0  # every tile is reused once the pool is exhausted
    assert usage.max() / usage.min() < 1.5  # ...evenly, i.e. least-recently-used first


def test_stage2_finds_the_best_window_shift(tmp_path):
    exact = (split_target32() * 255).astype(np.uint8)
    patch = np.pad(255 - exact, FINE_PAD, mode="edge")  # inverted everywhere...
    patch[FINE_PAD : FINE_PAD + 32, FINE_PAD + 2 : FINE_PAD + 34] = exact  # ...except a window slid +2 px in x
    patches = np.stack([patch] * len(FINE_ANGLES))[None]
    assert patches.shape[-1] == FINE_EXT
    index = fine_bundle(tmp_path, patches)
    queries, fine_targets = fine_queries(split_target32())
    result = TemporalMatcher(index).match(queries[:1].repeat(16, axis=0), 0, fine_targets)
    assert np.all(result.shifts[:, 0] == 2) and np.all(result.shifts[:, 1] == 0)
    assert result.mean_absolute_error < 1e-6


def test_edge_cells_never_share_a_tile_within_a_frame(tmp_path):
    # Sixteen identical (e.g. mirror-symmetric) edge cells over twenty equally good tiles.
    exact = (split_target32() * 255).astype(np.uint8)
    patches = np.stack([np.stack([exact] * len(FINE_ANGLES))] * 20)
    index = fine_bundle(tmp_path, patches, zero_only=True)
    queries, fine_targets = fine_queries(split_target32())
    matcher_ = TemporalMatcher(index)
    for frame in range(3):
        chosen = matcher_.match(queries, frame, fine_targets).indices
        assert len(set(index.physical_indices[chosen].tolist())) == 16


def test_hardest_edge_cell_picks_first(tmp_path):
    # Tile 0 is a perfect match for cell A and a decent one for cell B; tile 1 only suits B.
    # B is the harder cell (worse best loss), so it keeps its best tile and A takes the other.
    exact = (split_target32() * 255).astype(np.uint8)
    softer = np.clip(exact.astype(np.int32) * 0.8 + 20, 0, 255).astype(np.uint8)
    patches = np.stack([np.stack([exact] * len(FINE_ANGLES)), np.stack([softer] * len(FINE_ANGLES))])
    index = fine_bundle(tmp_path, patches, zero_only=True)
    queries, fine_targets = fine_queries(split_target32())
    noisy = fine_targets.copy()
    noisy[1] = np.clip(noisy[1] * 0.8 + 0.1 + 0.05, 0, 1)  # cell 1 is closest to tile 1 (softer)
    result = TemporalMatcher(index).match(queries, 0, noisy)
    assert len(set(index.physical_indices[result.indices[:2]].tolist())) == 2


def binary_pair(tmp_path, augment_d4=False):
    """Tile 0: soft grey levels but the exact silhouette. Tile 1: lower L2, four mismatched pixels."""
    soft = split_views(0.08, 0.92)  # binary-perfect, L2 ~1.6
    near = split_views(0.0, 1.0).reshape(16, 16).copy()
    near[:2, :2] = 130  # four bright pixels on the dark side: Hamming 4, L2 ~1.0
    views = np.stack([soft, near.reshape(256), split_views(0.5, 0.5)])
    index = write_index(tmp_path / "bin.npz", views, np.full(3, EDGE, dtype=np.uint8), augment_d4=augment_d4)
    query = np.zeros((1, 16, 16), dtype=np.float32)
    query[:, :, 8:] = 1.0
    return index, query.reshape(1, 256)


def test_hamming_search_finds_the_exact_silhouette(tmp_path):
    index, query = binary_pair(tmp_path)
    ids = index.search_edge_binary(query, 3)[0]
    assert [int(index.tile_ids[i]) for i in ids[:2]] == [0, 1]  # Hamming 0, then 4
    assert index.edge_binary_index.ntotal == index.edge_count


def test_hamming_search_covers_every_d4_orientation(tmp_path):
    index, query = binary_pair(tmp_path, augment_d4=True)
    transposed = query.reshape(16, 16).T.reshape(1, 256)  # a silhouette split top/bottom
    best = int(index.search_edge_binary(transposed, 1)[0][0])
    assert int(index.tile_ids[best]) == 0 and index.transforms[best] != 0


def test_edge_shortlist_unions_l2_and_hamming_candidates(tmp_path):
    index, query = binary_pair(tmp_path)
    l2_only = TemporalMatcher(index, edge_candidates=1, binary_candidates=0).edge_shortlist(query)[0]
    assert [int(index.tile_ids[i]) for i in l2_only] == [1]  # L2 alone misses the exact silhouette
    union = TemporalMatcher(index, edge_candidates=1, binary_candidates=2).edge_shortlist(query)[0]
    assert {int(index.tile_ids[i]) for i in union} == {0, 1}
    assert len(set(union.tolist())) == len(union)  # duplicates are merged


def white_pool(tmp_path, solids=90):
    views = np.full((solids, 256), to_view(1.0), dtype=np.uint8)
    kinds = np.full(solids, DARK, dtype=np.uint8)
    return write_index(tmp_path / "pool64.npz", views, kinds)


def test_sixty_four_solid_cells_draw_distinct_tiles_from_the_whole_pool(tmp_path):
    index = white_pool(tmp_path, solids=90)
    matcher_ = TemporalMatcher(index, solid_top_k=0, cells=64, seed=5)  # 0 = every distinct solid tile
    assert matcher_.solid_top_k == 90
    queries = np.ones((64, 256), dtype=np.float32)
    for frame in range(30):
        result = matcher_.match(queries, frame)
        assert len(set(index.physical_indices[result.indices].tolist())) == 64
    assert result.target.shape == (8, 8, 16, 16) and result.matched.shape == (8, 8, 16, 16)
    with pytest.raises(ValueError):
        matcher_.match(queries[:16], 0)  # the cell count is fixed per matcher


def test_sixty_four_edge_cells_fall_back_to_wider_shortlist_for_distinct_tiles(tmp_path):
    # Seventy identical silhouettes, but stage 2 only keeps four tiles per cell.
    exact = (split_target32() * 255).astype(np.uint8)
    patches = np.stack([np.stack([exact] * len(FINE_ANGLES))] * 70)
    index = fine_bundle(tmp_path, patches, zero_only=True)
    coarse = split_target32().reshape(16, 2, 16, 2).mean(axis=(1, 3)).reshape(1, 256)
    queries, fine_targets = np.repeat(coarse, 64, axis=0), np.repeat(split_target32().reshape(1, 1024), 64, axis=0)
    result = TemporalMatcher(index, cells=64, stage2_tiles=4, edge_candidates=70).match(queries, 0, fine_targets)
    assert len(set(index.physical_indices[result.indices].tolist())) == 64


def test_stage2_can_be_restricted_to_chosen_angles_without_shifts(tmp_path):
    exact = (split_target32() * 255).astype(np.uint8)
    wrong = (255 - exact).astype(np.uint8)
    patches = np.stack([wrong] * len(FINE_ANGLES))
    patches[FINE_ANGLES.index(15.0)] = exact
    patches[FINE_ANGLES.index(7.5)] = exact  # a window that is only reachable at an angle outside the subset
    index = fine_bundle(tmp_path, patches[None])
    queries, fine_targets = fine_queries(split_target32())
    light = TemporalMatcher(index, stage2_angles=(-30.0, -15.0, 0.0, 15.0, 30.0), stage2_shifts=(0,))
    result = light.match(queries, 0, fine_targets)
    assert np.all(result.angles == 15.0) and np.all(result.shifts == 0)
    assert result.mean_absolute_error < 1e-6
    only_far = TemporalMatcher(index, stage2_angles=(30.0,), stage2_shifts=(0,))
    assert np.all(only_far.match(queries, 0, fine_targets).angles == 30.0)  # only subset angles are ever used


def test_stage2_options_are_validated(tmp_path):
    index = fine_bundle(tmp_path, [np.stack([(split_target32() * 255).astype(np.uint8)] * len(FINE_ANGLES))])
    for bad in ({"stage2_angles": (10.0,)}, {"stage2_angles": ()}, {"stage2_shifts": (3,)}, {"cells": 0}):
        with pytest.raises(ValueError):
            TemporalMatcher(index, **bad)


def bright_pool(tmp_path, count=90):
    views = np.full((count, 256), to_view(1.0), dtype=np.uint8)
    return write_index(tmp_path / "bright.npz", views, np.full(count, BRIGHT, dtype=np.uint8))


def test_solid_hold_staggers_refreshes_and_keeps_tiles_distinct(tmp_path):
    index = bright_pool(tmp_path)
    matcher_ = TemporalMatcher(index, solid_top_k=0, cells=16, solid_hold=4, seed=3)
    queries = np.ones((16, 256), dtype=np.float32)
    previous = matcher_.match(queries, 0).indices
    changes = []
    for frame in range(1, 41):
        chosen = matcher_.match(queries, frame).indices
        assert len(set(index.physical_indices[chosen].tolist())) == 16
        changed = np.flatnonzero(chosen != previous)
        assert all((frame + cell) % 4 == 0 for cell in changed)  # only a cell's own refresh frame can change it
        changes.append(len(changed))
        previous = chosen
    assert max(changes) <= 4  # about a quarter of the cells at most, never all of them at once


def test_solid_hold_defaults_off_and_rejects_negatives(tmp_path):
    index = bright_pool(tmp_path, 20)
    assert TemporalMatcher(index).solid_hold == 0
    with pytest.raises(ValueError):
        TemporalMatcher(index, solid_hold=-1)


def test_held_tiles_yield_to_edge_cells_class_changes_and_the_allowed_mask(tmp_path):
    index = bright_pool(tmp_path, 8)
    matcher_ = TemporalMatcher(index, solid_top_k=0, cells=4, solid_hold=4)
    matcher_.previous[:] = [0, 1, 2, 3]
    bright, dark = np.ones(4, dtype=bool), np.zeros(4, dtype=bool)
    cells = np.arange(4)
    frame = FrameUse(2)
    frame.used.add(1)  # an edge cell already took cell 1's tile this frame
    held = matcher_._held_solids(cells, 1, frame, bright)
    assert held == {0: 0, 2: 2}  # cell 1 yields; cell 3 refreshes on this frame ((1 + 3) % 4 == 0)
    assert frame.used == {0, 1, 2}  # held tiles are claimed before any other solid cell picks
    assert matcher_._held_solids(cells, 1, FrameUse(2), dark) == {}  # a white cell turning black cannot hold a white tile
    masked = TemporalMatcher(index, cells=4, solid_hold=4, solid_allowed=np.arange(index.descriptor_count) != 0)
    masked.previous[:] = [0, 1, 2, 3]
    assert 0 not in masked._held_solids(cells, 1, FrameUse(2), bright)


def test_solid_allowed_mask_removes_tiles_from_every_cell(tmp_path):
    index = bright_pool(tmp_path, 30)
    allowed = np.arange(index.descriptor_count) >= 10
    matcher_ = TemporalMatcher(index, solid_top_k=0, cells=16, solid_allowed=allowed)
    queries = np.ones((16, 256), dtype=np.float32)
    for frame in range(10):
        assert np.all(matcher_.match(queries, frame).indices >= 10)


class FakeTones:
    """Stands in for solids.ToneModel: a colour per solid descriptor and one for every edge view."""

    def __init__(self, solid_rgb, edge_rgb):
        self.solid_rgb = np.asarray(solid_rgb, dtype=np.float32)
        self.edge_rgb = np.asarray(edge_rgb, dtype=np.float32)

    def bright_pixel_rgb(self, descriptor):
        return self.edge_rgb


def test_frame_use_tracks_neighbors_colours_and_edge_distance():
    frame = FrameUse(4)
    assert sorted(frame.neighbors(0)) == [1, 4, 5] and len(frame.neighbors(5)) == 8
    assert frame.neighbor_rgb(5) is None and frame.edge_distance(5) == 4  # nothing placed yet
    frame.add(0, 9, np.asarray([200.0, 200.0, 200.0]), edge=True)
    frame.add(2, 8, np.asarray([100.0, 100.0, 100.0]))
    assert np.allclose(frame.neighbor_rgb(1), [150, 150, 150])  # mean of its placed neighbours (cells 0 and 2)
    assert np.allclose(frame.neighbor_rgb(1, edge_only=True), [200, 200, 200])
    assert frame.neighbor_rgb(15) is None
    assert frame.edge_distance(0) == 0 and frame.edge_distance(5) == 1 and frame.edge_distance(15) == 3
    assert frame.used == {8, 9}


def tone_index(tmp_path, tones=24):
    """Bright solid tiles of identical luma (so only colour can decide) plus one edge tile for cell 0."""
    views = np.concatenate([np.full((tones, 256), to_view(1.0), dtype=np.uint8), split_views(0.0, 1.0)[None]])
    kinds = np.concatenate([np.full(tones, BRIGHT, dtype=np.uint8), [EDGE]]).astype(np.uint8)
    return write_index(tmp_path / "tone.npz", views, kinds, augment_d4=False)


def split_queries(cells=16, edge_cells=(0,)):
    queries = np.ones((cells, 256), dtype=np.float32)
    for cell in edge_cells:
        queries[cell] = split_views(0.0, 1.0).astype(np.float32) / 255.0
    return queries


def test_bright_cells_take_the_tone_of_their_placed_neighbours(tmp_path):
    index = tone_index(tmp_path)
    # Tile k drifts from cool white (k=0) to cream (k=23); the edge tile's bright side is cream-ish.
    solid_rgb = [(200.0 + k, 205.0 + k * 0.5, 215.0 - 2.0 * k) for k in range(24)]
    edge_rgb = (222.0, 216.0, 170.0)
    tones = FakeTones(solid_rgb, edge_rgb)
    matcher_ = TemporalMatcher(index, solid_top_k=0, cells=16, tones=tones, tone_weight=0.5, seed=1)
    result = matcher_.match(split_queries(), 0)
    assert result.edge_cells.tolist() == [True] + [False] * 15
    chosen = [int(index.tile_ids[i]) for i in result.indices]
    assert len(set(chosen)) == 16  # strict global uniqueness is unchanged
    first = int(np.argmin(np.linalg.norm(np.asarray(solid_rgb) - edge_rgb, axis=1)))
    assert chosen[1] == first  # the first cell placed beside the edge takes the closest tone
    pairs = [(a, b) for a in range(1, 16) for b in range(a + 1, 16) if b - a == 4 or (b - a == 1 and b % 4)]  # 4-neighbours

    def mean_jump(tiles):
        return float(np.mean([np.linalg.norm(np.asarray(solid_rgb[tiles[a]]) - solid_rgb[tiles[b]]) for a, b in pairs]))

    plain = TemporalMatcher(index, solid_top_k=0, cells=16, seed=1).match(split_queries(), 0)
    plain_tiles = [int(index.tile_ids[i]) for i in plain.indices]
    assert mean_jump(chosen) < mean_jump(plain_tiles)  # neighbouring bright cells end up closer in colour


def test_tone_matching_places_cells_outward_from_the_edge(tmp_path):
    index = tone_index(tmp_path)
    tones = FakeTones([(200.0, 205.0, 210.0)] * 24, (200.0, 205.0, 210.0))
    matcher_ = TemporalMatcher(index, solid_top_k=0, cells=16, tones=tones, seed=1)
    order = []
    original = matcher_._record
    matcher_._record = lambda cell, picked, is_edge, frame: (order.append(cell), original(cell, picked, is_edge, frame))[1]
    matcher_.match(split_queries(edge_cells=(5,)), 0)
    frame = FrameUse(4)
    frame.edge_cells.add(5)
    solid_order = [c for c in order if c != 5]
    assert [frame.edge_distance(c) for c in solid_order] == sorted(frame.edge_distance(c) for c in solid_order)


def test_tone_matched_bright_cells_never_settle_for_dark_tiles(tmp_path):
    views = np.concatenate([np.full((70, 256), to_view(1.0)), np.full((100, 256), to_view(0.1))]).astype(np.uint8)
    kinds = np.concatenate([np.full(70, BRIGHT), np.full(100, DARK)]).astype(np.uint8)
    index = write_index(tmp_path / "mixed.npz", views, kinds, augment_d4=False)
    tones = FakeTones(np.where(np.arange(170)[:, None] < 70, 200.0, np.nan).repeat(3, axis=1), (200.0, 200.0, 200.0))
    matcher_ = TemporalMatcher(index, solid_top_k=0, cells=64, tones=tones, seed=2)
    for frame in range(5):
        result = matcher_.match(np.ones((64, 256), dtype=np.float32), frame)
        assert set(index.tile_classes[result.indices]) == {"solid_bright"}
        assert len(set(index.physical_indices[result.indices].tolist())) == 64


def test_held_bright_tile_is_repicked_when_its_colour_clashes_with_an_adjacent_edge_cell(tmp_path):
    index = tone_index(tmp_path, tones=4)
    tones = FakeTones([(200, 205, 210), (200, 205, 210), (230, 215, 160), (230, 215, 160)], (205, 205, 205))
    bright = np.ones(4, dtype=bool)

    def held_with(previous_tile):
        matcher_ = TemporalMatcher(index, solid_top_k=0, cells=4, solid_hold=4, tones=tones, tone_hold_tolerance=30.0)
        matcher_.previous[:] = [previous_tile, 0, 0, 0]
        frame = FrameUse(2)
        frame.add(1, 99, tones.edge_rgb, edge=True)  # an edge cell now touches cell 0
        return matcher_._held_solids(np.asarray([0]), 1, frame, bright)

    assert held_with(0) == {0: 0}  # a similar tone stays
    assert held_with(2) == {}  # a cream tile next to a grey-white edge cell is re-picked
    untoned = TemporalMatcher(index, solid_top_k=0, cells=4, solid_hold=4)
    untoned.previous[:] = [2, 0, 0, 0]
    frame = FrameUse(2)
    frame.add(1, 99, np.asarray([205.0, 205.0, 205.0]), edge=True)
    assert untoned._held_solids(np.asarray([0]), 1, frame, bright) == {0: 2}  # without tone matching it holds


def test_pure_best_takes_each_cells_lowest_loss_candidate_ignoring_uniqueness(tmp_path):
    values = [1.0, 0.9, 0.8, 0.7]
    views = np.stack([np.full(256, to_view(v), dtype=np.uint8) for v in values] * 6)
    index = write_index(tmp_path / "best.npz", views, np.full(len(views), BRIGHT, dtype=np.uint8), augment_d4=False)
    queries = np.ones((16, 256), dtype=np.float32)
    strict = TemporalMatcher(index, solid_top_k=0, cells=16, seed=1).match(queries, 0)
    assert len(set(index.physical_indices[strict.indices].tolist())) == 16  # the default stays unique
    best = TemporalMatcher(index, solid_top_k=0, cells=16, pure_best=True, solid_hold=4).match(queries, 0)
    assert len(set(index.physical_indices[best.indices].tolist())) == 1  # one tile wins every cell
    assert index.base_views[index.base_of[best.indices[0]]].mean() == to_view(1.0)
    assert best.mean_absolute_error <= strict.mean_absolute_error


def test_pure_best_edges_ignore_uniqueness(tmp_path):
    exact = (split_target32() * 255).astype(np.uint8)
    patches = np.stack([np.stack([exact] * len(FINE_ANGLES))] * 6)
    index = fine_bundle(tmp_path, patches, zero_only=True)
    queries, fine_targets = fine_queries(split_target32())
    best = TemporalMatcher(index, pure_best=True).match(queries, 0, fine_targets)
    assert len(set(index.physical_indices[best.indices].tolist())) == 1  # all sixteen cells pick the same top tile
