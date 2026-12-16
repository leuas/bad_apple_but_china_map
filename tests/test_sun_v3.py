import numpy as np
import pytest

from badapple_china.mars_quadtree import Leaf
from badapple_china.sun_matcher import Clip
from badapple_china.sun_motion import sample_times, structure
from badapple_china.sun_tracks import StableGrid, Track, cut_needed


def test_utc_sampling_does_not_wrap_or_bridge_missing_steps():
    assert sample_times([12, 48, 84, 108, 132, 156], 12, 72, 3) == [12, 84, 156]
    with pytest.raises(ValueError):
        sample_times([12, 48, 156], 12, 72, 3)
    with pytest.raises(ValueError):
        sample_times([12, 48, 48, 84], 12, 36, 3)


def test_structure_discount_for_exposure_only():
    reference = np.arange(48).reshape(6, 8)
    assert structure(reference, 2 * reference + 20) < .001
    assert structure(reference, np.roll(reference, 2, axis=1)) > 1


def test_split_inherits_clock_and_transformed_pixels_then_parent_advances():
    node = Leaf(0, 0, 8, 0)
    child = Leaf(0, 0, 2, 0)
    parent = Track(Clip(12, 8, 128, 3, 4), 0, True)
    inherited = parent.child(node, child)
    assert inherited.origin.advance(17) == Clip(108, 8, 32, 20, 4)
    assert parent.origin.advance(44).index == 47


def test_short_outline_is_ignored_and_longer_outline_releases_late():
    node = Leaf(0, 0, 4, 0)
    goals = np.zeros((60, 6, 8))
    goals[2:4] = .5
    goals[13:23] = .4
    grid = StableGrid({node: goals})
    sizes = [len(list(grid.visit(node, i))) for i in range(60)]
    assert sizes[:9] == [1]*9
    assert sizes[13:36] == [4]*23
    assert sizes[-1] == 1


def test_track_cuts_are_local_and_not_bound_to_parity_or_age():
    track = Track(Clip(100, 100, 80, 0), 0, True)
    for time in (1, 2, 3, 15, 24, 60, 149):
        assert not cut_needed(track, np.ones(7), 95, time)
        assert cut_needed(track, np.zeros(7), 95, time)
    assert not cut_needed(track, np.full(7, .45), 95, 3)
    assert cut_needed(track, np.ones(7), 30, 32)
