from collections import Counter

import numpy as np
from PIL import Image

from badapple_china.sun_eight import CELLS, MIN_SHOT, _vector, region_motion, shot_bounds, storyboard


def test_wall_has_exactly_64_whole_rectangles():
    assert [n.box for n in CELLS] == [
        (x,y,x+160,y+120) for y in range(0,960,120) for x in range(0,1280,160)]
    shots = storyboard([Image.new("L",(640,480),255)]*10)
    assert Counter(s.cell for s in shots) == Counter(range(64))
    assert all((s.start,s.stop,s.action)==(0,10,"corona") for s in shots)


def test_edits_follow_shape_and_ignore_small_drift():
    goals = np.zeros((40,12,16),np.float32)
    goals[:17,:,:8] = 1
    goals[17:,:,8:] = 1
    goals[5,2,3] = 0
    assert shot_bounds(goals) == [0,17,40]
    noisy = np.random.default_rng(4).random((150,12,16))
    assert np.diff(shot_bounds(noisy)).min() >= MIN_SHOT


def test_motion_groups_do_not_cross_row_ends_or_opposite_directions():
    flow = np.zeros((64,3))
    flow[6:10] = [(2,0,1),(4,0,1),(6,0,1),(-4,0,1)]
    flow[16] = (2,0,.01)
    result = region_motion(flow)
    np.testing.assert_array_equal(result[6:10,0], [3,3,6,-4])
    assert not result[16].any()
    assert _vector(np.zeros((2,4,6,8))).shape == (8,48)
