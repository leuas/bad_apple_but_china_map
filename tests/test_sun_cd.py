import numpy as np
import pytest
from PIL import Image

from badapple_china.cli import make_parser
from badapple_china.mars_quadtree import Leaf
from badapple_china.sun_composition import DetailGrid, Footprints, inherit, keep_views, shapes
from badapple_china.sun_matcher import Clip, TURNS
from badapple_china.sun_regions import Options, edge_loss, field_scores, largest_blob, valid_sites
from badapple_china.sun_visual_metrics import _largest_component


def test_cd_polarity_changes_targets_only():
    args = make_parser().parse_args(["sun-cd", "d", "--source-video", "local.mp4"])
    assert args.output_dir.as_posix() == "output/sun_v3_cd"
    originals = [Image.new("L", (640, 480), color) for color in [0, 255, 42]]
    reference = shapes(originals, False)
    inverted = shapes(originals, True)
    for node in reference:
        np.testing.assert_array_equal(inverted[node], 255-reference[node])
    assert originals[2].getpixel((0, 0)) == 42


def test_blob_ranking_detects_connected_holes_and_is_not_a_pixel_count():
    masks = np.random.default_rng(19).random((80, 6, 8)) < .5
    np.testing.assert_allclose(largest_blob(masks), [_largest_component(m)/48 for m in masks])
    pair = np.zeros((2, 6, 8), bool)
    pair[0, :2, :2] = True
    pair[1, 0, ::2] = True
    np.testing.assert_allclose(largest_blob(pair), [4/48, 1/48])


def test_fields_prefer_correct_tails_even_at_matching_mean():
    fields = np.full((2, 6, 6, 8), 110, dtype=np.uint8)
    fields[1, :, :, :4] = 45
    fields[1, :, :, 4:] = 175
    _, scores = field_scores(fields, False, np.array([False, False]))
    assert scores[0] < scores[1]
    faint = np.full_like(fields, 7)
    dark, _ = field_scores(faint, True, np.array([False, True]))
    assert dark[1] < dark[0]


def test_limb_orientation_and_playback_shape_are_checked():
    goal = np.zeros((6, 12, 16), dtype=np.float32)
    goal[:, :, 8:] = 1
    views = np.stack([goal, 1-goal])*115 + 12
    loss = edge_loss(views, goal, True)
    assert loss[0] < loss[1]
    assert keep_views(views, np.stack([goal]*2), np.array([5, 5]), True).tolist() == [True, False]


def test_off_disk_coverage_rejects_padded_or_persistently_black_areas():
    bad = np.zeros((1024, 1024), int)
    bad[120, 130] = 1
    integral = np.pad(bad.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sites = np.array([[0, 20, 40], [100, 100, 40], [101, 130, 40], [990, 190, 40]])
    assert valid_sites(integral, sites).tolist() == [False, False, True, False]


@pytest.mark.parametrize("turn", TURNS)
def test_nested_split_preserves_clock_and_pixels_at_fine_scale(turn):
    rgb = np.random.default_rng(20).integers(256, size=(3, 88, 112, 3), dtype=np.uint8)
    parent = Leaf(0, 0, 4, 0)
    child = Leaf(1, 2, 1, 0)
    clip = Clip(8, 16, 80, 1, turn)
    result = inherit(clip, parent, child)
    expected = clip.advance().image(rgb).crop((20, 30, 40, 45))
    assert result.advance().image(rgb).tobytes() == expected.tobytes()


def test_diversity_penalizes_mirrored_and_time_offset_copies():
    node = Leaf(0, 0, 4, 0)
    used = Footprints(3)
    used.add(node, Clip(124, 120, 64, 12), 112)
    options = Options(np.array([[125, 121, 64, 12, 4], [125, 121, 64, 43, 2], [420, 500, 64, 12, 4]]),
                      np.zeros(3), np.full(3, 112))
    penalties = used.penalties(Leaf(4, 0, 4, 0), options, 0)
    assert penalties[0] > penalties[1] > penalties[2]


def test_grid_only_subdivides_sustained_complex_edges():
    root = Leaf(0, 0, 2, 0)
    goals = np.zeros((22, 12, 16), np.uint8)
    goals[0, :, 7:10] = 255
    goals[2:6, :, 8:] = 255
    goals[10:14, :, 7:10] = 255
    grid = DetailGrid({root: goals})
    sizes = [len(list(grid.visit(root, i))) for i in range(len(goals))]
    assert sizes[0] == sizes[3] == sizes[-1] == 1
    assert sizes[10] == sizes[14] == 4
