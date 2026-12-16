from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from badapple_china.cli import make_parser
from badapple_china.sun_event_bank import Disks
from badapple_china.sun_event_report import natural_window
from badapple_china.sun_events import clock
from badapple_china.sun_joint import MotionPolicy, score_playback, trend_cost
from badapple_china.sun_matcher import Clip
from badapple_china.sun_regions import sample


def test_clock_rejects_gap_duplicate_and_end_of_series():
    assert clock([9, 45, 81, 165], 9, 72, 3) == [9, 81, 165]
    with pytest.raises(ValueError):
        clock([9, 45, 165], 9, 72, 3)
    with pytest.raises(ValueError):
        clock([9, 9, 81], 9, 72, 2)
    with pytest.raises(ValueError):
        clock([9, 81], 9, 72, 3)


def test_native_disk_keeps_the_same_rectangle_and_transform():
    bank = Disks.__new__(Disks)
    bank.scale = 2
    clip = Clip(34, 50, 48, 9, 6)
    converted = bank.native(clip)
    assert converted.box == tuple(2*x for x in clip.box)
    assert (converted.index, converted.turn) == (9, 6)
    assert make_parser().parse_args(["sun-events", "e4"]).stage == "e4"


def test_flow_sampling_after_geometric_transform():
    gray = np.random.default_rng(1).integers(0, 256, (5, 64, 64), dtype="u1")
    sites = np.array([[4, 8, 32, 0, t] for t in (0, 2, 4, 6)])
    views = sample(gray, sites, np.arange(3), 2)
    np.testing.assert_array_equal(views[0], gray[:3, 4:16, 2:18])
    np.testing.assert_array_equal(views[1], views[0, :, ::-1, ::-1])
    np.testing.assert_array_equal(views[2], views[0, :, :, ::-1])
    np.testing.assert_array_equal(views[3], views[0, :, ::-1, :])


def test_trend_cost_and_measured_transition_require_real_changes():
    target = np.array([35., 50., 80., 160., 180.])
    actual = np.array([32., 37., 52., 75., 99.])
    curves = np.stack([actual, actual[::-1], np.full(5, 50.)])
    assert trend_cost(curves, 13+118*target/255).argmin() == 0
    assert natural_window(target, actual)
    assert natural_window(target[::-1], actual[::-1])
    assert not natural_window(target, actual[::-1])
    assert not natural_window(target, np.linspace(62,64,5))
    assert not natural_window(target, actual+40)


def test_event_change_is_not_a_continuation_even_with_consecutive_local_ids():
    rng = np.random.default_rng(9)
    disks = SimpleNamespace(scale=1, slices={"a":slice(0,4), "b":slice(4,8)},
                            gray=rng.integers(0,256,(8,32,32),dtype="u1"))
    frames = [Image.new("L",(640,480),255)]*4
    records = [dict(crops=[[0,0,40,30,0,0,32,i,0]],events=[event]) for i,event in enumerate("abbb")]
    scores = score_playback(records, disks, frames)
    assert scores["mean_run"] == 2
    assert records[0]["flow_continues"] == [False]
    assert records[1]["flow_continues"] == [True]
    assert scores["cosine"] is None


def test_retention_does_not_change_spatial_baseline_in_direction_only_mode():
    frames = [Image.new("L",(640,480))]*3
    policy = MotionPolicy("a", None, frames)
    assert not policy.retention(False, None, None, None)
