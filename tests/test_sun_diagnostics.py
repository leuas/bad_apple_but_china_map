import json

import numpy as np
import pytest

from badapple_china import sun_diagnostics as diag


@pytest.fixture
def panel(monkeypatch):
    monkeypatch.setattr(diag, "WIDTH", 8)
    monkeypatch.setattr(diag, "HEIGHT", 6)
    monkeypatch.setattr(diag, "PIXELS", 48)


def test_transition_counts_decoded_pixels_including_seams(panel):
    old = diag._crops([
        [0, 0, 2, 6, 0, 0, 4, 8, 0],
        [2, 0, 4, 6, 0, 0, 4, 8, 0],
        [4, 0, 8, 6, 0, 0, 8, 8, 0],
    ])
    new = diag._crops([
        [0, 0, 2, 6, 0, 0, 4, 9, 0],
        [2, 0, 4, 6, 0, 0, 4, 9, 2],  # same position/index, different turn
        [4, 0, 6, 6, 0, 0, 4, 9, 0],  # inherited source, new box
        [6, 0, 8, 6, 4, 0, 4, 9, 0],
    ])
    stats = diag._Metrics()
    y = np.full((6, 8), 250, dtype=np.uint8)
    first, mask = stats.step(900, old, y)
    assert first["area_fractions"] is None
    assert mask is None
    after = y.copy()
    after[0, 0] = 251
    after[:, 2:4] = 0  # verifies unsigned subtraction does not wrap
    after[:, 4:] = 240
    row, mask = stats.step(901, new, after)
    np.testing.assert_array_equal(mask, np.tile([0, 0, 1, 1, 2, 2, 2, 2], (6, 1)))
    assert list(row["area_fractions"].values()) == [0.25, 0.25, 0.5]
    assert list(row["abs_luma_change"].values()) == [1, 3000, 240]
    assert row["switch_rate"] == 0.5
    next_crops = {box: (x, y, w, i + 1, t) for box, (x, y, w, i, t) in new.items()}
    row, _ = stats.step(902, next_crops, after)
    assert list(row["luma_change_shares"].values()) == [None] * 3
    metrics = stats.aggregate({"fps": 12.5})
    assert metrics["summary"] == {"fps": 12.5}
    assert metrics["luma_change_shares"]["replacement"] == pytest.approx(3000 / 3241)
    assert metrics["area_fractions"]["continuation"] == 0.625
    assert metrics["grid_change_rate"] == 0.25
    assert metrics["switch_rate"] == pytest.approx(1 / 6)
    assert metrics["even_odd_motion_ratio"] == 0
    assert metrics["max_enlargement"] == 2
    assert metrics["runs"] == dict(count=6, mean=11 / 6, median=2,
                                   fraction_gt_15=0, fraction_gt_30=0,
                                   fraction_le_3=1, uninterrupted_150=0)


def test_run_thresholds_and_index_jump(panel):
    stats = diag._Metrics()
    y = np.zeros((6, 8), dtype=np.uint8)
    for i in range(150):
        crops = {(0, 0, 4, 6): (0, 0, 4, i, 0),
                 (4, 0, 8, 6): (0, 0, 4, i + (i >= 15) + (i >= 45), 0)}
        stats.step(900 + i, crops, y)
    aggregate = stats.aggregate({})
    assert aggregate["runs"] == dict(count=4, mean=75, median=67.5,
                                     fraction_gt_15=0.75, fraction_gt_30=0.5,
                                     fraction_le_3=0, uninterrupted_150=1)
    assert aggregate["even_odd_motion_ratio"] is None


@pytest.mark.parametrize(("boxes", "message"), [
    ([(0, 0, 4, 6)], "do not cover"),
    ([(0, 0, 8, 6), (0, 0, 4, 6)], "overlapping"),
    ([(0, 0, 9, 6)], "outside panel"),
])
def test_reject_invalid_partition(panel, boxes, message):
    with pytest.raises(ValueError, match=message):
        diag._crops([[*box, 0, 0, 4, 0, 0] for box in boxes])


def test_manifest_frame_validation(panel, tmp_path):
    (tmp_path / "summary.json").write_text('{"frames": 150}')
    manifest = tmp_path / "frames.jsonl"
    crops = [[0, 0, 8, 6, 0, 0, 4, 0, 0]]
    manifest.write_text(json.dumps(dict(frame=901, crops=crops)) + "\n")
    with pytest.raises(ValueError, match=r"frames\.jsonl:1: expected source frame 900"):
        diag._load(tmp_path)
    manifest.write_text(json.dumps(dict(frame=900, crops=crops)) + "\n")
    with pytest.raises(ValueError, match="expected 150 frames, got 1"):
        diag._load(tmp_path)
