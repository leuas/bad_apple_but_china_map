import numpy as np
from PIL import Image

from badapple_china.sun_flow import direction_loss, solar_flow, target_flow


def _silhouette(x_edge, y_edge=0, *, diagonal=False):
    y, x = np.ogrid[:480, :640]
    mask = x + y >= x_edge if diagonal else (x >= x_edge) & (y >= y_edge)
    return Image.fromarray(np.uint8(mask) * 255)


def _solar(dx, dy, *, flicker=False):
    y, x = np.mgrid[:12, :16]
    frames = []
    for i in range(3):
        u, v = x - dx * i, y - dy * i
        f = 18 * np.sin(.51 * u + .23 * v) + 23 * np.cos(.56 * v - .19 * u)
        f += 11 * np.cos(.72 * u - .36 * v)
        if flicker:
            f = (1, .7, 1.25)[i] * f + (0, 25, -18)[i]
            f[(i + 5) % 12, (2 * i + 7) % 16] += 35
        frames.append(np.uint8(np.rint(120 + f)))
    return np.asarray(frames)


def test_target_contour_motion_and_flat_cell():
    flow = target_flow([_silhouette(280), _silhouette(283), _silhouette(283)])
    box = (536, 240, 596, 320)
    np.testing.assert_allclose(flow(0, box), [6, 0, 1], atol=.01)
    np.testing.assert_allclose(flow(1, box), [0, 0, 1], atol=.01)
    np.testing.assert_array_equal(flow(0, (700, 240, 760, 320)), 0)
    np.testing.assert_array_equal(flow(2, box), 0)
    np.testing.assert_array_equal(flow(-1, box), 0)


def test_target_diagonal_reports_only_normal_component():
    flow = target_flow([_silhouette(480, diagonal=True), _silhouette(484, diagonal=True)])
    vx, vy, confidence = flow(0, (510, 390, 600, 480))
    np.testing.assert_allclose([vx, vy], [4, 4], atol=.35)
    assert confidence > .7


def test_target_scene_cut_does_not_leak_into_next_pair():
    first = _silhouette(280)
    # The lower contour looks like a normal translation in both pairs.
    # Only the global scene-cut gate should reject the first one.
    upper_half = np.arange(480)[:, None] < 240
    second, third = (Image.fromarray(np.asarray(_silhouette(x)) ^ (255 * upper_half).astype(np.uint8))
                     for x in (282, 284))
    flow = target_flow([first, second, third])
    box = (536, 610, 596, 690)
    np.testing.assert_array_equal(flow(0, box), 0)
    np.testing.assert_allclose(flow(1, box), [4, 0, 1], atol=.01)


def test_solar_small_translation_transformed_axes_and_width_scaling():
    view = _solar(.34, -.22, flicker=True)
    result = solar_flow(np.stack((view, view[..., ::-1], view[:, ::-1, :], view)),
                        np.array([32, 32, 32, 160]))
    np.testing.assert_allclose(result[0, :2], [.68, -.44], atol=.16)
    np.testing.assert_allclose(result[1], result[0] * [-1, 1, 1], atol=1e-5)
    np.testing.assert_allclose(result[2], result[0] * [1, -1, 1], atol=1e-5)
    np.testing.assert_allclose(result[3], result[0] * [5, 5, 1], atol=1e-5)
    assert np.all(result[:, 2] > .5)


def test_solar_zero_motion_and_unreliable_cases():
    fixed = _solar(0, 0)
    flicker = np.stack((fixed[0], fixed[0] + 20, fixed[0] - 20))
    flat = np.broadcast_to(np.array([30, 70, 50], dtype=np.uint8)[:, None, None], fixed.shape)
    stripes = np.broadcast_to(np.uint8(100 + 50 * np.cos(np.arange(16))), fixed.shape)
    reversing = _solar(.85, 0)[[0, 1, 0]]
    random = np.random.default_rng(92).integers(0, 256, size=fixed.shape, dtype=np.uint8)
    result = solar_flow(np.stack((fixed, flicker, flat, stripes, reversing, random)),
                        np.full(6, 32))
    np.testing.assert_array_equal(result[:, :2], 0)
    assert np.all(result[:2, 2] > .5)
    np.testing.assert_array_equal(result[2:], 0)


def test_solar_details_have_physical_units_and_empty_batches_work():
    view = _solar(.4, 0)
    flow, info = solar_flow(np.stack((view, view)), [32, 64], details=True)
    assert flow.shape == (2, 3)
    assert info["local_speeds"].shape == (2, 4)
    np.testing.assert_allclose(info["local_speeds"][1], 2 * info["local_speeds"][0])
    np.testing.assert_allclose(info["direction_histogram"].sum(axis=1), 1)
    assert np.all(info["direction_histogram"][:, 0] > .7)
    assert np.all(info["divergence_confidence"] > 0)
    np.testing.assert_allclose(info["divergence"], 0, atol=.08)
    assert solar_flow(np.empty((0, 3, 12, 16), dtype=np.uint8), []).shape == (0, 3)


def test_direction_loss_orders_candidates_and_respects_confidence():
    candidates = [[3, 0, 1], [1, 0, 1], [-3, 0, 1], [0, 0, 1], [0, 0, 0]]
    same, slow, opposite, stationary, unknown = direction_loss([3, 0, 1], candidates)
    assert same == 0 < slow < stationary < unknown < opposite
    loss = direction_loss([0, 0, 1], candidates)
    assert loss[3] == 0 < loss[0] < loss[4]
    np.testing.assert_array_equal(direction_loss([3, 0, 0], candidates), 0)
    np.testing.assert_allclose(direction_loss([3, 0, .5], candidates),
                               .5 * direction_loss([3, 0, 1], candidates))
