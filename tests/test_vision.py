import cv2
import numpy as np
import pytest
from conftest import RED

from arvl.config import ContourConfig, FeatureConfig
from arvl.contours.refine import refine
from arvl.features.base import make_crop
from arvl.pipeline import polygons
from arvl.tracking.motion import BoxKalman, FlowPropagator
from arvl.types import mask_iou


def disc(shape, x, y, r):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (xx - x) ** 2 + (yy - y) ** 2 <= r * r


@pytest.mark.parametrize("method", ["kass", "gac", "morph_gac", "chan_vese"])
def test_contours_repair_a_loose_mask(method):
    truth = disc((240, 320), 160, 120, 60)
    frame = np.full((240, 320, 3), 200, np.uint8)
    frame[truth] = 40
    frame = cv2.GaussianBlur(frame, (0, 0), 1)
    loose = disc((240, 320), 163, 122, 63)
    out, info = refine(frame, loose, ContourConfig(method=method, iterations=60))
    assert info["changed"]
    assert mask_iou(out, truth) >= mask_iou(loose, truth) - 0.01


def test_contour_never_enters_another_object():
    frame = np.full((200, 300, 3), 190, np.uint8)
    a, b = disc((200, 300), 110, 100, 50), disc((200, 300), 180, 100, 40)
    a &= ~b
    frame[a], frame[b] = 90, 20  # the neighbour has the stronger edge
    for method in ("kass", "gac", "morph_gac", "chan_vese"):
        out, _ = refine(frame, a, ContourConfig(method=method, balloon=1, max_shift=0.2), others=b)
        assert not (out & b).any(), method


def test_crop_is_square_and_background_is_removed():
    frame = np.zeros((100, 200, 3), np.uint8)
    frame[:] = (0, 255, 0)
    m = disc((100, 200), 190, 50, 20)  # partly outside the frame
    frame[m] = RED
    crop = make_crop(frame, m, (170, 30, 200, 71), FeatureConfig(crop_size=224))
    assert crop.image.shape == (224, 224, 3)
    assert not (crop.image == (0, 255, 0)).all(-1).any()


def test_polygons_keep_holes():
    ring = disc((200, 200), 100, 100, 60) & ~disc((200, 200), 100, 100, 25)
    canvas = np.zeros((200, 200), np.uint8)
    for p in polygons(ring):
        one = np.zeros_like(canvas)
        cv2.fillPoly(one, [(np.array(p).reshape(-1, 2) / 10000 * 200).round().astype(np.int32)], 1)
        canvas ^= one
    assert mask_iou(canvas.astype(bool), ring) > 0.95


def test_flow_moves_a_mask_with_the_picture():
    rng = np.random.default_rng(1)
    base = cv2.GaussianBlur(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), (0, 0), 3)
    base = cv2.normalize(base, None, 0, 255, cv2.NORM_MINMAX)
    mask = disc((240, 320), 150, 120, 40)
    shift = np.float32([[1, 0, 8], [0, 1, 4]])
    moved = cv2.warpAffine(base, shift, (320, 240), borderMode=cv2.BORDER_REFLECT)
    f = FlowPropagator()
    assert f.update(base) is None
    out = FlowPropagator.warp(mask, f.update(moved))
    truth = disc((240, 320), 158, 124, 40)
    assert mask_iou(out, truth) > 0.93 > mask_iou(mask, truth)


def test_kalman_predicts_then_slows_down():
    k = BoxKalman((0, 0, 20, 20), 0.0)
    for i in range(1, 20):
        k.update((i * 5, 0, i * 5 + 20, 20), i * 0.1)
    near, far = k.peek(2.0)[0], k.peek(30.0)[0]
    assert 95 < near < 110
    assert far < 160  # it does not fly away while the object is hidden
