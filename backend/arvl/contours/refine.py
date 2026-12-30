"""Active contour refinement of a segmentation mask.

Builds on github.com/MatinEsmaeili00/active-contour-snakes-claude2 (Kass snake, morphological GAC,
morphological Chan-Vese with scikit-image, MIT) and adds: start from the SAM 3 mask instead of a
circle, a classic level-set Geodesic Active Contour, a region of interest, and occlusion safety.

Occlusion safety. Edge-based contours like to jump to the strong edge of whatever covers the
object. Two hard limits prevent that:
  * the contour may only move inside a narrow band around the SAM 3 boundary (`max_shift`);
  * pixels that belong to another segmented object are never taken.

References: Kass, Witkin, Terzopoulos 1988 · Caselles, Kimmel, Sapiro 1997 · Chan, Vese 2001 ·
Marquez-Neila, Baumela, Alvarez 2014.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from skimage.segmentation import (
    active_contour,
    inverse_gaussian_gradient,
    morphological_chan_vese,
    morphological_geodesic_active_contour,
)

from ..config import ContourConfig
from ..types import mask_iou

ROI_MAX = 256  # contours run on a crop of at most this many pixels per side


def edge_alignment(gray: np.ndarray, mask: np.ndarray) -> float:
    """Mean image gradient along the mask boundary, relative to the crop's mean gradient.

    A hint without ground truth, not an accuracy: a contour stuck on a wrong strong edge
    scores high too. Judge refinement with IoU and boundary F against ground truth.
    """
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    g = np.hypot(gx, gy)
    m = mask.astype(np.uint8)
    boundary = (cv2.dilate(m, None) - cv2.erode(m, None)).astype(bool)
    return float(g[boundary].mean() / (g.mean() + 1e-6)) if boundary.any() else 0.0


def refine(
    frame: np.ndarray, mask: np.ndarray, cfg: ContourConfig,
    others: np.ndarray | None = None, init: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Return (refined mask, info). On any doubt the original mask is returned unchanged."""
    start = time.perf_counter()
    info: dict = {"method": cfg.method, "changed": False}
    if cfg.method == "none" or mask.sum() < 60:
        return mask, info

    h, w = mask.shape
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    size = max(ys[-1] - ys[0], xs[-1] - xs[0]) + 1
    pad = int(0.15 * size) + 6
    y0, y1 = max(ys[0] - pad, 0), min(ys[-1] + pad + 1, h)
    x0, x1 = max(xs[0] - pad, 0), min(xs[-1] + pad + 1, w)
    scale = min(1.0, ROI_MAX / max(y1 - y0, x1 - x0))
    shape = (max(int((x1 - x0) * scale), 8), max(int((y1 - y0) * scale), 8))

    def shrink(m):
        return cv2.resize(m[y0:y1, x0:x1].astype(np.uint8), shape, interpolation=cv2.INTER_AREA) > 0

    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, shape, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    raw = shrink(mask)
    seed = shrink(init) if init is not None and init.any() else raw

    try:
        result, extra = METHODS[cfg.method](gray, seed, cfg)
    except Exception as exc:  # numerical failure: keep SAM's answer and say so
        return mask, {**info, "error": str(exc)[:120]}
    info.update(extra)

    # Safety limits, see module docstring.
    reach = max(int(round(cfg.max_shift * size * scale)), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    r = raw.astype(np.uint8)
    result = (result & (cv2.dilate(r, kernel) > 0)) | (cv2.erode(r, kernel) > 0)
    if others is not None:
        result &= ~(shrink(others) & ~raw)
    if not result.any() or mask_iou(result, raw) < 0.4:
        return mask, {**info, "rejected": True}

    full = np.zeros_like(mask)
    up = cv2.resize(result.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) > 0.5
    full[y0:y1, x0:x1] = up
    info.update(
        changed=True, iou_with_raw=round(mask_iou(full, mask), 4),
        area_change=round(float(full.sum() / max(mask.sum(), 1) - 1), 4),
        edge_before=round(edge_alignment(gray, raw), 3), edge_after=round(edge_alignment(gray, result), 3),
        ms=round((time.perf_counter() - start) * 1000, 1),
    )
    return full, info


def _kass(gray, seed, cfg):
    contours, _ = cv2.findContours(seed.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = max(contours, key=cv2.contourArea)[:, 0, ::-1].astype(float)  # row, col
    n = int(np.clip(len(points) / 2, 40, 240))
    points = points[np.linspace(0, len(points) - 1, n, endpoint=False).astype(int)]
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.5)
    snake = active_contour(
        smooth, points, alpha=cfg.elasticity, beta=cfg.rigidity, gamma=0.01, w_line=0,
        w_edge=cfg.edge_attraction, max_num_iter=max(cfg.iterations * 2, 10), convergence=cfg.convergence,
    )
    out = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(out, [np.round(snake[:, ::-1]).astype(np.int32)], 1)
    return out.astype(bool), {"points": n}


def _stopping(gray):
    return inverse_gaussian_gradient(gray.astype(float), alpha=100, sigma=1.5)


def _morph_gac(gray, seed, cfg):
    out = morphological_geodesic_active_contour(
        _stopping(gray), num_iter=cfg.iterations, init_level_set=seed.astype(np.int8),
        smoothing=cfg.smoothing, balloon=cfg.balloon, threshold="auto",
    )
    return out.astype(bool), {}


def _gac(gray, seed, cfg):
    """Classic level-set GAC:  dphi/dt = g|grad phi|(curvature + balloon) + grad g . grad phi"""
    g = _stopping(gray).astype(np.float32)
    gy, gx = np.gradient(g)
    m = seed.astype(np.uint8)
    phi = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    dt, used = 0.2, 0
    for used in range(1, cfg.iterations * 3 + 1):
        py, px = np.gradient(phi)
        norm = np.sqrt(px * px + py * py) + 1e-6
        curvature = np.gradient(py / norm, axis=0) + np.gradient(px / norm, axis=1)
        # Upwind transport keeps the contour from oscillating across the edge.
        ax, ay = cfg.edge_attraction * gx, cfg.edge_attraction * gy
        fx, bx = np.roll(phi, -1, 1) - phi, phi - np.roll(phi, 1, 1)
        fy, by = np.roll(phi, -1, 0) - phi, phi - np.roll(phi, 1, 0)
        transport = np.where(ax > 0, ax * fx, ax * bx) + np.where(ay > 0, ay * fy, ay * by)
        step = dt * (g * norm * (curvature + cfg.balloon) + 5.0 * transport)
        phi = phi + step
        if np.abs(step[np.abs(phi) < 2]).max(initial=0) < cfg.convergence * 0.02:
            break
    return phi > 0, {"steps": used}


def _chan_vese(gray, seed, cfg):
    out = morphological_chan_vese(
        gray, num_iter=cfg.iterations, init_level_set=seed.astype(np.int8), smoothing=cfg.smoothing,
        lambda1=cfg.region_inside, lambda2=cfg.region_outside,
    )
    return out.astype(bool), {}


METHODS = {"kass": _kass, "gac": _gac, "morph_gac": _morph_gac, "chan_vese": _chan_vese}
