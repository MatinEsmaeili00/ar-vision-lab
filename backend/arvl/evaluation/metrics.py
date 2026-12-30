"""Metrics. Every function works on ground truth; nothing here is estimated without it."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def dice(a: np.ndarray, b: np.ndarray) -> float:
    total = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / total) if total else 1.0


def _edge(mask: np.ndarray) -> np.ndarray:
    m = np.pad(mask.astype(np.uint8), 1)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8)))[1:-1, 1:-1].astype(bool)


def boundary_f(pred: np.ndarray, gt: np.ndarray, tolerance: float = 0.008) -> float:
    """Boundary F-measure as in DAVIS (Perazzi et al. 2016): an edge pixel counts as right when the
    other contour is within `tolerance` x image diagonal. Uses a distance transform."""
    p, g = _edge(pred), _edge(gt)
    if not p.any() or not g.any():
        return float(p.any() == g.any())
    r = np.ceil(tolerance * np.hypot(*gt.shape))
    near_g = cv2.distanceTransform((~g).astype(np.uint8), cv2.DIST_L2, 5) <= r
    near_p = cv2.distanceTransform((~p).astype(np.uint8), cv2.DIST_L2, 5) <= r
    precision, recall = near_g[p].mean(), near_p[g].mean()
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def shape_change(prev: np.ndarray, cur: np.ndarray) -> float:
    """1 - IoU after removing the shift of the center: how much the outline itself changed."""
    if not prev.any() or not cur.any():
        return np.nan
    (y0, x0), (y1, x1) = (np.array(np.nonzero(m)).mean(1) for m in (prev, cur))
    M = np.float32([[1, 0, x1 - x0], [0, 1, y1 - y0]])
    moved = cv2.warpAffine(prev.astype(np.uint8), M, prev.shape[::-1]).astype(bool)
    return 1 - iou(moved, cur)


def box_iou(a, b) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(iw, 0) * max(ih, 0)
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def match(scores: np.ndarray, least: float = 0.5) -> list[tuple[int, int]]:
    """One-to-one assignment of rows to columns with at least `least` overlap."""
    if not scores.size:
        return []
    return [(a, b) for a, b in zip(*linear_sum_assignment(-scores)) if scores[a, b] >= least]


def identity_scores(frames: list[dict[str, object]]) -> dict:
    """ID switches and IDF1 (Ristani et al. 2016) over annotated objects.

    `frames`: per frame {ground truth object: predicted identity or None when it was not found or
    the system said it does not know}. DAVIS does not annotate everything in the picture, so
    detections of unannotated things are ignored instead of being counted as false positives.
    """
    objects = sorted({o for f in frames for o in f})
    last, switches = {}, 0
    pairs: dict[tuple, int] = {}
    n_gt = n_pred = 0
    for f in frames:
        for o, p in f.items():
            n_gt += 1
            if p is None:
                continue
            n_pred += 1
            pairs[o, p] = pairs.get((o, p), 0) + 1
            if o in last and last[o] != p:
                switches += 1
            last[o] = p
    ids = sorted({p for _, p in pairs}, key=str)
    table = np.zeros((len(objects), len(ids)))
    for (o, p), n in pairs.items():
        table[objects.index(o), ids.index(p)] = n
    hits = sum(table[a, b] for a, b in zip(*linear_sum_assignment(-table))) if table.size else 0
    return {"idf1": float(2 * hits / (n_gt + n_pred)) if n_gt else None, "id_switches": switches,
            "found": float(n_pred / n_gt) if n_gt else None}


def auroc(positive, negative) -> float:
    """Chance that a random positive scores above a random negative."""
    from scipy.stats import rankdata

    p, n = np.asarray(positive), np.asarray(negative)
    ranks = rankdata(np.r_[p, n])
    return float((ranks[: len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def bootstrap(groups: dict[str, list[float]], rounds: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% interval. Resamples whole videos: objects of one video are not independent."""
    groups = {k: v for k, v in groups.items() if v}
    if not groups:
        return (float("nan"),) * 3
    sums, counts = np.array([sum(v) for v in groups.values()]), np.array([len(v) for v in groups.values()])
    pick = np.random.default_rng(seed).integers(0, len(sums), (rounds, len(sums)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    return float(sums.sum() / counts.sum()), *map(float, np.percentile(means, [2.5, 97.5]))
