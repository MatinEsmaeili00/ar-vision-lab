"""Small data types shared by every module. Images are RGB uint8, HxWx3."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detection:
    """One object in one frame, as reported by the segmentation model."""

    track_id: int  # temporary ID of the tracker, NOT the persistent identity
    label: str
    score: float
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels
    mask: np.ndarray  # bool HxW, what the camera really sees
    source: str = "sam3"  # sam3 | flow (carried by optical flow) | mock
    refined: np.ndarray | None = None  # active contour result, kept next to the raw mask
    contour_info: dict = field(default_factory=dict)

    @property
    def area(self) -> int:
        return int(self.mask.sum())


def mask_box(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if len(ys) == 0:
        return 0.0, 0.0, 0.0, 0.0
    return float(xs[0]), float(ys[0]), float(xs[-1] + 1), float(ys[-1] + 1)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0
