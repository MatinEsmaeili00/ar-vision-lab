"""Color histogram: the cheap baseline any learned feature has to beat."""
from __future__ import annotations

import cv2
import numpy as np

from .base import Crop, FeatureExtractor


class ColorHistExtractor(FeatureExtractor):
    name = "color_hist"
    model_id = "hsv-16x8+v8"

    def raw(self, crops: list[Crop]) -> list[np.ndarray]:
        return [self._one(c)[None] for c in crops]

    def finish(self, cells):
        return cells  # already has length 1

    @staticmethod
    def _one(crop: Crop) -> np.ndarray:
        hsv = cv2.cvtColor(crop.image, cv2.COLOR_RGB2HSV)
        mask = crop.mask.astype(np.uint8)
        hs = cv2.calcHist([hsv], [0, 1], mask, [16, 8], [0, 180, 0, 256]).ravel()
        v = cv2.calcHist([hsv], [2], mask, [8], [0, 256]).ravel()
        total = max(int(mask.sum()), 1)
        # Square root = Hellinger kernel: the cosine then equals the Bhattacharyya coefficient.
        return np.sqrt(np.concatenate([hs, v]) / (2 * total)).astype(np.float32)
