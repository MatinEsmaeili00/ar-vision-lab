"""Color histogram: the cheap baseline any learned feature has to beat."""
from __future__ import annotations

import cv2
import numpy as np

from .base import Crop, FeatureExtractor


class ColorHistExtractor(FeatureExtractor):
    name = "color_hist"
    model_id = "hsv-16x8+v8"

    def _extract(self, crop: Crop, dense: bool):
        hsv = cv2.cvtColor(crop.image, cv2.COLOR_RGB2HSV)
        mask = crop.mask.astype(np.uint8)
        hs = cv2.calcHist([hsv], [0, 1], mask, [16, 8], [0, 180, 0, 256]).ravel()
        v = cv2.calcHist([hsv], [2], mask, [8], [0, 256]).ravel()
        total = max(int(mask.sum()), 1)
        # Square root = Hellinger kernel: the cosine then equals the Bhattacharyya coefficient.
        return np.sqrt(np.concatenate([hs, v]) / total), None
