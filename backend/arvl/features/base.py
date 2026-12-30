"""Common interface of all feature extractors.

A fair comparison needs the same input for everyone, so cropping and masking happen here once
(`make_crop`) and every extractor gets the identical crop and mask.

`key` is the version of a representation. Two vectors may only be compared when their keys are
equal: same model, same revision, same layers, same crop settings. Object memory enforces this.
"""
from __future__ import annotations

import hashlib
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np

from ..config import FeatureConfig


@dataclass
class Crop:
    image: np.ndarray  # SxSx3 RGB uint8
    mask: np.ndarray  # SxS bool, object pixels inside the crop
    box: tuple[int, int, int, int]  # where it came from in the frame


@dataclass
class Feature:
    vector: np.ndarray  # float32, L2-normalised
    key: str
    ms: float
    dense: np.ndarray | None = None  # C x h x w, only when asked for


def make_crop(frame: np.ndarray, mask: np.ndarray, box, cfg: FeatureConfig) -> Crop | None:
    """Square crop around the object, padded by `context`, never stretched."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * (1 + 2 * cfg.context)
    if side < 8:
        return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0, Y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    S = int(round(side))
    out = np.full((S, S, 3), 127, np.uint8)
    m = np.zeros((S, S), bool)
    sx0, sy0, sx1, sy1 = max(X0, 0), max(Y0, 0), min(X0 + S, w), min(Y0 + S, h)
    if sx1 <= sx0 or sy1 <= sy0:
        return None
    out[sy0 - Y0 : sy1 - Y0, sx0 - X0 : sx1 - X0] = frame[sy0:sy1, sx0:sx1]
    m[sy0 - Y0 : sy1 - Y0, sx0 - X0 : sx1 - X0] = mask[sy0:sy1, sx0:sx1]
    if not m.any():
        return None
    if cfg.mask_background:
        out[~m] = 127
    size = cfg.crop_size
    interp = cv2.INTER_AREA if S > size else cv2.INTER_CUBIC
    image = cv2.resize(out, (size, size), interpolation=interp)
    small = cv2.resize(m.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
    return Crop(image, small, (X0, Y0, X0 + S, Y0 + S))


def normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32).ravel()
    return v / (np.linalg.norm(v) + 1e-8)


def pool_dense(dense, mask: np.ndarray):
    """Mean of the feature cells covered by the object. `dense` is a C x h x w torch tensor."""
    import torch

    h, w = dense.shape[-2:]
    weight = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    if weight.max() < 1e-3:
        weight[:] = 1.0
    wt = torch.from_numpy(weight).to(dense.device, torch.float32)
    return (dense.float() * wt).sum((-2, -1)) / wt.sum()


class FeatureExtractor(ABC):
    name = "base"
    model_id = ""
    revision = ""

    def __init__(self, cfg: FeatureConfig):
        self.cfg = cfg

    def _signature(self) -> dict:
        """Everything that changes the numbers."""
        return {
            "model": self.model_id, "revision": self.revision, "crop": self.cfg.crop_size,
            "context": self.cfg.context, "mask_bg": self.cfg.mask_background, "agg": self.cfg.aggregation,
        }

    @property
    def key(self) -> str:
        digest = hashlib.sha256(json.dumps(self._signature(), sort_keys=True).encode()).hexdigest()[:10]
        return f"{self.name}@{digest}"

    def describe(self) -> dict:
        return {"name": self.name, "key": self.key, **self._signature()}

    def load(self) -> None:
        pass

    @abstractmethod
    def _extract(self, crop: Crop, dense: bool) -> tuple[np.ndarray, np.ndarray | None]: ...

    def extract_many(self, crops: list[Crop]) -> list[np.ndarray]:
        """Vectors of many crops. Extractors with a fast batch path override this."""
        return [normalise(self._extract(c, False)[0]) for c in crops]

    def extract(self, crop: Crop, dense: bool = False) -> Feature:
        start = time.perf_counter()
        vector, grid = self._extract(crop, dense)
        return Feature(normalise(vector), self.key, (time.perf_counter() - start) * 1000, grid)
