"""Common interface of all feature extractors.

An object is described by the cells of a 16 x 16 grid over its crop, not by one average: when half of
it is covered, the visible cells still find their partners. The ablation in research/results/ shows
that this helps every model, most of all under covering.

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
from . import calibration


@dataclass
class Crop:
    image: np.ndarray  # SxSx3 RGB uint8
    mask: np.ndarray  # SxS bool, object pixels inside the crop
    box: tuple[int, int, int, int]  # where it came from in the frame


@dataclass
class Feature:
    cells: np.ndarray  # n x C float32, every row has length 1. n = 1 for one vector per object
    key: str
    ms: float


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


GRID = 16  # cells per side that an object crop is divided into
SEEN = 0.35  # a cell counts when this share of it is object


def pool_cells(dense, mask: np.ndarray, grid: int | None = GRID) -> np.ndarray:
    """One vector per visible cell (n x C). `dense` is a C x h x w torch tensor; the mask covers the
    same picture. Only object pixels are averaged. `grid=None` keeps the cells of the model."""
    import torch
    import torch.nn.functional as F

    m = torch.from_numpy(mask).to(dense.device).float()[None, None]
    m = F.interpolate(m, dense.shape[-2:], mode="area")[0]
    value, weight = dense.float() * m, m
    if grid and dense.shape[-1] > grid:
        value, weight = F.adaptive_avg_pool2d(value, grid), F.adaptive_avg_pool2d(m, grid)
    value, weight = value.flatten(1), weight.flatten()
    keep = weight > SEEN
    if not keep.any():  # very small object: take what is there
        keep = weight >= weight.max()
    return (value[:, keep] / weight[keep].clamp(min=1e-4)).T.cpu().numpy().astype(np.float32)


def unit_rows(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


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
            "context": self.cfg.context, "mask_bg": self.cfg.mask_background, "readout": self.cfg.readout,
            "center": calibration.center_version(self.name),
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
    def raw(self, crops: list[Crop]) -> list[np.ndarray]:
        """Cells (n x C) of each crop, before centering."""

    def finish(self, cells: np.ndarray) -> np.ndarray:
        """Remove the part that all objects share, then bring every cell to length 1."""
        if self.cfg.readout == "mean":
            cells = cells.mean(0, keepdims=True)
        center = calibration.center(self.name)
        if center is not None and center.shape[0] == cells.shape[1]:
            cells = cells - center
        return unit_rows(cells)

    def extract(self, crop: Crop) -> Feature:
        start = time.perf_counter()
        cells = self.finish(self.raw([crop])[0])
        return Feature(cells, self.key, (time.perf_counter() - start) * 1000)
