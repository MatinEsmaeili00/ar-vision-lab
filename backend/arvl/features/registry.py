"""Loads extractors on demand and keeps one copy of each in memory."""
from __future__ import annotations

import logging
import threading

import numpy as np

from ..config import FeatureConfig
from .base import Crop, Feature, FeatureExtractor, normalise, pool_dense

log = logging.getLogger("arvl.features")

# Pre-calibration defaults. research/results/ holds the measurement behind each value.
DEFAULT_THRESHOLDS = {"diffusion": 0.80, "dinov2": 0.70, "clip": 0.80, "hybrid": 0.75, "sam3": 0.80, "color_hist": 0.80}


class Sam3RoiExtractor(FeatureExtractor):
    """Mean of SAM 3's own backbone features under the mask. Free: they are already computed.

    Unlike the others it sees the whole frame, not the crop, so background can leak in through
    attention. Reported separately for that reason.
    """

    name, model_id = "sam3", "facebook/sam3 backbone, frame ROI"
    needs_frame_features = True

    def _signature(self) -> dict:
        return {"model": self.model_id}

    def _extract(self, crop, dense):
        raise RuntimeError("use from_frame()")

    def from_frame(self, grid, mask: np.ndarray) -> Feature:
        vector = pool_dense(grid, mask).cpu().numpy()
        return Feature(normalise(vector), f"{self.key}-{grid.shape[-1]}", 0.0)


class HybridExtractor(FeatureExtractor):
    """Diffusion + DINOv2, joined so that the cosine is a weighted mean of the two cosines.

    Idea: Zhang et al., "A Tale of Two Features", NeurIPS 2023 - diffusion features carry spatial
    layout and appearance, DINOv2 carries meaning, and their mistakes differ.
    """

    name, model_id = "hybrid", "diffusion + dinov2"
    parts = ("diffusion", "dinov2")

    def __init__(self, cfg, hub: "FeatureHub"):
        super().__init__(cfg)
        self.hub = hub

    def _signature(self) -> dict:
        return {"parts": [self.hub.get(p).key for p in self.parts], "weight": self.cfg.hybrid_weight}

    def load(self) -> None:
        for p in self.parts:
            self.hub.get(p)

    def join(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        w = self.cfg.hybrid_weight
        return normalise(np.concatenate([np.sqrt(w) * a, np.sqrt(1 - w) * b]))

    def _extract(self, crop, dense):
        a, b = (normalise(self.hub.get(p)._extract(crop, False)[0]) for p in self.parts)
        return self.join(a, b), None

    def extract_many(self, crops):
        return [self.join(a, b) for a, b in zip(*(self.hub.get(p).extract_many(crops) for p in self.parts))]


class FeatureHub:
    def __init__(self, cfg: FeatureConfig):
        self.cfg = cfg
        self._loaded: dict[str, FeatureExtractor] = {}
        self._lock = threading.RLock()
        self._use = threading.Lock()

    def get(self, name: str) -> FeatureExtractor:
        with self._lock:
            if name not in self._loaded:
                ex = self._create(name)
                log.info("loading feature extractor %s (%s)", name, ex.model_id)
                ex.load()
                self._loaded[name] = ex
            return self._loaded[name]

    def _create(self, name: str) -> FeatureExtractor:
        if name == "color_hist":
            from .color_hist import ColorHistExtractor as cls
        elif name == "clip":
            from .vit import ClipExtractor as cls
        elif name == "dinov2":
            from .vit import DinoV2Extractor as cls
        elif name == "diffusion":
            from .diffusion import DiffusionExtractor as cls
        elif name == "sam3":
            cls = Sam3RoiExtractor
        elif name == "hybrid":
            return HybridExtractor(self.cfg, self)
        else:
            raise ValueError(f"unknown extractor {name!r}")
        return cls(self.cfg)

    def reconfigure(self, cfg: FeatureConfig) -> None:
        """New settings change `key`, so old and new vectors can never be mixed up."""
        self.cfg = cfg
        for ex in self._loaded.values():
            ex.cfg = cfg

    def extract(self, name: str, crop: Crop, mask: np.ndarray, frame_grid=None) -> Feature | None:
        ex = self.get(name)
        with self._use:  # live sessions and experiments share the models
            return self._run(ex, crop, mask, frame_grid)

    @staticmethod
    def _run(ex, crop, mask, frame_grid):
        if getattr(ex, "needs_frame_features", False):
            return ex.from_frame(frame_grid, mask) if frame_grid is not None else None
        return ex.extract(crop)

    def join(self, parts: dict[str, Feature]) -> Feature | None:
        """The hybrid vector from parts that were already computed, or None if one is missing."""
        ex = self.get("hybrid")
        if any(p not in parts for p in ex.parts):
            return None
        a, b = (parts[p] for p in ex.parts)
        return Feature(ex.join(a.vector, b.vector), ex.key, a.ms + b.ms)

    def loaded(self) -> list[dict]:
        return [e.describe() for e in self._loaded.values()]
