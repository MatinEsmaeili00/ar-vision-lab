"""Interface every segmentation model implements, so SAM 3 can be swapped for a baseline."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..types import Detection


class SegmentationSession(ABC):
    """State of one video stream. Frames must arrive in order."""

    @abstractmethod
    def set_prompts(self, prompts: list[str]) -> None: ...

    @abstractmethod
    def step(self, frame: np.ndarray) -> list[Detection]:
        """Segment and track one new frame."""

    @abstractmethod
    def add_object_at(self, x: float, y: float, label: str) -> int | None:
        """Start tracking whatever is at this pixel of the last frame. Returns the track ID."""

    def forget_track(self, track_id: int) -> None:
        pass

    def set_thresholds(self, detect: float, new_object: float, max_objects: int) -> None:
        pass

    def frame_features(self):
        """Backbone features (C, h, w tensor) of the last frame, if the model exposes them."""
        return None

    def stats(self) -> dict:
        return {}

    def close(self) -> None:
        pass


class SegmentationModel(ABC):
    name: str = "base"
    is_mock: bool = False

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def open_session(self) -> SegmentationSession: ...

    @abstractmethod
    def info(self) -> dict: ...
