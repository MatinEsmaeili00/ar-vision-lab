"""MOCK segmentation for tests and frontend work without a GPU. Never real AI output.

It thresholds saturated color blobs. Everything it returns is marked `source="mock"`, the API
reports `mock: true`, and both web pages then show a red MOCK banner.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..types import Detection, mask_box
from .base import SegmentationModel, SegmentationSession


class MockModel(SegmentationModel):
    name, is_mock = "mock", True

    def load(self) -> None:
        pass

    def open_session(self) -> "MockSession":
        return MockSession()

    def info(self) -> dict:
        return {"name": "MOCK (color blobs, not AI)", "mock": True}


class MockSession(SegmentationSession):
    def __init__(self):
        self.prompts: list[str] = []
        self.tracks: dict[int, tuple[float, float]] = {}
        self.next_id = 0

    def set_prompts(self, prompts):
        self.prompts = list(prompts)

    def step(self, frame):
        if not self.prompts:
            return []
        sat = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)[..., 1]
        n, labels, stats, centers = cv2.connectedComponentsWithStats((sat > 140).astype(np.uint8))
        dets, used = [], {}
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 150:
                continue
            c = tuple(centers[i])
            near = [(np.hypot(c[0] - p[0], c[1] - p[1]), t) for t, p in self.tracks.items() if t not in used]
            dist, tid = min(near, default=(1e9, -1))
            if dist > 60:
                tid, self.next_id = self.next_id, self.next_id + 1
            used[tid] = c
            m = labels == i
            dets.append(Detection(tid, self.prompts[0], 0.9, mask_box(m), m, source="mock"))
        self.tracks = used
        return dets

    def add_object_at(self, x, y, label="selected object"):
        return None
