"""Cheap motion tools that run between SAM 3 updates.

`FlowPropagator` carries masks to the next frame with dense optical flow (DIS, Kroeger et al.
2016). `BoxKalman` predicts where a hidden object should be. A prediction is always labelled as a
prediction: it is never reported as something the camera saw.
"""
from __future__ import annotations

import cv2
import numpy as np


class FlowPropagator:
    def __init__(self, width: int = 320):
        self.width = width
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.prev: np.ndarray | None = None

    def update(self, frame: np.ndarray) -> np.ndarray | None:
        """Backward flow (new frame -> previous frame) at low resolution, or None on the first frame."""
        h, w = frame.shape[:2]
        size = (self.width, max(int(h * self.width / w), 16))
        gray = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        prev, self.prev = self.prev, gray
        if prev is None or prev.shape != gray.shape:
            return None
        return self.dis.calc(gray, prev, None)

    @staticmethod
    def warp(mask: np.ndarray, flow: np.ndarray) -> np.ndarray:
        fh, fw = flow.shape[:2]
        small = cv2.resize(mask.astype(np.float32), (fw, fh), interpolation=cv2.INTER_AREA)
        gx, gy = np.meshgrid(np.arange(fw, dtype=np.float32), np.arange(fh, dtype=np.float32))
        moved = cv2.remap(small, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR)
        return cv2.resize(moved, mask.shape[::-1], interpolation=cv2.INTER_LINEAR) > 0.5


class BoxKalman:
    """Constant-velocity Kalman filter on (center x, center y, width, height), time in seconds."""

    def __init__(self, box, t: float):
        self.x = np.zeros(8)
        self.x[:4] = self._to_z(box)
        self.P = np.diag([25.0] * 4 + [400.0] * 4)
        self.t = t

    @staticmethod
    def _to_z(box):
        x0, y0, x1, y1 = box
        return np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], float)

    def _predict(self, dt: float) -> None:
        F = np.eye(8)
        F[:4, 4:] = np.eye(4) * dt
        q = 60.0
        Q = np.zeros((8, 8))
        Q[:4, :4], Q[4:, 4:] = np.eye(4) * q * dt**3 / 3, np.eye(4) * q * dt
        Q[:4, 4:] = Q[4:, :4] = np.eye(4) * q * dt**2 / 2
        self.x, self.P = F @ self.x, F @ self.P @ F.T + Q

    def update(self, box, t: float) -> None:
        dt = max(t - self.t, 1e-3)
        if dt > 1.0:  # long gap: the old speed means nothing any more
            self.__init__(box, t)
            return
        self._predict(dt)
        H = np.eye(4, 8)
        S = H @ self.P @ H.T + np.eye(4) * 9.0
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (self._to_z(box) - H @ self.x)
        self.P = (np.eye(8) - K @ H) @ self.P
        self.t = t

    def peek(self, t: float, damping_s: float = 0.7):
        """Predicted box at time t. Speed fades out, because hidden objects rarely keep moving."""
        dt = max(t - self.t, 0.0)
        eff = damping_s * (1 - np.exp(-dt / damping_s))
        cx, cy, bw, bh = self.x[:4] + np.r_[self.x[4:6] * eff, 0, 0]
        return float(cx - bw / 2), float(cy - bh / 2), float(cx + bw / 2), float(cy + bh / 2)

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[4]), float(self.x[5])
