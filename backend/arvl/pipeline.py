"""One frame in, one result out. The live view, video replay and experiments all use this class,
so what is measured is exactly what runs on the phone.
"""
from __future__ import annotations

import itertools
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .config import PipelineConfig
from .contours.refine import refine
from .features.registry import FeatureHub
from .memory.store import MemoryStore
from .reidentification.identity import IdentityManager
from .segmentation.base import SegmentationModel
from .tracking.motion import FlowPropagator
from .types import Detection, mask_box

_CPU = ThreadPoolExecutor(4, thread_name_prefix="contour")


class VisionPipeline:
    def __init__(self, model: SegmentationModel, hub: FeatureHub, store: MemoryStore,
                 cfg: PipelineConfig, session: str = "", namespace: set[str] | None = None):
        self.cfg, self.hub, self.store = cfg, hub, store
        self.seg = model.open_session()
        self.identity = IdentityManager(cfg, hub, store, session, namespace)
        self.flow = FlowPropagator()
        self.last: list[Detection] = []
        self.last_contours: dict[int, np.ndarray] = {}
        self.n = 0
        self.frame: np.ndarray | None = None
        self.t = 0.0
        self.restart_at = 0
        self.colors: dict[str, int] = {}
        self._next_color = itertools.count()
        self._apply(cfg)

    def _apply(self, cfg: PipelineConfig) -> None:
        self.seg.set_thresholds(cfg.detect_threshold, cfg.new_object_threshold, cfg.max_objects)
        self.seg.set_prompts(cfg.prompts)

    def configure(self, cfg: PipelineConfig, t: float) -> None:
        words_changed = cfg.prompts != self.cfg.prompts
        self.cfg = self.identity.cfg = cfg
        self._apply(cfg)
        if words_changed:
            self.identity.new_tracker_state(t)
            self.last, self.n = [], 0

    # ---- per frame ---------------------------------------------------------
    def process(self, frame: np.ndarray, t: float) -> dict:
        cfg, timing = self.cfg, {}
        start = clock = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            timing[name] = round((now - clock) * 1000, 1)
            clock = now

        if self.frame is not None and self.frame.shape != frame.shape:  # phone rotated
            self.identity.new_tracker_state(t)
            self.last, self.last_contours, self.n = [], {}, 0
        self.frame, self.t = frame, t

        flow = None
        if cfg.sam_every_n > 1 or cfg.contour.temporal:
            flow = self.flow.update(frame)
            lap("flow")
        use_sam = self.n % cfg.sam_every_n == 0 or flow is None
        self.n += 1
        if use_sam:
            dets = self.seg.step(frame)
            lap("segmentation")
        else:
            dets = []
            for d in self.last:
                m = FlowPropagator.warp(d.mask, flow)
                if m.sum() >= 25:
                    dets.append(Detection(d.track_id, d.label, d.score, mask_box(m), m, source="flow"))
        self.last = dets

        if cfg.contour.method != "none" and dets:
            self._refine(frame, dets, flow)
            lap("contour")

        grid = self.seg.frame_features() if use_sam else None
        objects = self.identity.update(frame, dets, t, grid)
        lap("identity")
        timing["total"] = round((time.perf_counter() - start) * 1000, 1)
        timing["features"] = {k: round(v, 1) for k, v in self.identity.timing.items()}
        ids = {o["track_id"]: o["id"] for o in objects if o["track_id"] is not None}
        colors = {d.track_id: self._color(ids.get(d.track_id), d.track_id) for d in dets}
        colors.update({o["id"]: self._color(o["id"]) for o in objects if o["id"]})
        return {"dets": dets, "objects": objects, "timing": timing, "source": "sam3" if use_sam else "flow", "colors": colors}

    def _color(self, oid: str | None, track_id: int | None = None) -> int:
        """Number of the overlay color. Given here, so that phone and dashboard show the same one."""
        track = f"t{track_id}"
        if oid and oid not in self.colors and track in self.colors:  # just got its identity: keep the color
            self.colors[oid] = self.colors.pop(track)
        key = oid or track
        if key not in self.colors:
            self.colors[key] = next(self._next_color)
        return self.colors[key]

    def _refine(self, frame, dets, flow) -> None:
        def one(d: Detection):
            others = None
            if len(dets) > 1:
                others = np.any([o.mask for o in dets if o is not d], axis=0)
            init = None
            if self.cfg.contour.temporal and flow is not None:
                prev = self.last_contours.get(d.track_id)
                if prev is not None and prev.shape == d.mask.shape:
                    init = FlowPropagator.warp(prev, flow)
            return refine(frame, d.mask, self.cfg.contour, others, init)

        for d, (mask, info) in zip(dets, _CPU.map(one, dets)):
            d.refined, d.contour_info = mask, info
        self.last_contours = {d.track_id: d.refined for d in dets}

    # ---- user actions ------------------------------------------------------
    def hit(self, x: float, y: float) -> Detection | None:
        """Smallest object under this pixel."""
        under = [d for d in self.last if d.mask[int(y), int(x)]]
        return min(under, key=lambda d: d.area, default=None)

    def tap(self, x: float, y: float) -> dict:
        """Tap on a known object: remember it. Tap anywhere else: start tracking what is there."""
        if self.frame is None:
            return {"ok": False, "why": "no frame yet"}
        h, w = self.frame.shape[:2]
        px, py = min(max(x, 0), 0.9999) * w, min(max(y, 0), 0.9999) * h
        d = self.hit(px, py)
        if d is not None:
            oid = self.identity.remember(d, self.frame, self.t, self.seg.frame_features())
            return {"ok": True, "action": "remembered", "id": oid, "track_id": d.track_id}
        tid = self.seg.add_object_at(px, py, "selected object")
        return {"ok": tid is not None, "action": "tracking", "track_id": tid}

    def close(self) -> None:
        self.seg.close()


def polygons(mask: np.ndarray, tolerance: float = 0.8) -> list[list[int]]:
    """Outlines as flat [x, y, x, y, ...] lists in 1/10000 of the frame. Much smaller than an
    image, sharp at any screen size, and holes survive (draw with the even-odd rule)."""
    h, w = mask.shape
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in contours:
        if cv2.contourArea(c) < 12:
            continue
        c = cv2.approxPolyDP(c, tolerance, True)[:, 0].astype(float)
        if len(c) >= 3:
            c = (c + 0.5) / (w, h) * 10000
            out.append(np.round(c).astype(int).ravel().tolist())
    return out


def to_json(result: dict, shape: tuple[int, int], names: dict | None = None) -> dict:
    """The message both the phone and the dashboard draw."""
    h, w = shape
    objs = {o["track_id"]: o for o in result["objects"] if o["track_id"] is not None}
    items, colors = [], result.get("colors", {})
    for d in result["dets"]:
        info = objs.get(d.track_id, {})
        items.append({
            "track_id": d.track_id, "color": colors.get(d.track_id, 0), "label": d.label, "score": round(d.score, 3), "source": d.source,
            "box": [round(d.box[0] / w, 4), round(d.box[1] / h, 4), round(d.box[2] / w, 4), round(d.box[3] / h, 4)],
            "mask": polygons(d.mask),
            "refined": polygons(d.refined) if d.refined is not None and d.contour_info.get("changed") else None,
            "contour": d.contour_info or None, **{k: v for k, v in info.items() if k != "track_id"},
        })
    hidden = []
    for o in result["objects"]:
        if o["observed"]:
            continue
        box = o.get("predicted_box")
        hidden.append({**o, "color": colors.get(o["id"], 0), "predicted_box": [round(box[0] / w, 4), round(box[1] / h, 4), round(box[2] / w, 4), round(box[3] / h, 4)] if box else None})
    return {"objects": items, "hidden": hidden, "timing": result["timing"], "source": result["source"], "size": [w, h]}
