"""Live sessions: one camera in, any number of viewers out.

Latency rules
  * The camera never waits for the AI: frames are sent without expecting an answer.
  * Only the newest frame is kept. If a second one arrives while the GPU is busy, the older
    waiting frame is dropped and counted.
  * Every answer carries the ID and capture time of its frame, so a client can tell how old it is.
  * Viewers get the exact frame a result belongs to, so picture and mask always match.
"""
from __future__ import annotations

import asyncio
import logging
import secrets
import struct
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .config import PipelineConfig, Settings
from .features.registry import FeatureHub
from .memory.store import MemoryStore
from .pipeline import VisionPipeline, to_json
from .segmentation.base import SegmentationModel

log = logging.getLogger("arvl.live")

HEADER = struct.Struct("<4sId")  # magic, frame id, capture time in ms (the sender's own clock)
MAGIC = b"ARV1"
MAX_JPEG, MAX_SIDE = 4_000_000, 1920
GPU = ThreadPoolExecutor(1, thread_name_prefix="gpu")  # one model, one frame at a time


def pack(frame_id: int, ts: float, jpeg: bytes) -> bytes:
    return HEADER.pack(MAGIC, frame_id, ts) + jpeg


def unpack(data: bytes) -> tuple[int, float, bytes]:
    if len(data) <= HEADER.size or len(data) > MAX_JPEG or data[:4] != MAGIC:
        raise ValueError("not a frame")
    _, fid, ts = HEADER.unpack_from(data)
    return fid, ts, data[HEADER.size :]


def decode(jpeg: bytes) -> np.ndarray:
    if jpeg[:2] != b"\xff\xd8":
        raise ValueError("frames must be JPEG")
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("broken JPEG")
    if max(img.shape[:2]) > MAX_SIDE:
        k = MAX_SIDE / max(img.shape[:2])
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class Rate:
    def __init__(self, window: float = 3.0):
        self.window, self.times = window, deque()

    def tick(self) -> None:
        self.times.append(time.monotonic())

    @property
    def fps(self) -> float:
        now = time.monotonic()
        while self.times and self.times[0] < now - self.window:
            self.times.popleft()
        return round(len(self.times) / self.window, 1)


class LiveSession:
    def __init__(self, manager: "SessionManager", name: str, source: str, cfg: PipelineConfig):
        self.id = secrets.token_hex(5)
        self.m, self.name, self.source, self.cfg = manager, name, source, cfg
        self.created = self.touched = time.time()
        self.pipeline: VisionPipeline | None = None
        self.slot: tuple[int, float, bytes, float] | None = None
        self.wake = asyncio.Event()
        self.camera = None  # send(json) coroutine of the connected camera
        self.viewers: dict[object, asyncio.Queue] = {}
        self.received, self.done = Rate(), Rate()
        self.dropped = self.frames = self.failed = 0
        self.recent = deque(maxlen=60)
        self.client: dict = {}  # numbers only the phone knows: camera fps, round trip, latency
        self.recorder = None
        self.error: str | None = None
        self.task = asyncio.create_task(self._loop())

    # ---- input -------------------------------------------------------------
    def push(self, data: bytes) -> None:
        fid, ts, jpeg = unpack(data)
        self.touched = time.time()
        self.received.tick()
        if self.slot is not None:
            self.dropped += 1
        self.slot = (fid, ts, jpeg, time.perf_counter())
        if self.recorder:
            self.recorder.frame(fid, ts, jpeg)
        self.wake.set()

    async def gpu(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(GPU, fn, *args)

    # ---- processing --------------------------------------------------------
    async def _loop(self) -> None:
        while True:
            await self.wake.wait()
            self.wake.clear()
            if self.slot is None:
                continue
            (fid, ts, jpeg, arrived), self.slot = self.slot, None
            waited = (time.perf_counter() - arrived) * 1000
            try:
                msg = await self.gpu(self._work, jpeg, time.time())
                self.error = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.exception("session %s frame %s", self.id, fid)
                self.error = str(exc)[:200]
                self.failed += 1
                await self.broadcast({"type": "error", "frame_id": fid, "message": self.error})
                continue
            self.frames += 1
            self.done.tick()
            msg.update(type="result", frame_id=fid, capture_ts=ts, session=self.id, mock=self.m.model.is_mock)
            msg["timing"]["queue"] = round(waited, 1)
            msg["timing"]["server"] = round((time.perf_counter() - arrived) * 1000, 1)
            self.recent.append(msg["timing"])
            if self.recorder:
                self.recorder.result(msg)
            await self.broadcast(msg, pack(fid, ts, jpeg))

    def _work(self, jpeg: bytes, now: float) -> dict:
        t = time.perf_counter()
        frame = decode(jpeg)
        ms = (time.perf_counter() - t) * 1000
        if self.pipeline is None:
            self.pipeline = VisionPipeline(self.m.model, self.m.hub, self.m.store, self.cfg, self.id)
        out = to_json(self.pipeline.process(frame, now), frame.shape[:2])
        out["timing"]["decode"] = round(ms, 1)
        return out

    # ---- output ------------------------------------------------------------
    async def broadcast(self, msg: dict, frame: bytes | None = None) -> None:
        if self.camera:
            try:
                await self.camera(msg)
            except Exception:
                self.camera = None
        for q in self.viewers.values():
            if q.full():  # slow viewer: skip ahead, never slow the others down
                q.get_nowait()
            q.put_nowait((frame, msg))

    def stats(self) -> dict:
        def med(key):
            vals = [t[key] for t in self.recent if key in t]
            return round(float(np.median(vals)), 1) if vals else None

        features = [t["features"] for t in self.recent if t.get("features")]
        names = sorted({k for f in features for k in f})
        return {
            "id": self.id, "name": self.name, "source": self.source, "created": self.created,
            "camera_connected": self.camera is not None, "viewers": len(self.viewers),
            "frames": self.frames, "dropped": self.dropped, "queue": int(self.slot is not None),
            "received_fps": self.received.fps, "inference_fps": self.done.fps,
            "ms": {k: med(k) for k in ("decode", "queue", "flow", "segmentation", "contour", "identity", "total", "server")},
            "feature_ms": {n: round(float(np.median([f[n] for f in features if n in f])), 1) for n in names},
            "client": self.client, "recording": bool(self.recorder), "error": self.error,
            "tracker": self.pipeline.seg.stats() if self.pipeline else {}, "config": self.cfg.model_dump(),
        }

    # ---- control -----------------------------------------------------------
    async def configure(self, patch: dict) -> PipelineConfig:
        self.cfg = merge(self.cfg, patch)
        if self.pipeline:
            await self.gpu(self.pipeline.configure, self.cfg, time.time())
        await self.broadcast({"type": "config", "config": self.cfg.model_dump()})
        return self.cfg

    async def tap(self, x: float, y: float) -> dict:
        if not self.pipeline:
            return {"ok": False, "why": "no frame yet"}
        out = await self.gpu(self.pipeline.tap, float(x), float(y))
        await self.broadcast({"type": "tap", "x": x, "y": y, **out})
        return out

    async def remember(self, track_id: int, name: str | None = None) -> str | None:
        def work():
            p = self.pipeline
            d = next((d for d in p.last if d.track_id == track_id), None)
            return p.identity.remember(d, p.frame, p.t, p.seg.frame_features(), name) if d else None

        return await self.gpu(work) if self.pipeline else None

    async def close(self) -> None:
        self.task.cancel()
        if self.recorder:
            self.recorder.stop()
            self.recorder = None
        await self.broadcast({"type": "ended"})
        if self.pipeline:
            await self.gpu(self.pipeline.close)


def merge(cfg: PipelineConfig, patch: dict) -> PipelineConfig:
    """Apply a partial update and validate the whole result."""
    def deep(a: dict, b: dict) -> dict:
        return {**a, **{k: deep(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v for k, v in b.items()}}

    return PipelineConfig.model_validate(deep(cfg.model_dump(), patch))


class SessionManager:
    def __init__(self, settings: Settings, model: SegmentationModel, hub: FeatureHub, store: MemoryStore):
        self.settings, self.model, self.hub, self.store = settings, model, hub, store
        self.sessions: dict[str, LiveSession] = {}
        self.default = PipelineConfig()

    def create(self, name: str, source: str, cfg: PipelineConfig | None = None) -> LiveSession:
        if len(self.sessions) >= self.settings.max_sessions:
            idle = [s for s in self.sessions.values() if s.camera is None and time.time() - s.touched > 30]
            if not idle:
                raise RuntimeError(f"All {self.settings.max_sessions} sessions are in use. End one first.")
            asyncio.create_task(self.end(min(idle, key=lambda s: s.touched).id))
        s = LiveSession(self, name[:60], source, cfg or self.default.model_copy(deep=True))
        self.sessions[s.id] = s
        return s

    async def end(self, sid: str) -> None:
        s = self.sessions.pop(sid, None)
        if s:
            await s.close()

    async def janitor(self) -> None:
        """End sessions whose camera has been gone for 15 minutes."""
        while True:
            await asyncio.sleep(30)
            for s in list(self.sessions.values()):
                if s.camera is None and time.time() - s.touched > 900:
                    await self.end(s.id)
