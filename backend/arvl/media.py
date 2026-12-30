"""Recordings and uploads: the dataset side of the lab.

One folder per clip, readable without this program:

    <id>/meta.json          name, source, prompts, model and pipeline settings
    <id>/frames/000000.jpg  the exact JPEG bytes that were received or extracted
    <id>/frames.jsonl       one line per frame: index, capture time
    <id>/results.jsonl      what the model said live (recordings only)
    <id>/annotations.json   ground truth made by hand

Frames are stored as separate images so every method later gets bit-identical input.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import cv2

EMPTY = {"objects": [], "intervals": [], "boxes": {}}
STATES = {"visible", "partial", "occluded", "out_of_view"}
_ID = re.compile(r"^[a-z0-9-]{6,60}$")


class Recorder:
    def __init__(self, folder: Path, meta: dict):
        self.folder, self.meta, self.n = folder, meta, 0
        (folder / "frames").mkdir(parents=True)
        self._frames = open(folder / "frames.jsonl", "w")
        self._results = open(folder / "results.jsonl", "w")
        self._index: dict[int, int] = {}
        self.stopped = False

    def frame(self, frame_id: int, ts: float, jpeg: bytes) -> None:
        if self.stopped:
            return
        (self.folder / "frames" / f"{self.n:06d}.jpg").write_bytes(jpeg)
        self._frames.write(json.dumps({"i": self.n, "frame_id": frame_id, "t": round(ts / 1000, 4)}) + "\n")
        self._index[frame_id] = self.n
        self.n += 1

    def result(self, msg: dict) -> None:
        if not self.stopped and msg["frame_id"] in self._index:
            self._results.write(json.dumps({**msg, "i": self._index.pop(msg["frame_id"])}) + "\n")

    def stop(self) -> dict:
        self.stopped = True
        self._frames.close()
        self._results.close()
        self.meta.update(frames=self.n, seconds=round(time.time() - self.meta["created"], 1))
        (self.folder / "meta.json").write_text(json.dumps(self.meta, indent=1))
        return self.meta


class MediaLibrary:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def path(self, mid: str) -> Path:
        if not _ID.match(mid) or not (self.root / mid / "meta.json").exists():
            raise KeyError(mid)
        return self.root / mid

    def list(self) -> list[dict]:
        out = []
        for f in self.root.glob("*/meta.json"):
            meta = json.loads(f.read_text())
            meta["annotated"] = (f.parent / "annotations.json").exists()
            out.append(meta)
        return sorted(out, key=lambda m: -m["created"])

    def get(self, mid: str) -> dict:
        return json.loads((self.path(mid) / "meta.json").read_text())

    def frame(self, mid: str, i: int) -> Path:
        return self.path(mid) / "frames" / f"{int(i):06d}.jpg"

    def times(self, mid: str) -> list[float]:
        lines = (self.path(mid) / "frames.jsonl").read_text().splitlines()
        return [json.loads(x)["t"] for x in lines]

    def delete(self, mid: str) -> None:
        shutil.rmtree(self.path(mid))

    # ---- annotations -------------------------------------------------------
    def annotations(self, mid: str) -> dict:
        f = self.path(mid) / "annotations.json"
        return json.loads(f.read_text()) if f.exists() else dict(EMPTY)

    def annotate(self, mid: str, data: dict) -> dict:
        n = self.get(mid)["frames"]
        objects = [{"id": str(o["id"])[:20], "label": str(o["label"])[:60], "name": str(o.get("name", ""))[:60]}
                   for o in data.get("objects", [])][:100]
        ids = {o["id"] for o in objects}
        intervals = []
        for v in data.get("intervals", [])[:2000]:
            a, b = int(v["from"]), int(v["to"])
            if v["object"] not in ids or v["state"] not in STATES or not 0 <= a <= b < n:
                raise ValueError(f"bad interval {v}")
            intervals.append({"object": v["object"], "state": v["state"], "from": a, "to": b})
        boxes = {}
        for i, per in data.get("boxes", {}).items():
            if 0 <= int(i) < n:
                boxes[str(int(i))] = {o: [min(max(float(x), 0), 1) for x in b] for o, b in per.items() if o in ids and len(b) == 4}
        clean = {"objects": objects, "intervals": intervals, "boxes": boxes}
        (self.path(mid) / "annotations.json").write_text(json.dumps(clean, indent=1))
        return clean

    # ---- new clips ---------------------------------------------------------
    @staticmethod
    def new_id(name: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:30] or "clip"
        return f"{slug}-{uuid.uuid4().hex[:6]}"

    def record(self, name: str, **meta) -> Recorder:
        mid = self.new_id(name)
        return Recorder(self.root / mid, {"id": mid, "name": name, "created": time.time(), **meta})

    def add_file(self, src: Path, name: str, max_fps: float = 15.0, max_side: int = 1280, max_frames: int = 3000) -> dict:
        """Take an uploaded image or video apart into frames. The content decides, not the name."""
        img = cv2.imread(str(src))
        folder = Path(tempfile.mkdtemp(dir=self.root, prefix=".new-"))
        try:
            (folder / "frames").mkdir()
            n = 0
            with open(folder / "frames.jsonl", "w") as log:
                def put(frame, t):
                    nonlocal n
                    k = max_side / max(frame.shape[:2])
                    if k < 1:
                        frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(folder / "frames" / f"{n:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    log.write(json.dumps({"i": n, "t": round(t, 4)}) + "\n")
                    n += 1

                if img is not None:
                    put(img, 0.0)
                    kind = "image"
                else:
                    kind, cap = "video", cv2.VideoCapture(str(src))
                    if not cap.isOpened():
                        raise ValueError("This file is neither an image nor a video OpenCV can read.")
                    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    i, due = 0, 0.0
                    while n < max_frames:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        t = i / fps
                        if t + 1e-6 >= due:
                            put(frame, t)
                            due += 1 / min(max_fps, fps)
                        i += 1
                    cap.release()
            if n == 0:
                raise ValueError("No frames found in this file.")
            mid = self.new_id(name)
            meta = {"id": mid, "name": name[:80], "created": time.time(), "source": "upload", "kind": kind, "frames": n}
            (folder / "meta.json").write_text(json.dumps(meta, indent=1))
            folder.rename(self.root / mid)
            return meta
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
