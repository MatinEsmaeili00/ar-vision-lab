"""Run the method comparison on your own annotated clips (started from the dashboard)."""
from __future__ import annotations

import json
import re
import threading
import time
from collections import defaultdict
from pathlib import Path

import cv2

from ..config import PipelineConfig
from ..media import MediaLibrary
from .report import new_run, save
from .sequences import LazySam, Sequence, Truth, methods, run

HIDDEN = {"occluded", "out_of_view"}


def clip_sequence(media: MediaLibrary, mid: str, prompts: list[str] | None = None) -> Sequence:
    meta, notes, times = media.get(mid), media.annotations(mid), media.times(mid)
    first = cv2.imread(str(media.frame(mid, 0)))
    h, w = first.shape[:2]
    gaps = defaultdict(list)
    for v in notes["intervals"]:
        if v["state"] in HIDDEN:
            gaps[v["object"]].append((v["from"], v["to"]))

    def frame(i):
        f = cv2.imread(str(media.frame(mid, i)))
        if f.shape[:2] != (h, w):
            f = cv2.resize(f, (w, h))
        return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)

    def truth(i):
        boxes = notes["boxes"].get(str(i))
        if not boxes:
            return None  # nobody looked at this frame: it is not used for any metric
        return {o: Truth((b[0] * w, b[1] * h, b[2] * w, b[3] * h)) for o, b in boxes.items()}

    words = prompts or meta.get("prompts") or list(dict.fromkeys(o["label"] for o in notes["objects"]))
    start = times[0] if times else 0
    return Sequence(mid, "clip", words, meta["frames"], frame, truth, None, mid, [t - start for t in times], {o: sorted(g) for o, g in gaps.items()})


class ExperimentRunner:
    """One experiment at a time, in its own thread. Live sessions keep working, only slower."""

    def __init__(self, media: MediaLibrary, hub, model, roots: list[Path], out: Path):
        self.media, self.hub, self.model, self.roots, self.out = media, hub, model, roots, out
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.now: dict | None = None
        for f in self.out.glob("*/manifest.json"):  # left over from a restart
            m = json.loads(f.read_text())
            if m.get("status") == "running":
                save(f, {**m, "status": "stopped", "error": "The server was restarted."})

    def list(self) -> list[dict]:
        out = []
        for root in self.roots:
            for f in root.glob("*/manifest.json"):
                m = json.loads(f.read_text())
                if m.get("status") == "running" and root == self.out and (self.now or {}).get("id") != m["id"]:
                    m["status"] = "stopped"  # the server was restarted while it ran
                out.append({k: m.get(k) for k in ("id", "kind", "title", "created", "status", "dataset", "seconds", "error")})
        return sorted(out, key=lambda m: -(m["created"] or 0))

    def folder(self, rid: str) -> Path:
        for root in self.roots:
            if re.fullmatch(r"\w[\w-]*(\.\w[\w-]*)*", rid) and (root / rid / "manifest.json").exists():
                return root / rid
        raise KeyError(rid)

    def get(self, rid: str) -> dict:
        f = self.folder(rid)
        result = f / "result.json"
        return {"manifest": json.loads((f / "manifest.json").read_text()), "result": json.loads(result.read_text()) if result.exists() else None,
                "files": sorted(p.name for p in f.iterdir() if p.suffix in (".csv", ".json", ".png"))}

    def start(self, clips: list[str], chosen: list[str], cfg: PipelineConfig, title: str) -> str:
        if self.model.is_mock:
            raise RuntimeError("The server runs in MOCK mode. An experiment needs the real SAM 3.")
        if not set(chosen) <= set(methods(cfg)):
            raise ValueError("Unknown method.")
        sequences = [clip_sequence(self.media, c) for c in clips]
        missing = [s.id for s in sequences if not s.prompts]
        if missing:
            raise ValueError(f"No words to look for in {missing[0]}. Add an object to it first.")
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Another experiment is running.")
        try:
            folder, manifest = new_run(self.out, "clips", title or "My clips", cfg.model_dump(), dataset=f"{len(clips)} own clip(s)",
                                       sequences=clips, annotations={c: self.media.annotations(c) for c in clips}, model=self.model.info())
        except Exception:
            self.lock.release()
            raise
        self.now = {"id": folder.name, "progress": 0.0, "step": "starting"}

        def work():
            try:
                def progress(p, step):
                    self.now = {"id": folder.name, "progress": round(p, 3), "step": step}
                run(sequences, self.hub, cfg, LazySam(lambda: self.model), folder, manifest, self.out / ".sam3-output", chosen, progress)
            except Exception as exc:  # shown in the dashboard
                import logging

                logging.getLogger("arvl.experiments").exception("experiment failed")
                manifest.update(status="failed", error=str(exc)[:300], seconds=round(time.time() - manifest["created"], 1))
                save(folder / "manifest.json", manifest)
            finally:
                self.now = None
                self.lock.release()

        threading.Thread(target=work, name="experiment", daemon=True).start()
        return folder.name
