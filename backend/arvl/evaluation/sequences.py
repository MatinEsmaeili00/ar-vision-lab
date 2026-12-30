"""Benchmark 2: the whole pipeline on video with an occlusion.

Each sequence has three parts: *before* (objects visible), *gap* (a card covers everything) and
*after*. Two kinds:

  return    the same video goes on; it kept running behind the card, so objects have moved
  replaced  another video of the same category starts: every object is new. The right answer is
            "not seen before", and giving out an old identity is a false recovery

Both also exist as *late*: the same pictures, but 10 minutes pass and the tracker has restarted, so
all track numbers are new (`later`). Then only the long-term memory can know the object. A tracker
alone scores 0 there by construction.

SAM 3 runs once per sequence and its output is stored. Every method then works on the same masks,
so differences come from the method and not from chance. Methods run through `VisionPipeline`, the
class the phone uses.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import PipelineConfig
from ..memory.store import MemoryStore
from ..pipeline import VisionPipeline
from ..segmentation.base import SegmentationModel, SegmentationSession
from ..types import Detection
from .davis import Davis, card
from .metrics import bootstrap, boundary_f, box_iou, dice, identity_scores, iou, match, shape_change
from .report import finish, new_run, save

log = logging.getLogger("arvl.sequences")
FPS = 8.0  # about what the live system reaches; DAVIS frames are treated as coming at this rate


@dataclass
class Truth:
    box: tuple
    mask: np.ndarray | None = None  # None when only a box was annotated


@dataclass
class Sequence:
    id: str
    kind: str  # return | replaced | clip
    prompts: list[str]
    n: int
    frame: Callable[[int], np.ndarray]
    truth: Callable[[int], dict[str, Truth] | None]  # None: this frame is not annotated
    gap: tuple[int, int] | None = None  # first and last covered frame
    group: str = ""
    times: list[float] | None = None
    gaps: dict[str, list[tuple[int, int]]] = field(default_factory=dict)  # per object, for clips
    output_of: str = ""  # uses the stored SAM 3 output of this sequence

    @property
    def late(self) -> bool:
        return self.kind.endswith("-late")

    def t(self, i: int) -> float:
        return self.times[i] if self.times else i / FPS


# ---------------------------------------------------------------- DAVIS
def davis_sequences(data: Davis, split: str = "val", before: int = 15, gap: int = 24, after: int = 14) -> list[Sequence]:
    import cv2

    from ..types import mask_box

    def build(name, kind, first, second, a_idx, b_idx, prompts, group):
        size = data.frame(first, 0).shape[:2]
        n = len(a_idx) + gap + len(b_idx)

        def where(i):
            if i < len(a_idx):
                return first, a_idx[i], "a"
            i -= len(a_idx) + gap
            return (second, b_idx[i], "a" if kind == "return" else "b") if i >= 0 else None

        def frame(i):
            w = where(i)
            if w is None:
                return card(size, 7)
            f = data.frame(w[0], w[1])
            return f if f.shape[:2] == size else cv2.resize(f, size[::-1], interpolation=cv2.INTER_AREA)

        def truth(i):
            w = where(i)
            if w is None:
                return {}
            labels = data.labels(w[0], w[1])
            if labels.shape != size:
                labels = cv2.resize(labels, size[::-1], interpolation=cv2.INTER_NEAREST)
            out = {}
            for num, label in data.names[w[0]].items():
                m = labels == int(num)
                if label in prompts and m.sum() >= 400:
                    out[f"{w[2]}{num}"] = Truth(mask_box(m), m)
            return out

        return Sequence(name, kind, prompts, n, frame, truth, (len(a_idx), len(a_idx) + gap - 1), group)

    out, by_category = [], defaultdict(list)
    for v in data.videos(split):
        n = data.length(v)
        step = 2 if n >= 2 * (before + after) + 8 else 1
        skip = min(gap, n // step - before - after)  # the video keeps running behind the card
        a = [i * step for i in range(before)]
        b = [i * step for i in range(before + max(skip, 0), min(before + max(skip, 0) + after, n // step))]
        names = list(dict.fromkeys(data.names[v].values()))
        if len(b) >= 4:
            out.append(build(f"return-{v}", "return", v, v, a, b, names, v))
        main = Counter(data.names[v].values()).most_common(1)[0][0]
        by_category[main].append((v, a))
    for category, videos in by_category.items():
        for (v, a), (w, b) in zip(videos, videos[1:] + videos[:1]):
            if v != w:
                out.append(build(f"replaced-{v}-{w}", "replaced", v, w, a, b[:after], [category], v))
    return out + [later(s) for s in out]


def later(seq: Sequence, seconds: float = 600.0) -> Sequence:
    """The same pictures, but the second part happens much later and after a restart of the tracker."""
    times = [seq.t(i) + (seconds if i > seq.gap[1] else 0) for i in range(seq.n)]
    return replace(seq, id=f"late-{seq.id}", kind=f"{seq.kind}-late", times=times, output_of=seq.id)


def restarted(seq: Sequence, dets: list[list[Detection]]) -> list[list[Detection]]:
    return [[replace(d, track_id=d.track_id + 100_000) for d in ds] if i > seq.gap[1] else ds for i, ds in enumerate(dets)]


# ---------------------------------------------------------------- stored SAM 3 output
class StoredModel(SegmentationModel):
    """Plays back what SAM 3 said. Looks like a normal model to the pipeline."""

    name = "sam3 (stored output)"

    def __init__(self, frames: list[list[Detection]]):
        self.frames = frames

    def load(self): ...

    def info(self):
        return {"name": self.name, "mock": False}

    def open_session(self):
        return _Playback(self.frames)


class _Playback(SegmentationSession):
    def __init__(self, frames):
        self.frames, self.i = frames, -1

    def set_prompts(self, prompts): ...

    def add_object_at(self, x, y, label):
        return None

    def step(self, frame):
        self.i += 1
        return [replace(d, contour_info={}, refined=None) for d in self.frames[self.i]]


def segment(seq: Sequence, cfg: PipelineConfig, get_sam, cache: Path) -> tuple[list[list[Detection]], float]:
    sam_key = {"prompts": seq.prompts, "n": seq.n, "gap": seq.gap, "detect": cfg.detect_threshold, "new": cfg.new_object_threshold,
               "max": cfg.max_objects, "input": get_sam.input, "v": 2}
    f = cache / f"{seq.output_of or seq.id}-{hashlib.sha256(json.dumps(sam_key).encode()).hexdigest()[:10]}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        meta, shape = json.loads(str(z["meta"])), tuple(z["shape"])
        masks = np.unpackbits(z["masks"], axis=1, count=shape[0] * shape[1]).astype(bool).reshape(-1, *shape) if len(z["masks"]) else []
        out = [[] for _ in range(seq.n)]
        for m, (i, tid, label, score, box) in zip(masks, meta["dets"]):
            out[i].append(Detection(tid, label, score, tuple(box), m))
        return out, meta["ms"]
    session = get_sam().open_session()
    session.set_thresholds(cfg.detect_threshold, cfg.new_object_threshold, cfg.max_objects)
    session.set_prompts(seq.prompts)
    out, ms = [], []
    for i in range(seq.n):
        frame = seq.frame(i)
        start = time.perf_counter()
        out.append(session.step(frame))
        ms.append((time.perf_counter() - start) * 1000)
    session.close()
    dets = [(i, d.track_id, d.label, d.score, list(d.box)) for i, ds in enumerate(out) for d in ds]
    masks = [np.packbits(d.mask.ravel()) for ds in out for d in ds]
    cache.mkdir(parents=True, exist_ok=True)
    speed = float(np.median(ms))
    np.savez_compressed(f, meta=json.dumps({"dets": dets, "ms": speed}), shape=frame.shape[:2],
                        masks=np.stack(masks) if masks else np.zeros((0, 1), np.uint8))
    return out, speed


# ---------------------------------------------------------------- methods
CONTOURS = {"kass": "Kass", "gac": "geodesic", "morph_gac": "morphological geodesic", "chan_vese": "Chan-Vese"}


def contour_methods(base: PipelineConfig) -> dict[str, tuple[str, PipelineConfig]]:
    """Only the masks differ. Used to compare the contour methods with each other."""
    out = {"sam3": methods(base)["sam3"]}
    for k, title in CONTOURS.items():
        c = out["sam3"][1].model_copy(deep=True)
        c.contour.method = k
        out[f"sam3+{k}"] = (f"SAM 3 + {title}", c)
    return out


def methods(base: PipelineConfig) -> dict[str, tuple[str, PipelineConfig]]:
    def make(feature=None, contour="none"):
        c = base.model_copy(deep=True)
        c.contour.method = contour
        c.recovery.enabled = feature is not None
        c.features.compare = []
        if isinstance(feature, str):
            c.features.primary = feature
        elif feature:
            c.features.primary, c.features.combine = "combined", list(feature)
        return c

    edge = base.contour.method if base.contour.method != "none" else "morph_gac"
    best = base.features.combine
    return {
        "sam3": ("SAM 3 alone", make()),
        "sam3+contour": (f"SAM 3 + active contour ({CONTOURS[edge]})", make(contour=edge)),
        "color_hist": ("+ color histogram memory", make("color_hist")),
        "clip": ("+ CLIP memory", make("clip")),
        "dinov2": ("+ DINOv2 memory", make("dinov2")),
        "diffusion": ("+ diffusion memory", make("diffusion")),
        "diffusion+dinov2": ("+ diffusion + DINOv2 memory", make(["diffusion", "dinov2"])),
        "combined": ("+ combined memory (" + ", ".join({"color_hist": "color", "clip": "CLIP", "dinov2": "DINOv2", "sam3": "SAM 3"}.get(b, b) for b in best) + ")", make(best)),
        "combined+contour": ("+ combined memory + active contour", make(best, edge)),
    }


def play(seq: Sequence, dets, cfg: PipelineConfig, hub, plain: bool) -> tuple[list[dict], list[dict]]:
    """Run one method. `plain`: identity is simply SAM 3's own track number."""
    store = MemoryStore(":memory:")
    cfg = cfg.model_copy(deep=True)
    cfg.prompts = seq.prompts
    pipe = VisionPipeline(StoredModel(dets), hub, store, cfg)
    if plain:
        pipe.identity.update = lambda frame, ds, t, grid=None: []
    frames, objects, timing = [], [], []
    previous: dict[str, tuple] = {}
    for i in range(seq.n):
        out = pipe.process(seq.frame(i), seq.t(i))
        timing.append(out["timing"])
        truth = seq.truth(i)
        if truth is None:
            continue
        ids = {d.track_id: d.track_id for d in out["dets"]} if plain else {o["track_id"]: o["id"] for o in out["objects"] if o["observed"]}
        names = list(truth)
        found: dict[str, Detection] = {}
        if names and out["dets"]:
            table = np.array([[iou(truth[o].mask, d.mask) if truth[o].mask is not None else box_iou(truth[o].box, d.box) for d in out["dets"]] for o in names])
            found = {names[a]: out["dets"][b] for a, b in match(table)}
        frames.append({"i": i, "t": seq.t(i), "ids": {o: ids.get(found[o].track_id) if o in found else None for o in names}, "seen": list(found)})
        for o in names:
            g, d = truth[o].mask, found.get(o)
            if g is None:
                continue
            p = (d.refined if d.refined is not None else d.mask) if d else np.zeros_like(g)
            row = {"sequence": seq.id, "frame": i, "object": o, "found": d is not None, "iou": iou(p, g), "dice": dice(p, g), "boundary_f": boundary_f(p, g)}
            if o in previous and previous[o][0] == i - 1 and d is not None and previous[o][2] is not None:
                row["jitter"] = shape_change(previous[o][2], p) - shape_change(previous[o][1], g)
            previous[o] = (i, g, p if d else None)
            objects.append(row)
    pipe.close()
    store.close()
    return frames, objects, timing


def recovery(seq: Sequence, frames: list[dict]) -> list[dict]:
    """What happened to the identity of each object across each gap."""
    out = []
    objects = {o for f in frames for o in f["ids"]}
    gaps = {o: [seq.gap] for o in objects} if seq.gap else seq.gaps
    before_ids = lambda end: {o: _settled([f["ids"].get(o) for f in frames if f["i"] < end]) for o in objects}
    for o, spans in gaps.items():
        for start, end in spans:
            before = before_ids(start)
            later = [f for f in frames if f["i"] > end and o in f["ids"]]
            stop = min((s for s, _ in spans if s > end), default=None)
            later = [f for f in later if stop is None or f["i"] < stop]
            seen = [f for f in later if o in f["seen"]]
            if len(seen) < (3 if seq.kind != "clip" else 1):
                continue  # the segmenter never found it again: not a question of identity
            after = _settled([f["ids"][o] for f in seen])
            row = {"sequence": seq.id, "group": seq.group, "kind": seq.kind, "object": o, "before": before.get(o), "after": after, "gap_s": seq.t(end + 1) - seq.t(start)}
            old = {v for v in before.values() if v is not None}
            if seq.kind.startswith("replaced"):
                row["outcome"] = "false_recovery" if after in old else "undecided" if after is None else "new_identity"
            elif before.get(o) is None:
                row["outcome"] = "never_remembered"  # counts as not kept: same cases for every method
            else:
                row["outcome"] = "recovered" if after == before[o] else "wrong_identity" if after in old else "undecided" if after is None else "new_identity"
                if row["outcome"] == "recovered":
                    first = next(f for f in seen if f["ids"][o] == before[o])
                    row["delay_s"] = round(first["t"] - seen[0]["t"], 3)
            out.append(row)
    return out


def _settled(ids: list, last: int = 5):
    ids = ids[-last:]
    if not ids:
        return None
    value, n = Counter(ids).most_common(1)[0]
    return value if n * 2 > len(ids) or len(set(ids)) == 1 else ids[-1]


# ---------------------------------------------------------------- summary
def summarise(rec: list[dict], objects: list[dict], ids: dict[str, dict], timing: list[dict], group_of: dict[str, str]) -> dict:
    def rate(rows, test):
        groups = defaultdict(list)
        for r in rows:
            groups[r["group"]].append(float(test(r)))
        if not groups:
            return None
        mean, lo, hi = bootstrap(groups)
        return {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(rows)}

    def mean_of(key, rows):
        groups = defaultdict(list)
        for r in rows:
            if r.get(key) is not None and not np.isnan(r[key]):
                groups[group_of[r["sequence"]]].append(r[key])
        if not groups:
            return None
        mean, lo, hi = bootstrap(groups)
        return {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": sum(map(len, groups.values()))}

    back, new = [r for r in rec if r["kind"] in ("return", "clip")], [r for r in rec if r["kind"] == "replaced"]
    back_late, new_late = ([r for r in rec if r["kind"] == k] for k in ("return-late", "replaced-late"))
    delays = [r["delay_s"] for r in back if "delay_s" in r]
    found = [r for r in objects if r["found"]]
    used = [i for s, i in ids.items() if group_of[s] is not None and i["idf1"] is not None]
    med = lambda key: round(float(np.median([t.get(key, 0) or 0 for t in timing])), 1) if timing else None
    busy = [sum(t["features"].values()) for t in timing if t.get("features")]
    return {
        "recovered": rate(back, lambda r: r["outcome"] == "recovered"),
        "wrong_identity": rate(back, lambda r: r["outcome"] == "wrong_identity"),
        "undecided": rate(back, lambda r: r["outcome"] == "undecided"),
        "new_identity": rate(back, lambda r: r["outcome"] in ("new_identity", "never_remembered")),
        "false_recovery_of_new_objects": rate(new, lambda r: r["outcome"] == "false_recovery"),
        "recovered_late": rate(back_late, lambda r: r["outcome"] == "recovered"),
        "wrong_identity_late": rate(back_late, lambda r: r["outcome"] == "wrong_identity"),
        "undecided_late": rate(back_late, lambda r: r["outcome"] == "undecided"),
        "false_recovery_late": rate(new_late, lambda r: r["outcome"] == "false_recovery"),
        "recovery_delay_s": round(float(np.median(delays)), 3) if delays else None,
        "idf1": round(float(np.mean([i["idf1"] for i in used])), 4) if used else None,
        "id_switches": sum(i["id_switches"] for i in used),
        # IDF1 counts a frame without a decided identity as a miss; this says how many have one.
        "frames_with_identity": round(float(np.mean([i["found"] for i in used])), 4) if used else None,
        "iou": mean_of("iou", found), "dice": mean_of("dice", found), "boundary_f": mean_of("boundary_f", found), "jitter": mean_of("jitter", found),
        "ms_identity_median": med("identity"), "ms_contour_median": med("contour"),
        "ms_features_when_used": round(float(np.median(busy)), 1) if busy else None,
    }


def run(sequences: list[Sequence], hub, base: PipelineConfig, get_sam, folder: Path, manifest: dict, cache: Path,
        chosen: list[str] | None = None, progress: Callable[[float, str], None] = lambda *_: None) -> dict:
    todo = contour_methods(base) if chosen == ["contours"] else {k: v for k, v in methods(base).items() if not chosen or k in chosen}
    stored, sam_ms = {}, []
    for n, seq in enumerate(sequences):
        progress(0.6 * n / len(sequences), f"SAM 3: {seq.id}")
        stored[seq.id], ms = segment(seq, base, get_sam, cache)
        if seq.late:
            stored[seq.id] = restarted(seq, stored[seq.id])
        sam_ms.append(ms)
    group_of = {s.id: s.group or s.id for s in sequences}
    result, tables = {"sam3_ms_median": round(float(np.median(sam_ms)), 1), "sequences": len(sequences), "methods": {}}, {"recovery": [], "objects": [], "summary": []}
    for k, (name, (title, cfg)) in enumerate(todo.items()):
        rec, objects, ids, timing = [], [], {}, []
        for n, seq in enumerate(sequences):
            progress(0.6 + 0.4 * (k + n / len(sequences)) / len(todo), f"{title}: {seq.id}")
            frames, rows, tm = play(seq, stored[seq.id], cfg, hub, plain=name.startswith("sam3"))
            rec += recovery(seq, frames)
            timing += tm
            if seq.late:
                continue  # same masks as the other half: only the identity is a new question
            objects += rows
            if seq.kind != "replaced":
                ids[seq.id] = identity_scores([f["ids"] for f in frames])
        s = summarise(rec, objects, ids, timing, group_of)
        result["methods"][name] = {"title": title, **s}
        tables["recovery"] += [{"method": name, **r} for r in rec]
        tables["objects"] += [{"method": name, **{a: round(b, 4) if isinstance(b, float) else b for a, b in r.items()}} for r in objects]
        tables["summary"].append({"method": name, **{a: b["mean"] if isinstance(b, dict) else b for a, b in s.items()}})
        log.info("%-15s %s", name, {a: b for a, b in tables["summary"][-1].items() if a != "method"})
        save(folder / "result.json", result)
    finish(folder, manifest, result, tables)
    return result


def run_davis(data: Davis, hub, cfg: PipelineConfig, load_sam, out: Path, chosen, limit: int, split: str = "val", name: str = "", late: bool = True) -> Path:
    seqs = davis_sequences(data, split)
    if limit:
        seqs = [s for s in seqs if s.kind == "return"][:limit] + [s for s in seqs if s.kind == "replaced"][:limit]
        seqs += [later(s) for s in seqs]
    if chosen == ["contours"] or not late:
        seqs = [s for s in seqs if not s.late]
    get_sam = LazySam(load_sam)
    folder, manifest = new_run(out, name or ("contours" if chosen == ["contours"] else "sequences") + ("-quick" if limit else ""), "Refining SAM 3 masks: active contours" if chosen == ["contours"] else "Identity after an occlusion: full pipeline", cfg.model_dump(),
                               dataset=f"DAVIS 2017 {split} 480p with inserted occlusion", sequences=[s.id for s in seqs], frames_per_second=FPS, seeds={"card": 7, "bootstrap": 0})
    run(seqs, hub, cfg, get_sam, folder, manifest, data.root.parent / "sam3-output", chosen, lambda p, m: log.info("%3.0f%% %s", p * 100, m) if "SAM 3:" in m else None)
    return folder


class LazySam:
    """Loads SAM 3 only when a sequence is not stored yet."""

    def __init__(self, load, input_size: int | None = None):
        from ..config import get_settings

        self.load, self.model, self.input = load, None, input_size or get_settings().sam3_input

    def __call__(self):
        self.model = self.model or self.load()
        return self.model
