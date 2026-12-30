"""Benchmark 1: which feature recognises an object again?

No tracker is involved. Masks are ground truth, so only the features are compared.

  references  3 views from the first 40% of the video
  queries     3 views from the last 40%, each with 0, 30 and 60% of the object covered
  choices     all annotated objects of the same category in the split (other videos and,
              where they exist, look-alikes in the same video)

Two questions: is the right object ranked first, and can a threshold tell "seen before" from
"never seen"? For the second one each query is also scored with its own object removed.
The threshold is chosen on the train videos and then tested on the val videos.
"""
from __future__ import annotations

import logging
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..config import FeatureConfig
from ..features.base import make_crop, normalise, pool_dense
from ..features.registry import FeatureHub
from ..types import mask_box
from .davis import Davis, cover
from .metrics import auroc, bootstrap

log = logging.getLogger("arvl.reid")
LEVELS = (0.0, 0.3, 0.6)
MIN_AREA = 900


def views(data: Davis, video: str, cfg: FeatureConfig, keep_frames: bool, count: int = 3, levels=LEVELS) -> list[dict]:
    n = data.length(video)
    early = np.linspace(0, 0.4 * (n - 1), count).round().astype(int)
    late = np.linspace(0.6 * (n - 1), n - 1, count).round().astype(int)
    out = []
    for role, frames in (("ref", early), ("query", late)):
        for i in frames:
            frame, labels = data.frame(video, i), data.labels(video, i)
            for num, name in data.names[video].items():
                mask = labels == int(num)
                if mask.sum() < MIN_AREA:
                    continue
                for level in (0.0,) if role == "ref" else levels:
                    seed = int(i) * 1009 + int(num) * 7 + len(video)
                    f, m = cover(frame, mask, level, seed)
                    crop = make_crop(f, m, mask_box(m), cfg)
                    if crop is not None:
                        out.append({"object": f"{video}/{num}", "video": video, "category": name, "role": role,
                                    "frame": int(i), "level": level, "crop": crop,
                                    "frame_image": f if keep_frames else None, "frame_mask": m if keep_frames else None})
    return out


def collect(data: Davis, split: str, names: list[str], hub: FeatureHub, sam=None) -> tuple[list[dict], dict[str, np.ndarray], dict]:
    """All views of a split and one matrix of vectors per extractor."""
    with ThreadPoolExecutor(8) as pool:
        items = [v for part in pool.map(lambda x: views(data, x, hub.cfg, sam is not None), data.videos(split)) for v in part]
    vectors, speed = {}, {}
    for name in names:
        start = time.perf_counter()
        if name == "sam3":
            vectors[name] = _sam_vectors(items, sam)
        elif name == "hybrid" and {"diffusion", "dinov2"} <= set(vectors):
            join = hub.get("hybrid").join
            vectors[name] = np.stack([join(a, b) for a, b in zip(vectors["diffusion"], vectors["dinov2"])])
        else:
            vectors[name] = np.stack(hub.get(name).extract_many([v["crop"] for v in items]))
        speed[name] = round((time.perf_counter() - start) * 1000 / len(items), 2)
        log.info("%s %s: %d views, %.1f ms each", split, name, len(items), speed[name])
    for v in items:
        v.pop("crop"), v.pop("frame_image"), v.pop("frame_mask")
    return items, vectors, speed


def _sam_vectors(items, sam) -> np.ndarray:
    """SAM 3 sees the whole picture; the vector is the mean of its backbone grid under the mask."""
    import torch

    size, out = sam.image_size, []
    with torch.inference_mode():
        last, grid = None, None
        for v in items:
            if v["frame_image"] is not last:
                last = v["frame_image"]
                px = sam.processor(images=last, device=sam.device, return_tensors="pt", size={"height": size, "width": size}).pixel_values
                tokens = sam.model.detector_model.vision_encoder.backbone(px.to(sam.dtype)).last_hidden_state
                side = int(tokens.shape[1] ** 0.5)
                grid = tokens[0].permute(1, 0).reshape(-1, side, side)
            out.append(normalise(pool_dense(grid, v["frame_mask"]).cpu().numpy()))
    return np.stack(out)


def scores(items: list[dict], X: np.ndarray) -> list[dict]:
    """Per query: similarity to its own object and to every other object of the category."""
    refs = defaultdict(list)
    for k, v in enumerate(items):
        if v["role"] == "ref":
            refs[v["category"], v["object"]].append(k)
    out = []
    for k, v in enumerate(items):
        own = (v["category"], v["object"])
        if v["role"] != "query" or own not in refs:
            continue
        others = {o: float((X[r] @ X[k]).max()) for (c, o), r in refs.items() if c == v["category"] and o != v["object"]}
        if not others:
            continue
        out.append({"video": v["video"], "object": v["object"], "category": v["category"], "level": v["level"],
                    "own": float((X[refs[own]] @ X[k]).max()), "others": others})
    return out


def summarise(rows: list[dict], threshold: float | None) -> dict:
    def rate(rows, test):
        groups = defaultdict(list)
        for r in rows:
            groups[r["video"]].append(float(test(r)))
        mean, lo, hi = bootstrap(groups)
        return {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(rows)}

    def rank(r):
        return 1 + sum(s >= r["own"] for s in r["others"].values())

    def twins(r):
        return [s for o, s in r["others"].items() if o.split("/")[0] == r["video"]]

    same = [r for r in rows if twins(r)]
    out = {
        "top1": rate(rows, lambda r: rank(r) == 1), "top5": rate(rows, lambda r: rank(r) <= 5),
        "top1_same_video": rate(same, lambda r: r["own"] > max(twins(r))) if same else None,
        "auroc_known_unknown": round(auroc([r["own"] for r in rows], [max(r["others"].values()) for r in rows]), 4),
    }
    if threshold is not None:
        out["accepted_when_known"] = rate(rows, lambda r: r["own"] >= threshold)
        out["rejected_when_unknown"] = rate(rows, lambda r: max(r["others"].values()) < threshold)
    return out


def calibrate(rows: list[dict]) -> float:
    """Threshold with the best balance of accepting known and rejecting unknown objects."""
    known, unknown = np.array([r["own"] for r in rows]), np.array([max(r["others"].values()) for r in rows])
    grid = np.unique(np.round(np.r_[known, unknown], 3))
    balance = [(known >= t).mean() + (unknown < t).mean() for t in grid]
    best = np.flatnonzero(np.array(balance) >= max(balance) - 1e-9)
    return float(grid[best[len(best) // 2]])


def run(data: Davis, hub: FeatureHub, names: list[str], sam=None) -> dict:
    train_items, train_x, _ = collect(data, "train", names, hub, sam)
    val_items, val_x, speed = collect(data, "val", names, hub, sam)
    out = {"train_videos": len({v["video"] for v in train_items}), "val_videos": len({v["video"] for v in val_items}),
           "val_queries": len(scores(val_items, val_x[names[0]])), "levels": list(LEVELS), "extractors": {}}
    if "hybrid" in names:  # how much diffusion? decided on train only
        sweep = {}
        for w in np.linspace(0, 1, 11):
            X = np.concatenate([np.sqrt(w) * train_x["diffusion"], np.sqrt(1 - w) * train_x["dinov2"]], 1)
            r = scores(train_items, X)
            s = summarise(r, None)
            sweep[round(float(w), 1)] = {"top1": s["top1"]["mean"], "auroc": s["auroc_known_unknown"]}
        best = max(sweep, key=lambda w: sweep[w]["top1"] + sweep[w]["auroc"])
        out["hybrid_weight"] = {"chosen": best, "train_sweep": sweep}
        for items, X in ((train_items, train_x), (val_items, val_x)):
            X["hybrid"] = np.concatenate([np.sqrt(best) * X["diffusion"], np.sqrt(1 - best) * X["dinov2"]], 1)
    for name in names:
        rows_train = scores(train_items, train_x[name])
        t = calibrate(rows_train)
        rows = scores(val_items, val_x[name])
        out["extractors"][name] = {
            "threshold": round(t, 3), "ms_per_view": speed[name], "dimensions": int(val_x[name].shape[1]),
            "key": hub.get(name).key,
            "val": {"all": summarise(rows, t), **{str(level): summarise([r for r in rows if r["level"] == level], t) for level in LEVELS}},
            "train": {"all": summarise(rows_train, t)},
        }
    return out
