"""Benchmark 1: which feature recognises an object again?

No tracker is involved. Masks are ground truth, so only the features are compared.

  references  3 views from the first 40% of the video
  queries     3 views from the last 40%, each with 0, 30 and 60% of the object covered,
              and once fully visible in another light
  choices     all annotated objects of the same category in the split (other videos and,
              where they exist, look-alikes in the same video)

Every feature is read out and compared exactly as in the live app (cells, centering, storage limit).

Two questions: is the right object ranked first, and can a threshold tell "seen before" from
"never seen"? For the second one each query is also scored with its own object removed.
Centers, thresholds and the best combination come from the train videos. Val videos only test them.
"""
from __future__ import annotations

import itertools
import logging
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..config import FeatureConfig
from ..features import calibration
from ..features.base import make_crop
from ..features.registry import FeatureHub
from ..memory.store import thin
from ..types import mask_box
from .davis import Davis, cover, relight
from .metrics import auroc, bootstrap
from .report import save

log = logging.getLogger("arvl.reid")
LEVELS = (0.0, 0.3, 0.6)
LIGHT = "light"  # fully visible, but brightness and light color have changed
MIN_AREA = 900


def views(data: Davis, video: str, cfg: FeatureConfig, keep_frames: bool, count: int = 3, levels=(*LEVELS, LIGHT)) -> list[dict]:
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
                    if level == LIGHT:
                        f, m = np.where(mask[..., None], relight(frame, seed), frame), mask
                    else:
                        f, m = cover(frame, mask, level, seed)
                    crop = make_crop(f, m, mask_box(m), cfg)
                    if crop is not None:
                        out.append({"object": f"{video}/{num}", "video": video, "category": name, "role": role,
                                    "frame": int(i), "level": level, "crop": crop,
                                    "frame_image": f if keep_frames else None, "frame_mask": m if keep_frames else None})
    return out


def collect(data: Davis, split: str, names: list[str], hub: FeatureHub, sam=None) -> tuple[list[dict], dict[str, list[np.ndarray]], dict]:
    """All views of a split, and their cells before centering, per feature."""
    with ThreadPoolExecutor(8) as pool:
        items = [v for part in pool.map(lambda x: views(data, x, hub.cfg, sam is not None, count=2), data.videos(split)) for v in part]
    cells, speed = {}, {}
    for name in names:
        ex = hub.get(name)
        start = time.perf_counter()
        cells[name] = _sam_cells(items, sam, ex) if name == "sam3" else ex.raw([v["crop"] for v in items])
        speed[name] = round((time.perf_counter() - start) * 1000 / len(items), 2)
        log.info("%s %s: %d views, %.1f ms each", split, name, len(items), speed[name])
    for v in items:
        v.pop("crop"), v.pop("frame_image"), v.pop("frame_mask")
    return items, cells, speed


def _sam_cells(items, sam, ex) -> list[np.ndarray]:
    """SAM 3 sees the whole picture; its cells are the ones that lie on the object."""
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
            out.append(ex.frame_cells(grid, v["frame_mask"]))
    return out


def similarity(items: list[dict], cells: list[np.ndarray]) -> np.ndarray:
    """Similarity of every query (row) to every stored view (column), best partner per cell."""
    refs = [k for k, v in enumerate(items) if v["role"] == "ref"]
    kept = [thin(cells[k]) for k in refs]
    bank, ends = np.concatenate(kept).T, np.cumsum([0, *map(len, kept)])[:-1]
    S = np.full((len(items),) * 2, -1.0, np.float32)
    for k, v in enumerate(items):
        if v["role"] == "query":
            S[k, refs] = np.maximum.reduceat(cells[k] @ bank, ends, axis=1).mean(0)
    return S


def scores(items: list[dict], S: np.ndarray) -> list[dict]:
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
        others = {o: float(S[k, r].max()) for (c, o), r in refs.items() if c == v["category"] and o != v["object"]}
        if not others:
            continue
        out.append({"video": v["video"], "object": v["object"], "category": v["category"], "level": v["level"],
                    "own": float(S[k, refs[own]].max()), "others": others})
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


def mix(per_feature: dict[str, list[dict]], names: tuple[str, ...], constants: dict) -> list[dict]:
    """Average the calibrated scores of several features, query by query."""
    z = lambda n, v: (v - constants[n]["threshold"]) / constants[n]["spread"]
    out = []
    for rows in zip(*(per_feature[n] for n in names)):
        out.append({**rows[0], "own": float(np.mean([z(n, r["own"]) for n, r in zip(names, rows)])),
                    "others": {o: float(np.mean([z(n, r["others"][o]) for n, r in zip(names, rows)])) for o in rows[0]["others"]}})
    return out


def quality(rows: list[dict]) -> float:
    """One number to pick a combination on the train videos: right first, and known/unknown apart,
    averaged over the conditions so that none is ignored."""
    parts = []
    for level in (*LEVELS, LIGHT):
        s = summarise([r for r in rows if r["level"] == level], None)
        parts += [s["top1"]["mean"], s["auroc_known_unknown"]]
    return float(np.nanmean(parts))


def lead_needed(rows: list[dict]) -> list[dict]:
    """What a required lead over the second best costs and buys. Same-kind objects, own one present."""
    table = []
    for lead in (0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5):
        right = bad = 0
        for r in rows:
            order = sorted([(r["own"], True), *((s, False) for s in r["others"].values())], reverse=True)
            if order[0][0] >= 0 and (len(order) < 2 or order[0][0] - order[1][0] >= lead):
                right, bad = right + order[0][1], bad + (not order[0][1])
        table.append({"lead": lead, "right": round(right / len(rows), 4), "wrong": round(bad / len(rows), 4)})
    return table


def run(data: Davis, hub: FeatureHub, names: list[str], sam, folder: Path) -> dict:
    train_items, train_raw, _ = collect(data, "train", names, hub, sam)
    refs = [k for k, v in enumerate(train_items) if v["role"] == "ref"]
    centers = {n: np.concatenate([c[k] for k in refs]).mean(0) for n, c in train_raw.items() if n != "color_hist"}
    np.savez_compressed(folder / "centers.npz", **{n: c.astype(np.float16) for n, c in centers.items()})
    calibration._centers.cache_clear(), calibration.center_version.cache_clear()
    calibration._centers = lambda: {n: c.astype(np.float16).astype(np.float32) for n, c in centers.items()}

    def rows_of(items, raw):
        return {n: scores(items, similarity(items, [hub.get(n).finish(c) for c in raw[n]])) for n in names}

    train = rows_of(train_items, train_raw)
    del train_raw
    constants = {n: {"threshold": round(calibrate(r), 4), "spread": round(float(np.std([max(x["others"].values()) for x in r])), 4)} for n, r in train.items()}

    # SAM 3 is left out of the combinations: its cells depend on everything else in the frame.
    pool = [n for n in names if n != "sam3"]
    combos = {c: mix(train, c, constants) for size in (2, 3, 4) for c in itertools.combinations(pool, size)}
    ranking = sorted(((quality(r), c) for c, r in combos.items()), reverse=True)
    chosen = ranking[0][1]
    best_with_diffusion = next((c for _, c in ranking if "diffusion" in c), None)
    combinations = {"+".join(sorted(c)): {"offset": round(calibrate(r), 4)} for c, r in combos.items()}
    log.info("best combination on train: %s", " + ".join(chosen))
    save(folder / "calibration.json", {"dataset": "DAVIS 2017 train", "features": constants, "combinations": combinations})

    val_items, val_raw, speed = collect(data, "val", names, hub, sam)
    val = rows_of(val_items, val_raw)
    out = {"train_videos": len(data.videos("train")), "val_videos": len(data.videos("val")), "val_queries": len(val[names[0]]), "levels": [*LEVELS, LIGHT],
           "chosen": list(chosen), "ranking_on_train": [{"features": list(c), "quality": round(q, 4)} for q, c in ranking[:12]],
           "single_on_train": {n: round(quality(r), 4) for n, r in train.items()}, "extractors": {}}

    def entry(rows, threshold, **more):
        return {**more, "threshold": round(threshold, 3), "val": {"all": summarise(rows, threshold), **{
            str(level): summarise([r for r in rows if r["level"] == level], threshold) for level in (*LEVELS, LIGHT)}}}

    for n in names:
        out["extractors"][n] = entry(val[n], constants[n]["threshold"], ms_per_view=speed[n], dimensions=int(val_raw[n][0].shape[1]), key=hub.get(n).key)
    ranked = {n: val[n] for n in names}
    shown = {"combined": chosen, "combined with diffusion": best_with_diffusion, "diffusion+dinov2": ("diffusion", "dinov2")}
    for title, c in shown.items():
        if c and all(n in names for n in c):
            offset = combinations["+".join(sorted(c))]["offset"]
            rows = ranked[title] = mix(val, c, constants)
            out["extractors"][title] = entry(rows, offset, ms_per_view=round(sum(speed[n] for n in c), 2), features=list(c))
            if title == "combined":
                shift = lambda rs: [{**r, "own": r["own"] - offset, "others": {o: v - offset for o, v in r["others"].items()}} for r in rs]
                out["lead"] = {"train": lead_needed(shift(combos[c])), "val": lead_needed(shift(rows))}

    # Same questions for everybody, so differences are tested question by question, over videos.
    first = {n: [float(r["own"] > max(r["others"].values())) for r in rows] for n, rows in ranked.items()}
    base = val[names[0]]
    out["difference_to_diffusion"] = {}
    for n in first:
        if n == "diffusion" or "diffusion" not in first:
            continue
        groups = defaultdict(list)
        for r, a, b in zip(base, first[n], first["diffusion"]):
            groups[r["video"]].append(a - b)
        mean, lo, hi = bootstrap(groups)
        out["difference_to_diffusion"][n] = {"top1": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    out["queries"] = [{"object": r["object"], "category": r["category"], "condition": r["level"], "choices": 1 + len(r["others"]),
                       **{f"{n} first": int(first[n][k]) for n in first}} for k, r in enumerate(base)]
    return out
