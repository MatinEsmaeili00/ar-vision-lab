"""Settings of the active contours, on SAM 3 masks of the training videos.

Uses the stored SAM 3 output of benchmark 2 (`sequences --split train` makes it). The row "round
trip" only shrinks the mask to the working size and back: what is lost there no contour can win.
"""
from __future__ import annotations

import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from ..config import ContourConfig, PipelineConfig
from ..contours import refine as R
from .davis import Davis
from .metrics import boundary_f, iou, match
from .sequences import LazySam, davis_sequences, segment

R.METHODS["round trip"] = lambda gray, seed, cfg: (seed, {})
GRID = {
    "round trip": [{}],
    "kass": [{"iterations": n, "elasticity": a, "rigidity": b} for n, a, b in product((5, 40), (0.0, 0.0015, 0.015), (0.1, 1.0))],
    "gac": [{"iterations": n, "edge_attraction": e} for n, e in product((3, 12, 40), (0.3, 1.0))],
    "morph_gac": [{"iterations": n, "smoothing": s} for n, s in product((2, 8, 40), (0, 1))],
    "chan_vese": [{"iterations": n, "smoothing": s} for n, s in product((1, 3, 10), (0, 1))],
}
SHIFT = (0.01, 0.06)
DETAIL = (256, 512)


def samples(data: Davis, cfg: PipelineConfig, per_sequence: int = 2) -> list[tuple]:
    """(video, frame, SAM 3 mask, exact mask), a few frames of each training video before the gap."""
    out = []
    for seq in davis_sequences(data, "train"):
        if seq.kind != "return":
            continue
        dets, _ = segment(seq, cfg, LazySam(lambda: (_ for _ in ()).throw(SystemExit("run `sequences --split train` first"))), data.root.parent / "sam3-output")
        for i in np.linspace(3, seq.gap[0] - 1, per_sequence).astype(int):
            truth, frame = seq.truth(i), seq.frame(i)
            if not truth or not dets[i]:
                continue
            table = np.array([[iou(t.mask, d.mask) for d in dets[i]] for t in truth.values()])
            for a, b in match(table):
                out.append((seq.group, frame, dets[i][b].mask, list(truth.values())[a].mask))
    return out


def _measure(job) -> list[tuple]:
    video, frame, mask, truth, configs = job
    out = [(iou(mask, truth), boundary_f(mask, truth), 0.0)]
    for c in configs:
        cfg = ContourConfig.model_construct(**{**ContourConfig().model_dump(), **c})
        start = time.perf_counter()
        m, _ = R.refine(frame, mask, cfg)
        out.append((iou(m, truth), boundary_f(m, truth), (time.perf_counter() - start) * 1000))
    return out


def run(data: Davis, cfg: PipelineConfig, workers: int = 10) -> dict:
    items = samples(data, cfg)
    configs = [{"method": m, "detail": d, "max_shift": s, **g} for m, grid in GRID.items() for g in grid for d in DETAIL
               for s in (SHIFT if m != "round trip" else SHIFT[-1:])]
    with ProcessPoolExecutor(workers) as pool:
        table = np.array(list(pool.map(_measure, [(*i, configs) for i in items])))  # items x (1 + configs) x 3
    videos = defaultdict(list)
    for k, i in enumerate(items):
        videos[i[0]].append(k)
    mean = np.mean([table[k].mean(0) for k in videos.values()], 0)  # every video counts the same
    speed = np.median(table[:, :, 2], 0)
    rows = [{"method": "sam3", "settings": "", "iou": mean[0, 0], "boundary_f": mean[0, 1], "ms": 0.0}]
    rows += [{"method": c["method"], "settings": ", ".join(f"{a}={b}" for a, b in c.items() if a != "method"), "iou": mean[n, 0],
              "boundary_f": mean[n, 1], "ms": speed[n]} for n, c in enumerate(configs, 1)]
    for r in rows:
        r.update(iou_change=r["iou"] - mean[0, 0], boundary_change=r["boundary_f"] - mean[0, 1])
        r.update({k: round(float(v), 4) for k, v in r.items() if not isinstance(v, str)})
    rows[1:] = sorted(rows[1:], key=lambda r: (list(GRID).index(r["method"]), -r["iou"] - r["boundary_f"]))
    return {"masks": len(items), "videos": len(videos), "rows": rows}
