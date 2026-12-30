"""Is it the diffusion model, or how its features are read out? Train videos only.

Readouts, the same for every model:
  mean      average under the mask, cosine similarity (the usual way)
  centered  subtract the average vector of all training views first. Features of deep networks
            share a large common part that says nothing about the object
  parts     keep a 16 x 16 grid; every visible query cell looks for its best match among the
            cells of the stored views; the similarity is the average (cells centered as well)
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from ..features.registry import FeatureHub
from .davis import Davis
from .reid import LIGHT, scores, summarise, views

log = logging.getLogger("arvl.ablation")
TIMES, BLOCKS, GRID = (1, 101, 261), (0, 1, 2), 16
LEVELS = (0.0, 0.6, LIGHT)


def cells(grid: torch.Tensor, mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Average of the visible pixels in each of 16 x 16 cells, and which cells are visible enough."""
    m = torch.from_numpy(mask).to(grid.device).float()[None, None]
    m = F.interpolate(m, grid.shape[-2:], mode="area")[0]
    weight = F.adaptive_avg_pool2d(m, GRID)
    value = F.adaptive_avg_pool2d(grid.float() * m, GRID) / weight.clamp(min=1e-4)
    return value.flatten(1).T.half().cpu(), (weight.flatten() > 0.35).cpu()


@torch.inference_mode()
def diffusion_grids(ex, crops, times, blocks):
    """Activations of decoder blocks for several noise levels."""
    x = torch.from_numpy(np.stack([c.image for c in crops])).to(ex.device).permute(0, 3, 1, 2).to(ex.dtype) / 127.5 - 1
    latents = ex.vae.encode(x).latent_dist.mode() * ex.vae.config.scaling_factor
    noise = torch.randn((1, *latents.shape[1:]), generator=torch.Generator("cpu").manual_seed(0)).to(ex.device, ex.dtype).expand_as(latents)
    out = {}
    for t in times:
        step = torch.full((len(crops),), t, device=ex.device, dtype=torch.long)
        ex._taps.clear()
        try:
            ex.unet(ex.scheduler.add_noise(latents, noise, step), step, encoder_hidden_states=ex.empty_prompt.expand(len(crops), -1, -1))
        except Exception as exc:
            if type(exc).__name__ != "_EnoughLayers":
                raise
        for b in blocks:
            out[f"diffusion t={t} block={b}"] = ex._taps[b]
    return out


@torch.inference_mode()
def vit_grid(ex, crop):
    tokens = ex._forward(ex._pixels(crop))
    side = ex.input_size // ex.patch
    return tokens[0, -side * side:].permute(1, 0).reshape(-1, side, side)


def parts_matrix(items, value, visible) -> np.ndarray:
    """Similarity of every query to every stored view, from matching cells."""
    refs = [k for k, v in enumerate(items) if v["role"] == "ref"]
    mu = torch.cat([value[k][visible[k]].float() for k in refs]).mean(0)
    unit = [F.normalize(v[m].float() - mu, dim=1).cuda() for v, m in zip(value, visible)]
    S = np.full((len(items), len(items)), -1.0, np.float32)
    bank, owner = torch.cat([unit[k] for k in refs]), torch.cat([torch.full((len(unit[k]),), n) for n, k in enumerate(refs)]).cuda()
    for k, v in enumerate(items):
        if v["role"] == "query" and len(unit[k]):
            sim = unit[k] @ bank.T
            best = torch.full((len(sim), len(refs)), -1.0, device="cuda").scatter_reduce(1, owner.expand(len(sim), -1), sim, "amax")
            S[k, refs] = best.mean(0).cpu().numpy()
    return S


class _Lookup:
    """Lets `scores` work on a ready-made similarity matrix: X[refs] @ X[k]."""

    def __init__(self, S):
        self.S = S

    def __getitem__(self, k):
        return _Row(self.S, k)


class _Row:
    def __init__(self, S, k):
        self.S, self.k = S, k

    def __matmul__(self, other):
        return self.S[other.k][self.k]


def run(data: Davis, hub: FeatureHub, times=TIMES, blocks=BLOCKS, split: str = "train") -> dict:
    hub.cfg.diffusion_layers = list(blocks)
    ex = hub.get("diffusion")
    with ThreadPoolExecutor(8) as pool:
        items = [v for p in pool.map(lambda x: views(data, x, hub.cfg, False, count=2, levels=LEVELS), data.videos(split)) for v in p]
    log.info("%d views", len(items))
    mean: dict[str, list] = {}
    grid: dict[str, list] = {}

    def keep(name, g, mask):
        v, m = cells(g, mask)
        weight = F.interpolate(torch.from_numpy(mask).float()[None, None], g.shape[-2:], mode="area")[0].to(g.device)
        mean.setdefault(name, []).append(((g.float() * weight).sum((-2, -1)) / weight.sum().clamp(min=1e-4)).cpu().numpy())
        grid.setdefault(name, []).append((v, m))

    for i in range(0, len(items), 8):
        crops = [v["crop"] for v in items[i : i + 8]]
        for name, g in diffusion_grids(ex, crops, times, blocks).items():
            for k, c in enumerate(crops):
                keep(name, g[k], c.mask)
        for name in ("dinov2", "clip"):
            for c in crops:
                keep(name, vit_grid(hub.get(name), c), c.mask)
    log.info("features done")
    color = np.concatenate(hub.get("color_hist").raw([v["crop"] for v in items]))
    out = {"views": len(items), "split": split, "rows": []}

    def add(model, readout, X):
        rows = scores(items, X)
        for level in LEVELS:
            s = summarise([r for r in rows if r["level"] == level], None)
            out["rows"].append({"model": model, "readout": readout, "covered": level, "top1": s["top1"]["mean"], "low": s["top1"]["ci95"][0],
                                "high": s["top1"]["ci95"][1], "auroc": s["auroc_known_unknown"], "queries": s["top1"]["n"]})

    norm = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    add("color_hist", "mean", color)
    similar = {"color_hist": color @ color.T}
    for name in mean:
        X = np.stack(mean[name])
        add(name, "mean", norm(X))
        add(name, "centered", norm(norm(X) - norm(X).mean(0)))
        value, visible = zip(*grid[name])
        similar[name] = parts_matrix(items, value, visible)
        add(name, "parts", _Lookup(similar[name]))
        log.info("%s scored", name)

    # Do two features make different mistakes? Similarities are brought to the same scale, then averaged.
    query = np.array([v["role"] == "query" for v in items])
    pairs = np.ix_(query, ~query)
    scaled = {n: (S - S[pairs].mean()) / S[pairs].std() for n, S in similar.items()}
    best = max((n for n in scaled if n.startswith("diffusion")), key=lambda n: sum(r["top1"] for r in out["rows"] if r["model"] == n and r["readout"] == "parts"))
    for combo in (("dinov2", "clip"), (best, "dinov2"), (best, "clip"), ("color_hist", "dinov2"), ("color_hist", "clip"), (best, "color_hist"),
                  ("color_hist", "dinov2", "clip"), (best, "color_hist", "dinov2")):
        add(" + ".join(combo), "parts", _Lookup(sum(scaled[n] for n in combo) / len(combo)))
    return out
