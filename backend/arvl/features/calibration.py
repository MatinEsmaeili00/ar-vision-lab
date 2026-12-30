"""Measured constants that make scores of different features comparable.

A cosine of 0.8 is a weak match for CLIP and a strong one for DINOv2. For every feature the
benchmark measures, on the DAVIS *train* videos:

  center     average cell of all objects, subtracted before comparing
  threshold  similarity that best separates "same object" from "best other object of this kind"
  spread     standard deviation of the "best other object" similarities

  z = (similarity - threshold) / spread        0 = undecided, +1 = one spread better than that

Combining features means averaging their z. The numbers live in calibration.json and centers.npz,
written by `python -m arvl.evaluation reid --apply`.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SLOPE = 1.7  # turns z into 0..1; with this value the curve is close to a normal distribution


@lru_cache
def table() -> dict:
    f = HERE / "calibration.json"
    return json.loads(f.read_text()) if f.exists() else {"features": {}, "combinations": {}}


@lru_cache
def _centers() -> dict[str, np.ndarray]:
    f = HERE / "centers.npz"
    return {k: v.astype(np.float32) for k, v in np.load(f).items()} if f.exists() else {}


def center(name: str) -> np.ndarray | None:
    return _centers().get(name)


@lru_cache
def center_version(name: str) -> str:
    c = center(name)
    return hashlib.sha256(c.tobytes()).hexdigest()[:8] if c is not None else "none"


def reload() -> None:
    for f in (table, _centers, center_version):
        f.cache_clear()


def z(name: str, similarity: float) -> float:
    c = table()["features"].get(name, {"threshold": 0.8, "spread": 0.08})
    return (similarity - c["threshold"]) / c["spread"]


def combined(names: list[str], values: dict[str, float]) -> float:
    """Mean of the z values. The border of a mix is not exactly 0, so it was measured as well."""
    offset = table()["combinations"].get("+".join(sorted(names)), {}).get("offset", 0.0) if len(names) > 1 else 0.0
    return float(np.mean([z(n, values[n]) for n in names]) - offset)


def to_score(value: float) -> float:
    """0..1 for people. 0.5 is the border."""
    return float(1 / (1 + np.exp(-SLOPE * np.clip(value, -20, 20))))


def from_score(score: float) -> float:
    return float(np.log(score / (1 - score)) / SLOPE)
