"""DAVIS 2017 (Pont-Tuset et al.), 480p, with the category names of the DAVIS semantics file.

The frames are licensed for non-commercial research. They stay in data/, never in the repository.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


class Davis:
    def __init__(self, root: Path):
        self.root = Path(root)
        f = self.root / "davis_semantics.json"
        if not f.exists():
            raise FileNotFoundError(f"DAVIS is not in {self.root}. See docs/EXPERIMENTS.md for the download.")
        self.names: dict[str, dict[str, str]] = json.loads(f.read_text())

    def videos(self, split: str) -> list[str]:
        return (self.root / "ImageSets" / "2017" / f"{split}.txt").read_text().split()

    @lru_cache(maxsize=256)
    def length(self, video: str) -> int:
        return len(list((self.root / "JPEGImages" / "480p" / video).glob("*.jpg")))

    def frame(self, video: str, i: int) -> np.ndarray:
        return cv2.cvtColor(cv2.imread(str(self.root / "JPEGImages" / "480p" / video / f"{i:05d}.jpg")), cv2.COLOR_BGR2RGB)

    def labels(self, video: str, i: int) -> np.ndarray:
        """Object number per pixel, 0 = background."""
        return np.array(Image.open(self.root / "Annotations" / "480p" / video / f"{i:05d}.png"))


def card(shape: tuple[int, int], seed: int) -> np.ndarray:
    """A made-up covering surface: blurred color noise, no texture copied from the video."""
    rng = np.random.default_rng(seed)
    small = rng.integers(40, 215, (6, 8, 3), dtype=np.uint8)
    return cv2.resize(small, shape[::-1], interpolation=cv2.INTER_CUBIC)


def relight(frame: np.ndarray, seed: int) -> np.ndarray:
    """Another light: brightness curve and color of the light change, as after a lamp is switched on."""
    rng = np.random.default_rng(seed)
    gamma = float(np.exp(rng.choice([-1, 1]) * rng.uniform(0.35, 0.6)))
    warmth = rng.choice([-1, 1]) * rng.uniform(0.12, 0.25)
    gain = np.array([1 + warmth, 1.0, 1 - warmth])
    return (np.clip((frame / 255.0) ** gamma * gain, 0, 1) * 255).astype(np.uint8)


def cover(frame: np.ndarray, mask: np.ndarray, share: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Slide a card over the object from a random side until `share` of its pixels are hidden."""
    if share <= 0:
        return frame, mask
    rng = np.random.default_rng(seed)
    side = int(rng.integers(4))
    line = mask.sum(1 if side < 2 else 0).cumsum()  # object pixels per row or column
    cut = int(np.searchsorted(line, share * line[-1] if side % 2 == 0 else (1 - share) * line[-1]))
    hidden = np.zeros_like(mask)
    region = (slice(None, cut) if side % 2 == 0 else slice(cut, None))
    hidden[(region, slice(None)) if side < 2 else (slice(None), region)] = True
    out = np.where(hidden[..., None], card(mask.shape, seed), frame)
    return out, mask & ~hidden
