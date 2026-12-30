import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from arvl.config import PipelineConfig  # noqa: E402
from arvl.features.registry import FeatureHub  # noqa: E402
from arvl.memory.store import MemoryStore  # noqa: E402
from arvl.types import Detection, mask_box  # noqa: E402

RED, GREEN, BLUE = (210, 40, 40), (40, 190, 60), (40, 70, 220)


class Scene:
    """Draws textured discs and gives perfect masks for them. No AI involved."""

    def __init__(self, size=(240, 360)):
        self.size = size
        self.bg = np.random.default_rng(0).integers(100, 130, (*size, 3), dtype=np.uint8)

    def draw(self, *items):
        """items: (track_id, color, x, y, radius)"""
        frame, dets = self.bg.copy(), []
        yy, xx = np.ogrid[: self.size[0], : self.size[1]]
        for tid, color, x, y, r in items:
            m = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
            stripes = ((xx + yy) // 6 % 2).astype(bool)
            frame[m & stripes] = color
            frame[m & ~stripes] = [min(c + 35, 255) for c in color]
            if m.any():
                dets.append(Detection(tid, "cup", 0.95, mask_box(m), m, source="test"))
        return frame, dets


@pytest.fixture
def scene():
    return Scene()


@pytest.fixture
def cfg():
    c = PipelineConfig(prompts=["cup"])
    c.features.primary, c.features.compare = "color_hist", ["color_hist"]
    c.features.crop_size = 224
    c.recovery.threshold = 0.8
    c.memory.refresh_s = 0.5
    c.memory.min_quality = 0.3
    return c


@pytest.fixture
def hub(cfg):
    return FeatureHub(cfg.features)


@pytest.fixture
def store():
    s = MemoryStore()
    yield s
    s.close()
