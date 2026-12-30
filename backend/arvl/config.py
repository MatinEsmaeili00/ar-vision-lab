"""Settings.

Two kinds, kept apart on purpose:

* `Settings` - where things are and who may connect. Read once from environment
  variables (`ARVL_*`, see `.env.example`). Never sent to the browser.
* `PipelineConfig` - what the vision pipeline does. Editable from the dashboard,
  stored with every experiment so a run can be repeated.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ARVL_", env_file=".env", extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8090
    tls_cert: str = ""
    tls_key: str = ""

    data_dir: Path = Path("data")
    models_dir: Path = Path("models")
    nas_dir: str = ""  # optional; empty = not used
    frontend_dir: Path = Path("frontend/dist")

    access_token: str = ""  # empty = generated on first start, stored in data_dir
    allowed_origins: str = ""  # extra origins, comma separated; same-origin always works
    pairing_ttl_s: int = 300
    login_ttl_s: int = 12 * 3600

    segmenter: Literal["sam3", "mock"] = "sam3"
    sam3_dir: str = ""  # converted checkpoint; empty = models_dir/sam3-video-hf
    sam3_input: int = 672  # multiples of 336 fit SAM 3's attention windows; 1008 = full accuracy
    sam3_compile: bool = True
    max_sessions: int = 4
    max_upload_mb: int = 500

    @property
    def sam3_path(self) -> Path:
        return Path(self.sam3_dir) if self.sam3_dir else self.models_dir / "sam3-video-hf"


@lru_cache
def get_settings() -> Settings:
    return Settings()


ContourMethod = Literal["none", "kass", "gac", "morph_gac", "chan_vese"]
ExtractorName = Literal["diffusion", "dinov2", "clip", "hybrid", "sam3", "color_hist"]


class ContourConfig(BaseModel):
    method: ContourMethod = "none"
    iterations: int = Field(40, ge=1, le=500)
    elasticity: float = Field(0.015, ge=0, le=5)  # Kass alpha
    rigidity: float = Field(1.0, ge=0, le=50)  # Kass beta
    smoothing: int = Field(1, ge=0, le=6)  # morphological smoothing steps
    edge_attraction: float = Field(1.0, ge=0, le=10)  # Kass w_edge / GAC advection
    balloon: float = Field(0.0, ge=-2, le=2)
    region_inside: float = Field(1.0, ge=0, le=10)  # Chan-Vese lambda1
    region_outside: float = Field(1.0, ge=0, le=10)  # Chan-Vese lambda2
    convergence: float = Field(0.1, ge=0.0001, le=5)
    max_shift: float = Field(0.06, ge=0.005, le=0.5)  # band the contour may move in, share of object size
    temporal: bool = False  # start from the previous contour moved by optical flow


class FeatureConfig(BaseModel):
    primary: ExtractorName = "diffusion"
    compare: list[ExtractorName] = Field(default_factory=lambda: ["diffusion", "dinov2", "clip", "color_hist"])
    crop_size: int = Field(512, ge=224, le=768)
    context: float = Field(0.15, ge=0, le=1.0)  # extra border around the box, share of its size
    mask_background: bool = True
    aggregation: Literal["mask_pool", "global"] = "mask_pool"
    diffusion_timestep: int = Field(261, ge=0, le=999)
    diffusion_layers: list[int] = Field(default_factory=lambda: [1])  # UNet up_blocks
    diffusion_ensemble: int = Field(1, ge=1, le=8)
    seed: int = 0
    hybrid_weight: float = Field(0.5, ge=0, le=1)  # share of diffusion in the diffusion + DINOv2 mix


class MemoryConfig(BaseModel):
    auto_remember: bool = True
    frozen: bool = False
    max_objects: int = Field(60, ge=1, le=1000)
    max_references: int = Field(12, ge=1, le=100)
    min_quality: float = Field(0.55, ge=0, le=1)
    refresh_s: float = Field(4.0, ge=0.2, le=120)  # at most one new reference per object in this time
    min_novelty: float = Field(0.04, ge=0, le=1)  # 1-similarity a new reference must add


class RecoveryConfig(BaseModel):
    enabled: bool = True
    metric: Literal["cosine", "euclidean"] = "cosine"
    threshold: float | None = None  # None = calibrated default of the extractor
    margin: float = Field(0.03, ge=0, le=1)  # lead over the second best identity
    votes: int = Field(3, ge=1, le=15)
    vote_window: int = Field(5, ge=1, le=30)
    spatial_weight: float = Field(0.05, ge=0, le=1)
    confirm_frames: int = Field(3, ge=1, le=30)  # missing frames before "potentially occluded" is upgraded
    lost_after_s: float = Field(120.0, ge=1, le=86400)
    partial_ratio: float = Field(0.65, ge=0.05, le=1)  # visible area / usual area


class PipelineConfig(BaseModel):
    prompts: list[str] = Field(default_factory=list, max_length=8)
    detect_threshold: float = Field(0.5, ge=0.05, le=0.99)
    new_object_threshold: float = Field(0.6, ge=0.05, le=0.99)
    max_objects: int = Field(12, ge=1, le=64)
    sam_every_n: int = Field(1, ge=1, le=30)  # optical flow fills the frames in between
    contour: ContourConfig = Field(default_factory=ContourConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    recovery: RecoveryConfig = Field(default_factory=RecoveryConfig)
    occlusion_mode: bool = False  # AR demo: let real objects cover a virtual one

    @field_validator("prompts")
    @classmethod
    def _clean(cls, value: list[str]) -> list[str]:
        out: list[str] = []
        for p in value:
            p = " ".join(str(p).split())[:80]
            if p and p.lower() not in (x.lower() for x in out):
                out.append(p)
        return out
