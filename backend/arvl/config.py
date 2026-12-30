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
    login_ttl_s: int = 30 * 24 * 3600  # a phone or Mac stays signed in this long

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
ExtractorName = Literal["diffusion", "dinov2", "clip", "sam3", "color_hist"]


class ContourConfig(BaseModel):
    method: ContourMethod = "none"
    # Defaults: best settings on the DAVIS training videos (`python -m arvl.evaluation contours`).
    # SAM 3 masks are already good, so only gentle settings do no harm.
    iterations: int = Field(3, ge=1, le=500)
    elasticity: float = Field(0.0, ge=0, le=5)  # Kass alpha
    rigidity: float = Field(0.1, ge=0, le=50)  # Kass beta
    smoothing: int = Field(1, ge=0, le=6)  # morphological smoothing steps
    edge_attraction: float = Field(1.0, ge=0, le=10)  # Kass w_edge / GAC advection
    balloon: float = Field(0.0, ge=-2, le=2)
    region_inside: float = Field(1.0, ge=0, le=10)  # Chan-Vese lambda1
    region_outside: float = Field(1.0, ge=0, le=10)  # Chan-Vese lambda2
    convergence: float = Field(0.1, ge=0.0001, le=5)
    detail: int = Field(512, ge=96, le=1024)  # longest side of the crop the contour works on, in pixels
    max_shift: float = Field(0.01, ge=0.005, le=0.5)  # band the contour may move in, share of object size
    temporal: bool = False  # start from the previous contour moved by optical flow


class FeatureConfig(BaseModel):
    # What decides about identity: one feature, or "combined" = the average of several.
    primary: ExtractorName | Literal["combined"] = "combined"
    combine: list[ExtractorName] = Field(default_factory=lambda: ["color_hist", "dinov2", "clip"], min_length=1)
    compare: list[ExtractorName] = Field(default_factory=list)  # also computed, only for inspection
    crop_size: int = Field(512, ge=224, le=768)
    context: float = Field(0.15, ge=0, le=1.0)  # extra border around the box, share of its size
    mask_background: bool = True
    readout: Literal["parts", "mean"] = "parts"  # compare 16 x 16 cells, or one average vector
    diffusion_timestep: int = Field(1, ge=0, le=999)
    diffusion_layers: list[int] = Field(default_factory=lambda: [2], min_length=1)  # UNet up_blocks
    diffusion_ensemble: int = Field(1, ge=1, le=8)
    seed: int = 0


class MemoryConfig(BaseModel):
    auto_remember: bool = True
    frozen: bool = False
    max_objects: int = Field(60, ge=1, le=1000)
    max_references: int = Field(12, ge=1, le=100)
    min_quality: float = Field(0.55, ge=0, le=1)
    refresh_s: float = Field(4.0, ge=0.2, le=120)  # at most one new reference per object in this time
    min_novelty: float = Field(0.15, ge=0, le=1)  # 1-similarity a new reference must add


class RecoveryConfig(BaseModel):
    enabled: bool = True
    # Match scores are calibrated: 0.5 is the measured border between "same" and "other object".
    threshold: float = Field(0.5, ge=0.01, le=0.99)
    margin: float = Field(0.3, ge=0, le=3)  # lead over the second best, in standard deviations
    # How far below the border a track that SAM 3 kept by itself must fall before it is rejected.
    # SAM 3 is usually right, so this takes more evidence than "not a match". 0.5 gave the best
    # average of "identity kept" and "new object not taken for an old one" on DAVIS train.
    doubt: float = Field(0.5, ge=0, le=10)
    votes: int = Field(3, ge=1, le=15)
    vote_window: int = Field(5, ge=1, le=30)
    spatial_weight: float = Field(0.3, ge=0, le=3)  # bonus near the expected place, same unit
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
