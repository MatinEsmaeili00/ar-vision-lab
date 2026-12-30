"""CLIP and DINOv2: the conventional features the diffusion memory is compared with."""
from __future__ import annotations

import numpy as np
import torch

from .base import Crop, FeatureExtractor, pool_dense


class _VitExtractor(FeatureExtractor):
    input_size = 224
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    device, dtype = "cuda", torch.float16

    def _signature(self) -> dict:
        return {**super()._signature(), "input": self.input_size}

    def _pixels(self, crop: Crop) -> torch.Tensor:
        x = torch.from_numpy(crop.image).to(self.device).permute(2, 0, 1)[None].float() / 255
        x = torch.nn.functional.interpolate(
            x, size=(self.input_size,) * 2, mode="bicubic", antialias=True, align_corners=False
        ).clamp(0, 1)
        mean = torch.tensor(self.mean, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(self.std, device=self.device).view(1, 3, 1, 1)
        return ((x - mean) / std).to(self.dtype)

    @torch.inference_mode()
    def _extract(self, crop: Crop, dense: bool):
        tokens, pooled = self._forward(self._pixels(crop))
        side = self.input_size // self.patch
        grid = tokens[0, -side * side :].permute(1, 0).reshape(-1, side, side)
        vector = pooled[0] if self.cfg.aggregation == "global" else pool_dense(grid, crop.mask)
        return vector.float().cpu().numpy(), grid.float().cpu().numpy() if dense else None


class DinoV2Extractor(_VitExtractor):
    name = "dinov2"
    model_id = "facebook/dinov2-with-registers-base"
    patch, input_size = 14, 448

    def load(self) -> None:
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(self.model_id, dtype=self.dtype, use_safetensors=True)
        self.model.to(self.device).eval()
        self.revision = getattr(self.model.config, "_commit_hash", "") or ""

    def _forward(self, x):
        out = self.model(pixel_values=x)
        return out.last_hidden_state, out.last_hidden_state[:, 0]


class ClipExtractor(_VitExtractor):
    name = "clip"
    model_id = "openai/clip-vit-large-patch14"
    patch, input_size = 14, 224
    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)

    def load(self) -> None:
        from transformers import CLIPVisionModelWithProjection

        self.model = CLIPVisionModelWithProjection.from_pretrained(
            self.model_id, dtype=self.dtype, use_safetensors=True
        ).to(self.device).eval()
        self.revision = getattr(self.model.config, "_commit_hash", "") or ""

    def _forward(self, x):
        out = self.model(pixel_values=x)
        # Project patch tokens the same way CLIP projects its global token, so both live in CLIP space.
        patches = self.model.visual_projection(self.model.vision_model.post_layernorm(out.last_hidden_state))
        return patches, out.image_embeds
