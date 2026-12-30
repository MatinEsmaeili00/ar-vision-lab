"""Diffusion features: the representation this project investigates.

Method. The crop is encoded by the VAE, noised once to timestep t, and passed through the
denoising UNet one single time. The activations of chosen decoder blocks are the features.
No image is generated.

Sources (ideas, reimplemented here; no code copied):
  * DIFT - Tang et al., "Emergent Correspondence from Image Diffusion", NeurIPS 2023:
    one noising step, SD 2.1, t = 261, second decoder block, average over noise samples.
  * Wang et al., "Object Pose Estimation via the Aggregation of Diffusion Features", CVPR 2024
    (paper 1 on the board): combine several decoder layers. They train an aggregation network;
    here layers are L2-normalised and concatenated, with no training.
  * Mallick et al., "D-Feat Occlusions", CVPRW 2025 (paper 2): frozen UNet features stay useful
    under partial occlusion.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .base import Crop, FeatureExtractor, pool_dense


class DiffusionExtractor(FeatureExtractor):
    name = "diffusion"
    # Community mirror: the original stabilityai repository was withdrawn. License: OpenRAIL++-M.
    model_id = "sd2-community/stable-diffusion-2-1"
    device, dtype = "cuda", torch.float16

    def _signature(self) -> dict:
        c = self.cfg
        return {
            **super()._signature(), "t": c.diffusion_timestep, "layers": sorted(c.diffusion_layers),
            "ensemble": c.diffusion_ensemble, "seed": c.seed,
        }

    def load(self) -> None:
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        load = dict(torch_dtype=self.dtype, use_safetensors=True)
        self.vae = AutoencoderKL.from_pretrained(self.model_id, subfolder="vae", **load).to(self.device).eval()
        self.unet = UNet2DConditionModel.from_pretrained(self.model_id, subfolder="unet", **load)
        self.unet = self.unet.to(self.device).eval()
        self.scheduler = DDIMScheduler.from_pretrained(self.model_id, subfolder="scheduler")
        self.revision = getattr(self.unet.config, "_commit_hash", "") or ""

        # The prompt is always empty, so the text encoder is needed once and then freed.
        tokenizer = CLIPTokenizer.from_pretrained(self.model_id, subfolder="tokenizer")
        text = CLIPTextModel.from_pretrained(self.model_id, subfolder="text_encoder", use_safetensors=True)
        ids = tokenizer("", padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt")
        with torch.inference_mode():
            self.empty_prompt = text(ids.input_ids)[0].to(self.device, self.dtype)
        del text

        self._taps: dict[int, torch.Tensor] = {}
        self._stop_after = -1
        for i, block in enumerate(self.unet.up_blocks):
            block.register_forward_hook(self._hook(i))

    def _hook(self, index: int):
        def hook(_module, _inputs, output):
            if index in self.cfg.diffusion_layers:
                self._taps[index] = output
            if index == max(self.cfg.diffusion_layers):
                raise _EnoughLayers  # later blocks are not needed; stopping here saves time
        return hook

    @torch.inference_mode()
    def _extract(self, crop: Crop, dense: bool):
        n = self.cfg.diffusion_ensemble
        x = torch.from_numpy(crop.image).to(self.device).permute(2, 0, 1)[None].to(self.dtype) / 127.5 - 1
        latents = self.vae.encode(x).latent_dist.mode() * self.vae.config.scaling_factor
        latents = latents.expand(n, -1, -1, -1)
        noise = torch.randn(
            latents.shape, generator=torch.Generator("cpu").manual_seed(self.cfg.seed)
        ).to(self.device, self.dtype)
        t = torch.full((n,), self.cfg.diffusion_timestep, device=self.device, dtype=torch.long)
        noisy = self.scheduler.add_noise(latents, noise, t)
        self._taps.clear()
        try:
            self.unet(noisy, t, encoder_hidden_states=self.empty_prompt.expand(n, -1, -1))
        except _EnoughLayers:
            pass
        grids = [self._taps[i].float().mean(0) for i in sorted(self._taps)]
        self._taps.clear()
        vectors = [F.normalize(self._pool(g, crop.mask), dim=0) for g in grids]
        grid = grids[-1].cpu().numpy() if dense else None
        return torch.cat(vectors).cpu().numpy(), grid

    def _pool(self, grid: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
        if self.cfg.aggregation == "global":
            return grid.mean((-2, -1))
        return pool_dense(grid, mask)


class _EnoughLayers(Exception):
    """Raised inside the UNet to stop after the last layer we need."""
