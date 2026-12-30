# Everything this project uses

Papers and techniques are in [RESEARCH_NOTES.md](../RESEARCH_NOTES.md). This page lists models,
data, code and licences. Read the licences yourself before publishing or selling anything.

## Models

None of these are in the repository. `scripts/setup.sh` puts them into `models/`.

| Model | From | Licence | Used for |
|---|---|---|---|
| SAM 3 | [facebook/sam3](https://huggingface.co/facebook/sam3), access on request | SAM License (Meta) | finding, segmenting, tracking |
| Stable Diffusion 2.1 | [sd2-community/stable-diffusion-2-1](https://huggingface.co/sd2-community/stable-diffusion-2-1), a community copy; Stability AI withdrew the original | CreativeML Open RAIL++-M | diffusion features. No image is generated |
| DINOv2 base with registers | [facebook/dinov2-with-registers-base](https://huggingface.co/facebook/dinov2-with-registers-base) | Apache 2.0 | baseline features |
| CLIP ViT-L/14 | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) | see the model card; OpenAI released it for research | baseline features |
| cv-utils kernel | [kernels-community/cv-utils](https://huggingface.co/kernels-community/cv-utils) | see its page | removes duplicate masks inside SAM 3 |

## Data

| Data | Licence | Used for |
|---|---|---|
| [DAVIS 2017](https://davischallenge.org/davis2017/code.html), trainval 480p, with its semantics file | non-commercial research (CC BY-NC) | benchmarks. **Frames are never committed** |
| `skimage.data.coffee` (Rachel Michetti, via scikit-image) | CC0 | the moving cup in the browser test |

## Code

| Project | Licence | How it is used |
|---|---|---|
| [facebookresearch/sam3](https://github.com/facebookresearch/sam3) | SAM License | read to understand the memory; not imported |
| [huggingface/transformers](https://github.com/huggingface/transformers) 5.27.1 | Apache 2.0 | runs SAM 3, DINOv2, CLIP. Its checkpoint converter is downloaded at a fixed commit and wrapped by `scripts/convert_sam3.py`, because the public `sam3.pt` uses other names for the weights |
| [huggingface/diffusers](https://github.com/huggingface/diffusers) 0.44.0 | Apache 2.0 | runs Stable Diffusion |
| [diff-feats-pose](https://github.com/Tianfu18/diff-feats-pose) | **no licence file** | read only. Nothing copied; the idea is reimplemented from the paper |
| SAM3_Tracking_Zoo | its notice says the licence file is missing | read only. Nothing copied |
| [active-contour-snakes-claude2](https://github.com/MatinEsmaeili00/active-contour-snakes-claude2) | own, MIT | starting point for `contours/refine.py`, extended with a movement limit and neighbour protection |
| [sam3-unity](https://github.com/MatinEsmaeili00/sam3-unity), [sam3-claude](https://github.com/MatinEsmaeili00/sam3-claude), [temporal-tracking-claude](https://github.com/MatinEsmaeili00/temporal-tracking-claude) | own | experience with the CUDA 13 build and the network design. Not changed |
| PyTorch, OpenCV, scikit-image, SciPy, NumPy, Matplotlib, FastAPI, Uvicorn, Pydantic | BSD, Apache 2.0, MIT | backend |
| React, Vite, TypeScript, Vitest, qrcode | MIT, Apache 2.0 | web pages |
| Playwright | Apache 2.0 | browser test |

## Hardware it was built and measured on

NVIDIA DGX Spark (GB10, ARM64, 128 GB memory shared by CPU and GPU), Ubuntu 24.04, driver
580.159.03, CUDA 13. Other services were running on the machine during all measurements; their
memory is not ours to free, and they may have cost some speed.

## Built with

Written with Claude Code (Anthropic), based on the research board and a written specification.
