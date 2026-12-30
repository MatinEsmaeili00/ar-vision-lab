"""Download the open feature models once, into the mounted model directory. Weights only."""
import sys
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import snapshot_download

MODELS = {
    "diffusion": ("sd2-community/stable-diffusion-2-1", [
        "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
        "text_encoder/config.json", "text_encoder/model.safetensors",
        "tokenizer/*", "scheduler/*"]),
    "dinov2": ("facebook/dinov2-with-registers-base", ["config.json", "model.safetensors", "preprocessor_config.json"]),
    "clip": ("openai/clip-vit-large-patch14", ["config.json", "model.safetensors", "preprocessor_config.json"]),
}


def get(name):
    repo, patterns = MODELS[name]
    return name, snapshot_download(repo, allow_patterns=patterns)


with ThreadPoolExecutor(3) as pool:
    for name, path in pool.map(get, sys.argv[1:] or MODELS):
        print(name, path.rsplit("/", 1)[-1], flush=True)

# SAM 3 uses this small compiled helper for duplicate removal and hole filling. Fetched now so
# the server can run fully offline (HF_HUB_OFFLINE=1). Without it SAM 3 keeps duplicate masks.
from kernels import get_kernel  # noqa: E402

get_kernel("kernels-community/cv-utils", version=1)
print("cv-utils ready")
