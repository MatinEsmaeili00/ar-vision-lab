#!/usr/bin/env bash
# Convert Meta's original sam3.pt into the format of the streaming tracker. Needed once.
#
#   scripts/convert_sam3.sh [path/to/sam3.pt]
#
# Runs offline on a checkpoint you already have: no Hugging Face login is needed for SAM 3.
# (One small public tokenizer is downloaded.) The converter is the official one from
# huggingface/transformers (Apache-2.0), pinned to a commit.
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=${ARVL_IMAGE:-ar-vision-lab:latest}
MODELS=${ARVL_MODELS_DIR:-$PWD/models}
CKPT=${1:-$(ls "$HOME"/.cache/huggingface/hub/models--facebook--sam3/snapshots/*/sam3.pt | head -1)}
CKPT=$(readlink -f "$CKPT")
COMMIT=312d00aad03056da5ae56c1302b5db594b92e711
mkdir -p "$MODELS/huggingface" "$MODELS/tools"
SCRIPT=$MODELS/tools/convert_sam3_video_to_hf.py
[ -s "$SCRIPT" ] || curl -sfL -o "$SCRIPT" \
  "https://raw.githubusercontent.com/huggingface/transformers/$COMMIT/src/transformers/models/sam3_video/convert_sam3_video_to_hf.py"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/models/huggingface \
  -v "$MODELS:/models" -v "$CKPT:/ckpt/sam3.pt:ro" -v "$PWD/scripts:/scripts:ro" "$IMAGE" \
  python /scripts/convert_sam3.py --tool /models/tools/convert_sam3_video_to_hf.py \
    --checkpoint /ckpt/sam3.pt --output /models/sam3-video-hf
du -sh "$MODELS/sam3-video-hf"
