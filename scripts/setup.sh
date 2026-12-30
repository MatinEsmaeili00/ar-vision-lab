#!/usr/bin/env bash
# First-time setup: build the image, convert the SAM 3 checkpoint, download the feature models.
# Downloads about 7 GB; 10 GB end up in ./models. Safe to run again: finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data models/huggingface
export ARVL_UID=$(id -u) ARVL_GID=$(id -g) ARVL_IMAGE=ar-vision-lab:latest
docker compose build
[ -s models/sam3-video-hf/config.json ] || scripts/convert_sam3.sh "$@"
docker run --rm --user "$ARVL_UID:$ARVL_GID" -e HOME=/tmp -e HF_HOME=/models/huggingface \
  -v "$PWD/models:/models" ar-vision-lab:latest python scripts/download_models.py
echo "Done. Next: scripts/lab.sh start"
