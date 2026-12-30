#!/usr/bin/env bash
# Run a benchmark in the lab image. Uses the working copy of the code.
#   scripts/evaluate.sh reid
#   scripts/evaluate.sh sequences
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
[ -z "$(git status --porcelain -- backend 2>/dev/null)" ] || COMMIT+="-modified"
# Work on a copy of the code, so that editing it cannot disturb a run that takes minutes.
SNAPSHOT=$(mktemp -d); NAME=arvl-eval-$$; cp -r backend "$SNAPSHOT/"
trap 'docker rm -f $NAME > /dev/null 2>&1; rm -rf "$SNAPSHOT"' EXIT   # also when it is interrupted
docker run --rm --name "$NAME" --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/models/huggingface -e HF_HUB_OFFLINE=1 \
  -e PYTHONPATH=/code/backend -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 -e ARVL_MODELS_DIR=/models -e GIT_COMMIT="$COMMIT" \
  -e ARVL_DAVIS=/repo/data/datasets/DAVIS -v "$PWD:/repo" -v "$SNAPSHOT:/code:ro" -v "${ARVL_HOST_MODELS:-$PWD/models}:/models:ro" -w /repo \
  "${ARVL_IMAGE:-ar-vision-lab:latest}" python -m arvl.evaluation "$@"
