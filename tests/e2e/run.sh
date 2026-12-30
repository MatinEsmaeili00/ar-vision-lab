#!/usr/bin/env bash
# Browser test with the real model. Starts its own copy of the lab on port 8091 with an empty data
# folder, so your memory and recordings are never touched. Pictures land in $OUT.
#   tests/e2e/run.sh                                    Chromium, fake camera, real SAM 3
#   SEGMENTER=mock SCRIPT=webkit.mjs tests/e2e/run.sh   Safari engine, no GPU needed
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(cd ../.. && pwd)
WORK=${WORK:-$(mktemp -d)}; OUT=${OUT:-$WORK/out}; PORT=${PORT:-8091}; NAME=arvl-e2e-$PORT
rm -rf "$WORK/data"; mkdir -p "$WORK/data" "$OUT"
TOKEN=$(head -c 24 /dev/urandom | base64 | tr -dc 'a-zA-Z0-9')
U="--user $(id -u):$(id -g) -e HOME=/tmp"
trap 'docker logs $NAME > "$OUT/server.log" 2>&1; docker rm -f $NAME > /dev/null' EXIT
docker run -d --name $NAME $U $([ "${SEGMENTER:-sam3}" = mock ] || echo --gpus all) -p 127.0.0.1:$PORT:8090 -e HF_HUB_OFFLINE=1 -e ARVL_DATA_DIR=/data -e ARVL_MODELS_DIR=/models \
  -e ARVL_ACCESS_TOKEN="$TOKEN" -e ARVL_SEGMENTER="${SEGMENTER:-sam3}" ${EXTRA:-} -v "$WORK/data:/data" -v "$ROOT/models:/models:ro" ar-vision-lab:latest > /dev/null
[ -s "$WORK/cup.mjpeg" ] || docker run --rm $U -v "$PWD:/t:ro" -v "$WORK:/w" ar-vision-lab:latest python /t/make_camera_clip.py /w/cup.mjpeg portrait
cp package.json ./*.mjs "$WORK/"
timeout 120 bash -c "until curl -fs http://127.0.0.1:$PORT/api/health | grep -q '\"ready\":true'; do sleep 1; done"
docker run --rm $U --network host --ipc host -v "$WORK:/w" -v "$OUT:/out" -w /w -e BASE="http://127.0.0.1:$PORT" -e TOKEN="$TOKEN" -e SCRIPT="${SCRIPT:-run.mjs}" -e MINUTES="${MINUTES:-5}" \
  mcr.microsoft.com/playwright:v1.62.0-noble bash -c '[ -d node_modules/playwright ] || npm i --silent --no-audit --no-fund; node ${SCRIPT:-run.mjs}'
echo "pictures: $OUT"
