#!/usr/bin/env bash
# Start, stop and look after the lab. Only touches the "ar-vision-lab" compose project.
set -euo pipefail
cd "$(dirname "$0")/.."
export ARVL_UID=$(id -u) ARVL_GID=$(id -g)
export GIT_COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
[ -z "$(git status --porcelain -- backend frontend research scripts infrastructure 2>/dev/null)" ] || GIT_COMMIT+="-modified"
mkdir -p data models
case "${1:-}" in
  start)   docker compose up -d ;;
  stop)    docker compose down ;;
  restart) docker compose restart lab ;;
  rebuild) docker compose build && docker compose up -d ;;
  logs)    docker compose logs -f --tail "${2:-100}" ;;
  status)  docker compose ps; curl -fsS "http://127.0.0.1:${ARVL_HOST_PORT:-8090}/api/health" && echo ;;
  token)   cat data/access_token.txt ;;
  test)    shift; docker run --rm --user "$ARVL_UID:$ARVL_GID" -e HOME=/tmp -v "$PWD:/repo:ro" -w /repo ar-vision-lab:latest \
             python -m pytest -q -p no:cacheprovider -c tests/pytest.ini --rootdir=. "$@" ;;
  *) echo "usage: scripts/lab.sh start|stop|restart|rebuild|logs|status|token|test"; exit 1 ;;
esac
