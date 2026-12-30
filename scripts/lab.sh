#!/usr/bin/env bash
# Start, stop and look after the lab. Only touches the "ar-vision-lab" compose project.
set -euo pipefail
cd "$(dirname "$0")/.."
export ARVL_UID=$(id -u) ARVL_GID=$(id -g)
export GIT_COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
[ -z "$(git status --porcelain -- backend frontend research scripts infrastructure 2>/dev/null)" ] || GIT_COMMIT+="-modified"
mkdir -p data models
setting() { [ ! -f .env ] || sed -n "s/^$1=//p" .env | tail -1; }
case "${1:-}" in
  start)   docker compose up -d ;;
  stop)    docker compose --profile website down ;;
  restart) docker compose restart lab ;;
  rebuild) docker compose build && docker compose up -d ;;
  logs)    docker compose logs -f --tail "${2:-100}" ;;
  status)  docker compose ps; curl -fsS "http://127.0.0.1:${ARVL_HOST_PORT:-8090}/api/health" && echo ;;
  token)   cat data/access_token.txt ;;
  link)    # opens the lab on a phone or Mac without typing anything; whoever has it can use the lab
           url=$(setting ARVL_PUBLIC_URL); token=$(setting ARVL_ACCESS_TOKEN); [ -n "$token" ] || token=$(cat data/access_token.txt)
           echo "${url:-http://127.0.0.1:${ARVL_HOST_PORT:-8090}}/#key=$token" ;;
  website)
    case "${2:-}" in
      token) # keeps the tunnel's secret in .env: typed or piped in, never shown
            [ ! -t 0 ] || echo "Paste the tunnel token and press Enter (it stays invisible):"
            read -rs value || true; value=$(tr -d '[:space:]' <<< "$value")
            [[ "$value" =~ ^eyJ[A-Za-z0-9+/_=-]{40,}$ ]] || { echo "That is not a tunnel token. It is one long word that starts with eyJ."; exit 1; }
            (umask 077; touch .env); chmod 600 .env; sed -i '/^ARVL_TUNNEL_TOKEN=/d' .env
            [ -z "$(tail -c1 .env)" ] || echo >> .env
            echo "ARVL_TUNNEL_TOKEN=$value" >> .env; echo "Saved in .env. Next: scripts/lab.sh website on" ;;
      on)   [ -n "$(setting ARVL_TUNNEL_TOKEN)" ] || { echo "ARVL_TUNNEL_TOKEN is missing in .env, see docs/CLOUDFLARE_SETUP.md"; exit 1; }
            docker compose --profile website up -d ;;
      off)  docker compose --profile website rm -sf tunnel ;;
      logs) docker compose --profile website logs -f --tail 50 tunnel ;;
      *) echo "usage: scripts/lab.sh website token|on|off|logs"; exit 1 ;;
    esac ;;
  test)    shift; docker run --rm --user "$ARVL_UID:$ARVL_GID" -e HOME=/tmp -v "$PWD:/repo:ro" -w /repo ar-vision-lab:latest \
             python -m pytest -q -p no:cacheprovider -c tests/pytest.ini --rootdir=. "$@" ;;
  *) echo "usage: scripts/lab.sh start|stop|restart|rebuild|logs|status|token|link|website|test"; exit 1 ;;
esac
