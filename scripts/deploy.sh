#!/usr/bin/env bash
# Runs on the VPS, streamed over SSH by .github/workflows/deploy.yml.
# Needs IMAGE_TAG (a full commit SHA on main), GHCR_USER and GHCR_TOKEN.
set -euo pipefail

HOST=jpmdb.jeffbrennan.dev

main() {
  cd ~/jpmdb

  echo "==> Updating checkout to ${IMAGE_TAG}"
  git fetch --quiet origin main
  git checkout --quiet main
  git reset --quiet --hard "$IMAGE_TAG"

  # A throwaway Docker config keeps this login apart from other projects' deploys.
  DOCKER_CONFIG="$(mktemp -d)"
  export DOCKER_CONFIG
  trap 'rm -rf "$DOCKER_CONFIG"' EXIT
  printf '%s' "$GHCR_TOKEN" | docker login ghcr.io -u "$GHCR_USER" --password-stdin >/dev/null 2>&1

  echo "==> Pulling image"
  docker compose pull --quiet

  echo "==> Starting, and waiting for the health check"
  if ! docker compose up -d --no-build --remove-orphans --wait --wait-timeout 60; then
    docker compose logs --tail=50 >&2
    exit 1
  fi

  echo "==> Checking https://${HOST} through Traefik"
  if ! curl -fsS -o /dev/null --retry 15 --retry-delay 2 --retry-all-errors \
    --resolve "${HOST}:443:127.0.0.1" "https://${HOST}/"; then
    echo "ERROR: the container is healthy but Traefik is not serving it" >&2
    exit 1
  fi

  docker image prune -af --filter "until=168h" \
    --filter "label=org.opencontainers.image.source=https://github.com/jeffbrennan/jpmdb" >/dev/null
  echo "==> Live: ${IMAGE_TAG}"
}

# Read the whole script before running, and keep commands from consuming it as stdin.
main </dev/null
