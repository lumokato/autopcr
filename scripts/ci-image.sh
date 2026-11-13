#!/usr/bin/env bash
set -euo pipefail
: "${SOURCE_COMMIT:?}"
: "${HARBOR_USERNAME:?}"
: "${HARBOR_PASSWORD:?}"
[[ "$SOURCE_COMMIT" =~ ^[0-9a-f]{40}$ ]]
test "$(git rev-parse HEAD)" = "$SOURCE_COMMIT"
IMAGE=docker.at.lineskys.com:2678/multica/autopcr
TAG=${SOURCE_COMMIT:0:12}
BUILDER=autopcr-ci
export DOCKER_CONFIG
# Keep builder metadata in the runner's existing persistent mount.
export BUILDX_CONFIG=/root/.docker/buildx
DOCKER_CONFIG=$(mktemp -d)
CONTAINER=
cleanup() {
  if [[ -n "$CONTAINER" ]]; then docker rm "$CONTAINER" >/dev/null; fi
  docker buildx prune --builder "$BUILDER" --force --keep-storage 10GB || true
  rm -rf "$DOCKER_CONFIG"
}
trap cleanup EXIT
# The job and its separate BuildKit container both have a 4 CPU / 6 GiB limit.
# One AutoPCR build at a time; max-parallelism also serializes build stages.
if ! docker buildx inspect "$BUILDER" >/dev/null 2>&1; then
  docker buildx create --name "$BUILDER" --driver docker-container \
    --driver-opt memory=6g,cpu-period=100000,cpu-quota=400000,network=host \
    --buildkitd-config .forgejo/buildkitd.toml >/dev/null
fi
check_disk() {
  local header filesystem blocks used available rest
  { read -r header; read -r filesystem blocks used available rest; } < <(df -Pk .)
  [[ "$available" -ge 41943040 ]]
}
check_disk
printf '%s' "$HARBOR_PASSWORD" | docker login docker.at.lineskys.com:2678 \
  --username "$HARBOR_USERNAME" --password-stdin
unset HARBOR_PASSWORD
# Load to the local daemon for filesystem inspection; do not run target code.
docker buildx build --builder "$BUILDER" --platform linux/arm64 --load \
  --build-arg "SOURCE_COMMIT=$SOURCE_COMMIT" --tag "$IMAGE:$TAG" .
test "$(docker image inspect --format '{{.Architecture}}' "$IMAGE:$TAG")" = arm64
test "$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$IMAGE:$TAG")" = "$SOURCE_COMMIT"
CONTAINER=$(docker create "$IMAGE:$TAG")
docker cp "$CONTAINER:/app/autopcr/db/assetmgr.py" "$DOCKER_CONFIG/assetmgr.py"
EXPECTED=$(sha256sum autopcr/db/assetmgr.py | cut -d ' ' -f 1)
ACTUAL=$(sha256sum "$DOCKER_CONFIG/assetmgr.py" | cut -d ' ' -f 1)
test "$ACTUAL" = "$EXPECTED"
test "$(sha256sum autopcr/db/assetmgr.py | cut -d ' ' -f 1)" = "$EXPECTED"
docker cp "$CONTAINER:/app/autopcr/http_server/ClientApp/index.html" "$DOCKER_CONFIG/index.html"
test -s "$DOCKER_CONFIG/index.html"
printf 'source_sha=%s arch=arm64 assetmgr_sha256=%s\n' "$SOURCE_COMMIT" "$ACTUAL"
docker push "$IMAGE:$TAG"
docker buildx imagetools inspect "$IMAGE:$TAG"
# Feature branches produce immutable candidates; only main advances latest.
if [[ "${GITHUB_REF:-}" = refs/heads/main ]]; then
  docker tag "$IMAGE:$TAG" "$IMAGE:latest"
  docker push "$IMAGE:latest"
fi
check_disk
