#!/usr/bin/env bash
set -euo pipefail
: "${SOURCE_COMMIT:?}"
: "${HARBOR_USERNAME:?}"
: "${HARBOR_PASSWORD:?}"
[[ "$SOURCE_COMMIT" =~ ^[0-9a-f]{40}$ ]]
test "$(git rev-parse HEAD)" = "$SOURCE_COMMIT"
REGISTRY=${HARBOR_REGISTRY:-docker.at.lineskys.com:2678}
IMAGE=${IMAGE_REPOSITORY:-$REGISTRY/multica/autopcr}
TAG=${SOURCE_COMMIT:0:12}
# Digest receipt shared by the verification and deployment steps.
CI_IMAGE_RECEIPT=${CI_IMAGE_RECEIPT:-ci-image-receipt.json}
BUILDER=${BUILDX_BUILDER:-autopcr-ci}
DEPLOY=${AUTOPCR_DEPLOY:-true}
case "$DEPLOY" in
  true|false) ;;
  *) printf 'Invalid AUTOPCR_DEPLOY\n' >&2; exit 1 ;;
esac
check_window() {
  local hour
  # POSIX TZ uses the opposite sign: UTC-8 is Beijing (UTC+08:00).
  # Unlike Asia/Shanghai, this works in runner images without tzdata.
  if ! hour=$(TZ=UTC-8 date +%H) || [[ ! "$hour" =~ ^([01][0-9]|2[0-3])$ ]]; then
    printf 'AutoPCR update window: unable to determine Beijing hour; refusing work\n' >&2
    exit 75
  fi
  if [[ "$hour" = 07 ]]; then
    printf 'AutoPCR update window: retry after 08:00 Asia/Shanghai\n' >&2
    exit 75
  fi
}
# Refuse work before touching the builder during the daily update window.
check_window
export DOCKER_CONFIG
# Keep builder metadata in the runner's existing persistent mount.
export BUILDX_CONFIG=${BUILDX_CONFIG:-/root/.docker/buildx}
DOCKER_CONFIG=$(mktemp -d)
CONTAINER=
CACHE_CLEANED=false
clean_build_cache() {
  docker buildx prune --builder "$BUILDER" --force --keep-storage 10GB
  CACHE_CLEANED=true
}
cleanup() {
  if [[ -n "$CONTAINER" ]]; then docker rm "$CONTAINER" >/dev/null; fi
  if [[ "$CACHE_CLEANED" = false ]]; then clean_build_cache || true; fi
  rm -rf "$DOCKER_CONFIG"
}
trap cleanup EXIT
# The job and its separate BuildKit container both have a 4 CPU / 6 GiB limit.
# One AutoPCR build at a time; max-parallelism also serializes build stages.
if ! docker buildx inspect "$BUILDER" >/dev/null 2>&1; then
  docker buildx create --name "$BUILDER" --driver docker-container \
    --driver-opt image=docker.m.daocloud.io/moby/buildkit:buildx-stable-1 \
    --driver-opt memory=6g,cpu-period=100000,cpu-quota=400000,network=host \
    --buildkitd-config .forgejo/buildkitd.toml >/dev/null
fi
check_disk() {
  local header filesystem blocks used available rest
  { read -r header; read -r filesystem blocks used available rest; } < <(df -Pk .)
  [[ "$available" -ge 41943040 ]]
}
check_disk
printf '%s' "$HARBOR_PASSWORD" | docker login "$REGISTRY" \
  --username "$HARBOR_USERNAME" --password-stdin
unset HARBOR_PASSWORD
# Load to the local daemon for filesystem inspection; do not run target code.
check_window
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
# Release verification resources and satisfy the capacity gate before any push.
docker rm "$CONTAINER" >/dev/null
CONTAINER=
clean_build_cache
check_disk
check_window
verify_main() {
  test "$(git ls-remote origin refs/heads/main | cut -f1)" = "$SOURCE_COMMIT"
}
if [[ "${GITHUB_REF:-}" = refs/heads/main ]]; then verify_main; fi
node scripts/ci-registry.mjs publish "$IMAGE:$TAG"
MANIFEST=$(mktemp)
docker manifest inspect --insecure --verbose "$IMAGE:$TAG" > "$MANIFEST"
# The published reference is derived from the verified digest, never from a tag.
cat "$MANIFEST"
VERIFIED_CONFIG=$(< "$DOCKER_CONFIG/autopcr-verified-config")
node scripts/ci-deploy.mjs record "$MANIFEST" "$CI_IMAGE_RECEIPT" \
  "$SOURCE_COMMIT" "$VERIFIED_CONFIG" "$ACTUAL" "$IMAGE"
rm -f "$MANIFEST"
cat "$CI_IMAGE_RECEIPT"
# Feature branches produce immutable candidates; only main advances latest.
if [[ "${GITHUB_REF:-}" = refs/heads/main ]]; then
  check_window
  verify_main
  node scripts/ci-registry.mjs promote "$IMAGE:$TAG" "$CI_IMAGE_RECEIPT"
  verify_main
  if [[ "$DEPLOY" = true ]]; then
    node scripts/ci-deploy.mjs deploy
  else
    printf 'Publication complete; deploy the receipt from the authorized management network\n'
  fi
fi
