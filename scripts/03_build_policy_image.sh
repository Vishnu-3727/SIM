#!/usr/bin/env bash
# Usage: scripts/03_build_policy_image.sh [--save]
# Builds POLICY_IMAGE from ./policy with required ECM proto/schema files and runs an offline smoke test.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/.env" ] && set -a && . "$ROOT/.env" && set +a

: "${ECM_REPO_URL:=https://github.com/rocochallenge/ecm2027_sim_track.git}"
: "${ECM_REPO_COMMIT:=9759226b84e46bb157df43878368c5a8b226f6b5}"
: "${POLICY_IMAGE:=ecm27-bc:v11}"
: "${WORKDIR:=$HOME/sim-work}"

if [ -t 1 ]; then
  _G=$'\033[0;32m' _Y=$'\033[0;33m' _R=$'\033[0;31m' _N=$'\033[0m'
else
  _G='' _Y='' _R='' _N=''
fi
ok()   { printf '%s[ OK ]%s %s\n' "$_G" "$_N" "$*"; }
warn() { printf '%s[WARN]%s %s\n' "$_Y" "$_N" "$*"; }
bad()  { printf '%s[FAIL]%s %s\n' "$_R" "$_N" "$*" >&2; }

SAVE=0
for arg in "$@"; do
  case "$arg" in
    --save) SAVE=1 ;;
    *) bad "Unknown argument: $arg"; exit 1 ;;
  esac
done

export GIT_LFS_SKIP_SMUDGE=1
mkdir -p "$WORKDIR"
REPO_DIR="$WORKDIR/ecm2027_sim_track"

if [ ! -d "$REPO_DIR/.git" ]; then
  ok "Cloning $ECM_REPO_URL into $REPO_DIR"
  git clone "$ECM_REPO_URL" "$REPO_DIR"
fi

git -C "$REPO_DIR" fetch --quiet origin
if ! git -C "$REPO_DIR" checkout --detach "$ECM_REPO_COMMIT" >/dev/null 2>&1; then
  bad "Failed to checkout ECM_REPO_COMMIT=$ECM_REPO_COMMIT"
  exit 1
fi
ok "ECM repo checked out at $ECM_REPO_COMMIT"

CTX="$(mktemp -d)"
trap 'rm -rf "$CTX"' EXIT

mkdir -p "$CTX/robofinals/distributed"
cp "$REPO_DIR/robofinals/__init__.py" "$CTX/robofinals/__init__.py"
for f in chamber_schema.py grpc_policy.py policy_v1_pb2.py; do
  cp "$REPO_DIR/robofinals/distributed/$f" "$CTX/robofinals/distributed/$f"
done
for f in Dockerfile bc_model.py policy_bc.py model.pt; do
  cp "$ROOT/policy/$f" "$CTX/$f"
done

ok "Building Docker image $POLICY_IMAGE"
docker build -t "$POLICY_IMAGE" "$CTX"
IMG_SIZE="$(docker images "$POLICY_IMAGE" --format '{{.Size}}' | head -n1)"
ok "Built $POLICY_IMAGE (size: $IMG_SIZE)"

ok "Running offline smoke test"
docker run --rm --network none --entrypoint python "$POLICY_IMAGE" \
  -c "import policy_bc; p=policy_bc.LearnedPolicy(); print('policy loads offline')"
ok "Offline smoke test passed"

if [ "$SAVE" -eq 1 ]; then
  TAR_PATH="$WORKDIR/${POLICY_IMAGE//[:\/]/_}.tar"
  ok "Saving image to $TAR_PATH"
  docker save -o "$TAR_PATH" "$POLICY_IMAGE"
  SHA256="$(sha256sum "$TAR_PATH" | awk '{print $1}')"
  ok "Saved $TAR_PATH (sha256: $SHA256)"
fi
