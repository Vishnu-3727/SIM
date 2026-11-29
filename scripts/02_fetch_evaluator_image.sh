#!/usr/bin/env bash
# scripts/02_fetch_evaluator_image.sh - Fetch and load the ECM evaluator Docker image from Hugging Face.
# Usage: ./scripts/02_fetch_evaluator_image.sh [--check]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/.env" ] && set -a && . "$ROOT/.env" && set +a

: "${HF_DATASET:=rocochallenge2025/ecm2027_sim_data}"
: "${HF_TOKEN:=}"
: "${EVAL_IMAGE:=robofinals:ecm2027-chamber-service-1fd0e3ea9}"
: "${EVAL_ARCHIVE_DIR:=docker/chamber_service/1fd0e3ea9}"
: "${EVAL_ARCHIVE_NAME:=robofinals_ecm2027-chamber-service-1fd0e3ea9.tar.gz}"
: "${EVAL_ARCHIVE_SHA256:=f8973cdc5e0ff98b67d82ad3b6e3127e7366b8ab3d665c586deaeb5f70696a69}"
: "${WORKDIR:=$HOME/sim-work}"

if [ -t 1 ]; then
  _G=$'\033[32m' _Y=$'\033[33m' _R=$'\033[31m' _N=$'\033[0m'
else
  _G="" _Y="" _R="" _N=""
fi
ok()   { printf '%s[ OK ]%s %s\n' "$_G" "$_N" "$*"; }
warn() { printf '%s[WARN]%s %s\n' "$_Y" "$_N" "$*"; }
bad()  { printf '%s[FAIL]%s %s\n' "$_R" "$_N" "$*" >&2; }

CHECK_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --check) CHECK_ONLY=1 ;;
    -h|--help) sed -n '2,3p' "$0"; exit 0 ;;
    *) bad "Unknown argument: $arg"; exit 2 ;;
  esac
done

mkdir -p "$WORKDIR"
VENV="$WORKDIR/.venv-hf"
if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q huggingface_hub
elif ! "$VENV/bin/python" -c "import huggingface_hub" 2>/dev/null; then
  "$VENV/bin/pip" install -q huggingface_hub
fi
PY="$VENV/bin/python"

docker_cmd() {
  if docker info >/dev/null 2>&1; then
    docker "$@"
  else
    warn "Docker requires elevated privileges; hint: using sudo docker (or add user to docker group)."
    sudo docker "$@"
  fi
}

if [ "$CHECK_ONLY" -eq 1 ]; then
  "$PY" - "$HF_DATASET" "$EVAL_ARCHIVE_DIR" "$HF_TOKEN" <<'PYEOF'
import sys
from huggingface_hub import HfApi
ds, prefix, tok = sys.argv[1], sys.argv[2].rstrip("/") + "/", sys.argv[3] or None
info = HfApi(token=tok).dataset_info(ds, files_metadata=True)
matches = [s for s in info.siblings if s.rfilename.startswith(prefix)]
if not matches:
    raise SystemExit(f"No files under {prefix} in {ds}")
for s in matches:
    sz = f"{(s.size or 0) / (1024**3):.2f} GiB" if s.size else "unknown"
    print(f"  {s.rfilename}: {sz}")
PYEOF
  ok "Hugging Face reachable and listed $EVAL_ARCHIVE_DIR"
  avail_gb=$(df -BG --output=avail "$WORKDIR" | tail -n1 | tr -dc '0-9')
  if [ "${avail_gb:-0}" -ge 80 ]; then
    ok "Free disk in $WORKDIR: ${avail_gb}G (>= 80G)"
  else
    bad "Free disk in $WORKDIR: ${avail_gb}G (< 80G required)"; exit 1
  fi
  if docker_cmd image inspect "$EVAL_IMAGE" >/dev/null 2>&1; then
    ok "Image already loaded: $EVAL_IMAGE"
  else
    warn "Image not yet loaded: $EVAL_IMAGE"
  fi
  exit 0
fi

if docker_cmd image inspect "$EVAL_IMAGE" >/dev/null 2>&1; then
  ok "Image $EVAL_IMAGE already present; skipping load"
else
  avail_gb=$(df -BG --output=avail "$WORKDIR" | tail -n1 | tr -dc '0-9')
  [ "${avail_gb:-0}" -ge 80 ] || { bad "Need >= 80G free in $WORKDIR for the archive + loaded image, have ${avail_gb}G"; exit 1; }
  "$PY" - "$HF_DATASET" "$EVAL_ARCHIVE_DIR" "$WORKDIR/hf" "$HF_TOKEN" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
ds, adir, ldir, tok = sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3], sys.argv[4] or None
snapshot_download(repo_id=ds, repo_type="dataset", allow_patterns=[adir + "/*"], local_dir=ldir, token=tok)
PYEOF
  ARCHIVE="$WORKDIR/hf/$EVAL_ARCHIVE_DIR/$EVAL_ARCHIVE_NAME"
  [ -f "$ARCHIVE" ] || { bad "Archive missing after download: $ARCHIVE"; exit 1; }
  ok "Verifying sha256 of $ARCHIVE..."
  GOT_SHA=$(sha256sum "$ARCHIVE" | awk '{print $1}')
  if [ "$GOT_SHA" != "$EVAL_ARCHIVE_SHA256" ]; then
    bad "SHA256 mismatch (got $GOT_SHA, expected $EVAL_ARCHIVE_SHA256); do NOT bypass: delete the file and re-download"
    exit 1
  fi
  ok "SHA256 verified"
  ok "Loading docker save archive into Docker: $ARCHIVE"
  docker_cmd load -i "$ARCHIVE"
  docker_cmd image inspect "$EVAL_IMAGE" >/dev/null 2>&1 || { bad "Tag $EVAL_IMAGE not found after docker load"; exit 1; }
fi

SIZE_BYTES=$(docker_cmd image inspect -f '{{.Size}}' "$EVAL_IMAGE")
SIZE_GB=$(awk -v b="$SIZE_BYTES" 'BEGIN {printf "%.2f GiB", b/1073741824}')
ok "Evaluator image ready: $EVAL_IMAGE ($SIZE_GB)"
