#!/usr/bin/env bash
# Usage: scripts/04_run_eval.sh [--config FILE] [--keep] [--window] [--headless-xvfb] [--dry-run]
# Runs the official evaluator simulator and policy containers together and collects results.
# Env: any ECM27_* variable (e.g. ECM27_WHEEL_DEADBAND=0.12, ECM27_TEMPORAL_ENSEMBLE=0) is forwarded to the policy container.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/.env" ] && set -a && . "$ROOT/.env" && set +a
: "${EVAL_IMAGE:=robofinals:ecm2027-chamber-service-1fd0e3ea9}"
: "${POLICY_IMAGE:=ecm27-bc:v11}"
: "${DOCKER_NET:=ecm-net}"
: "${EVAL_PORT:=50000}"
: "${EVAL_CPUSET=0-7}"            # no colon: an explicit empty value disables pinning (.env.example)
: "${WORKDIR:=$HOME/sim-work}"
: "${ECM_REPO_COMMIT:=9759226b84e46bb157df43878368c5a8b226f6b5}"

if [ -t 1 ]; then G='\033[32m' Y='\033[33m' R='\033[31m' Z='\033[0m'; else G='' Y='' R='' Z=''; fi
ok()   { printf "${G}[ OK ]${Z} %s\n" "$*"; }
warn() { printf "${Y}[WARN]${Z} %s\n" "$*"; }
bad()  { printf "${R}[FAIL]${Z} %s\n" "$*" >&2; exit 1; }

DRY_RUN=false KEEP=false HEADLESS=false WINDOW=false CONFIG="$ROOT/config/chamber_server.json" XHOST_SET=false
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=true; shift ;;
    --keep) KEEP=true; shift ;;
    --window) WINDOW=true; shift ;;   # open the Isaac Sim window (Isaac Lab 3 is headless unless --viz kit)
    --headless-xvfb) HEADLESS=true; shift ;;
    --config) CONFIG="${2:?missing --config arg}"; shift 2 ;;
    --episodes|--episodes=*) bad "--episodes is not supported; evaluation length is set by the evaluator" ;;
    *) bad "Unknown option: $1" ;;
  esac
done

run_docker() {
  if $DRY_RUN; then printf '[DRY] docker'; printf ' %q' "$@"; printf '\n'; else docker "$@"; fi
}

# UNVERIFIED:
# - Readiness log pattern ("listening|serving|ready|50000") against actual simulator stdout/stderr.
# - GPU device index/selection inside chamber_server.json (assumed valid for --gpus all).
# - --headless-xvfb mode (xvfb-run availability and Isaac/Omniverse compatibility inside EVAL_IMAGE).
# - gRPC overlay of newer official code onto the old evaluator image (pip install of grpcio/protobuf inside it needs internet).
# - Episode video recording: the gRPC evaluator always records 3 camera MP4s per episode via ffmpeg+libx264; if the image
#   lacks it, a wrapper (applied with or without the overlay) pip-installs imageio-ffmpeg (tested in a plain Python container, not in EVAL_IMAGE).

cleanup() {
  local rc=$?
  if ! $DRY_RUN; then
    docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx ecm-simulator && \
      docker logs ecm-simulator >"$WORKDIR/eval_result/simulator.log" 2>&1 || true
    if ! $KEEP; then
      for c in ecm-policy ecm-simulator; do
        docker stop "$c" >/dev/null 2>&1 || true
        docker rm "$c" >/dev/null 2>&1 || true
      done
    fi
    $XHOST_SET && command -v xhost >/dev/null 2>&1 && xhost -local:docker >/dev/null 2>&1 || true
    ok "Results: $WORKDIR/eval_result/episodes | Simulator log: $WORKDIR/eval_result/simulator.log"
  fi
  exit "$rc"
}
trap cleanup EXIT INT

# 1. Preflight
[ -f "$CONFIG" ] || bad "Config not found: $CONFIG"
LAYOUT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["layout"])' "$CONFIG" 2>/dev/null)" || \
  bad "Failed to read 'layout' from $CONFIG"
if ! $DRY_RUN; then
  docker info >/dev/null 2>&1 || bad "Docker is not available or not running"
  docker image inspect "$EVAL_IMAGE" >/dev/null 2>&1 || bad "Missing $EVAL_IMAGE; run scripts/02_fetch_evaluator_image.sh"
  docker image inspect "$POLICY_IMAGE" >/dev/null 2>&1 || bad "Missing $POLICY_IMAGE; run scripts/03_build_policy_image.sh"
fi
run_docker run --rm --entrypoint test "$EVAL_IMAGE" -f "$LAYOUT" || bad "Layout missing in $EVAL_IMAGE: $LAYOUT"
OVERLAY=false
if $DRY_RUN; then
  run_docker run --rm --entrypoint test "$EVAL_IMAGE" -f /workspace/robofinals/robofinals/distributed/grpc_policy.py
  OVERLAY=true
elif docker run --rm --entrypoint test "$EVAL_IMAGE" -f /workspace/robofinals/robofinals/distributed/grpc_policy.py; then
  ok "Evaluator image supports gRPC; no overlay"
else
  OVERLAY=true
  warn "Evaluator image has no gRPC server; overlaying official code @ $ECM_REPO_COMMIT (UNVERIFIED workaround)"
fi
$HEADLESS || [ -n "${DISPLAY:-}" ] || bad "DISPLAY is not set (use --headless-xvfb or set DISPLAY)"
ok "Preflight passed (layout: $LAYOUT)"

# 2. Network, workspace, X11
$DRY_RUN || docker network inspect "$DOCKER_NET" >/dev/null 2>&1 || run_docker network create "$DOCKER_NET"
$DRY_RUN && run_docker network create "$DOCKER_NET"
$DRY_RUN || mkdir -p "$WORKDIR/eval_result/policy_logs"   # policy_logs: ECM27_LOG_OBS=/logs/<file> writes there
if ! $HEADLESS; then
  warn "Running 'xhost +local:docker' so local containers can use the X server (reverted on exit)"
  $DRY_RUN || { xhost +local:docker >/dev/null && XHOST_SET=true; }
fi

# 3. Start simulator container
if $OVERLAY; then
  REPO="$WORKDIR/ecm2027_sim_track"
  if [ ! -e "$REPO/.git" ]; then
    if $DRY_RUN; then
      warn "Missing $REPO; run scripts/03_build_policy_image.sh first"
    else
      bad "Missing $REPO; run scripts/03_build_policy_image.sh first"
    fi
  else
    HEAD_COMMIT="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || true)"
    if [ "$HEAD_COMMIT" != "$ECM_REPO_COMMIT" ]; then
      warn "Repo $REPO is at ${HEAD_COMMIT:-unknown}, expected $ECM_REPO_COMMIT"
    fi
  fi
  if $DRY_RUN; then
    printf '[DRY] build %s from %s (excluding LFS files)\n' "$WORKDIR/eval_overlay.tar" "$REPO"
  else
    python3 - "$REPO" "$WORKDIR/eval_overlay.tar" <<'PY'
import os, subprocess, sys, tarfile

repo, out_tar = sys.argv[1], sys.argv[2]
tracked = subprocess.check_output(["git", "-C", repo, "ls-files", "-z"])
attrs = subprocess.check_output(
    ["git", "-C", repo, "check-attr", "-z", "--stdin", "filter"],
    input=tracked,
)
parts = attrs.split(b"\x00")
count = 0
with tarfile.open(out_tar, "w") as tf:
    for i in range(0, len(parts) - 2, 3):
        path_b, val_b = parts[i], parts[i + 2]
        if val_b != b"lfs":
            rel = os.fsdecode(path_b)
            tf.add(os.path.join(repo, rel), arcname=rel, recursive=False)
            count += 1
print(f"Packed {count} files into {out_tar}")
PY
  fi
fi

SIM_CMD=(bash scripts/run_eval_env.sh --remote_protocol=grpc --eval_env_config /cfg/chamber_server.json --ipc_host=0.0.0.0 "--ipc_port=$EVAL_PORT" --eval_record_dir /workspace/robofinals/eval_result/episodes)
$WINDOW && SIM_CMD+=(--viz kit)
$HEADLESS && SIM_CMD=(xvfb-run -a "${SIM_CMD[@]}")
# The gRPC evaluator always records episode videos with ffmpeg+libx264 (no off switch); make sure it exists, overlay or not.
SIM_CMD=(bash -c 'set -e; { ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libx264; } || { python -m pip install --no-cache-dir -q imageio-ffmpeg && mkdir -p /tmp/ffbin && ln -sf "$(python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")" /tmp/ffbin/ffmpeg && export PATH="/tmp/ffbin:$PATH"; }; { ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libx264; } || { echo "ERROR: no ffmpeg with libx264 (episode video recording will crash the evaluator)" >&2; exit 1; }; exec "$@"' _ "${SIM_CMD[@]}")
OVERLAY_ARGS=()
if $OVERLAY; then
  OVERLAY_ARGS=(-v "$WORKDIR/eval_overlay.tar:/overlay.tar:ro" -w /workspace/robofinals)
  SIM_CMD=(bash -c 'set -e; tar -xf /overlay.tar -C /workspace/robofinals; python -c "import grpc, google.protobuf" 2>/dev/null || python -m pip install --no-cache-dir "grpcio>=1.60" "protobuf>=5"; python -c "import robofinals.distributed.grpc_policy" ; exec "$@"' _ "${SIM_CMD[@]}")
fi
X_ARGS=()
if ! $HEADLESS; then
  X_ARGS=(-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix)
  XAUTH_FILE="${XAUTHORITY:-$HOME/.Xauthority}"
  if [ -f "$XAUTH_FILE" ]; then
    X_ARGS+=(-e XAUTHORITY=/tmp/.Xauthority -v "$XAUTH_FILE:/tmp/.Xauthority:ro")
  else
    warn "No Xauthority file at $XAUTH_FILE; relying on xhost +local:docker"
  fi
fi
CPU_ARGS=()
[ -n "$EVAL_CPUSET" ] && CPU_ARGS=(--cpuset-cpus "$EVAL_CPUSET")

# Named volume keeps Isaac's compiled-shader cache between runs (Docker seeds it from the image on first use); one per image.
KIT_CACHE_VOL="ecm-kit-cache-$(printf '%s' "$EVAL_IMAGE" | tr -c 'a-zA-Z0-9_.-' '-')"
# The image ENTRYPOINT is /bin/bash, which would turn our command into "bash bash ..."; --entrypoint "" runs SIM_CMD as written.
run_docker run -d --name ecm-simulator --network "$DOCKER_NET" --gpus all "${CPU_ARGS[@]}" "${X_ARGS[@]}" "${OVERLAY_ARGS[@]}" \
  -v "$CONFIG:/cfg/chamber_server.json:ro" -v "$WORKDIR/eval_result:/workspace/robofinals/eval_result" \
  -v "$KIT_CACHE_VOL:/opt/conda/envs/robofinals/lib/python3.12/site-packages/isaacsim/kit/cache" \
  -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES --entrypoint "" "$EVAL_IMAGE" "${SIM_CMD[@]}"

# 4. Wait up to 20 min for simulator readiness
if ! $DRY_RUN; then
  ok "Waiting for ecm-simulator (up to 20m)..."
  ready=false
  for _ in $(seq 1 120); do
    if docker logs ecm-simulator 2>&1 | grep -iEq "listening|serving|ready|${EVAL_PORT}"; then
      ready=true; printf '\n'; break
    fi
    if [ "$(docker inspect -f '{{.State.Running}}' ecm-simulator 2>/dev/null || echo false)" != "true" ]; then
      printf '\n'; docker logs --tail 40 ecm-simulator 2>&1 || true
      bad "ecm-simulator exited before becoming ready"
    fi
    printf '.'; sleep 10
  done
  $ready || bad "Timed out waiting for ecm-simulator"
  ok "ecm-simulator is ready"
fi

# 5. Start policy container in foreground
POLICY_ENV=(-e "ECM27_EVAL_ENDPOINT=ecm-simulator:$EVAL_PORT")
# Forward the policy knobs (ECM27_WHEEL_DEADBAND, ECM27_TEMPORAL_ENSEMBLE, ECM27_TE_M, ...) set on the host.
while IFS='=' read -r name _; do
  [ "$name" != ECM27_EVAL_ENDPOINT ] && POLICY_ENV+=(-e "$name")
done < <(env | grep -E '^ECM27_[A-Z0-9_]+=' || true)
if $DRY_RUN; then
  run_docker run --name ecm-policy --network "$DOCKER_NET" "${POLICY_ENV[@]}" -v "$WORKDIR/eval_result/policy_logs:/logs" "$POLICY_IMAGE"
else
  docker run --name ecm-policy --network "$DOCKER_NET" "${POLICY_ENV[@]}" -v "$WORKDIR/eval_result/policy_logs:/logs" "$POLICY_IMAGE" 2>&1 | tee "$WORKDIR/eval_result/policy.log"
fi
