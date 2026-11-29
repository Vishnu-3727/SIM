#!/usr/bin/env bash
# Usage: scripts/04_run_eval.sh [--config FILE] [--keep] [--headless-xvfb] [--dry-run]
# Runs the official evaluator simulator and policy containers together and collects results.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/.env" ] && set -a && . "$ROOT/.env" && set +a
: "${EVAL_IMAGE:=robofinals:ecm2027-chamber-service-1fd0e3ea9}"
: "${POLICY_IMAGE:=ecm27-bc:v0}"
: "${DOCKER_NET:=ecm-net}"
: "${EVAL_PORT:=50000}"
: "${EVAL_CPUSET:=0-7}"
: "${WORKDIR:=$HOME/sim-work}"

if [ -t 1 ]; then G='\033[32m' Y='\033[33m' R='\033[31m' Z='\033[0m'; else G='' Y='' R='' Z=''; fi
ok()   { printf "${G}[ OK ]${Z} %s\n" "$*"; }
warn() { printf "${Y}[WARN]${Z} %s\n" "$*"; }
bad()  { printf "${R}[FAIL]${Z} %s\n" "$*" >&2; exit 1; }

DRY_RUN=false KEEP=false HEADLESS=false CONFIG="$ROOT/config/chamber_server.json" XHOST_SET=false
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=true; shift ;;
    --keep) KEEP=true; shift ;;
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
$HEADLESS || [ -n "${DISPLAY:-}" ] || bad "DISPLAY is not set (use --headless-xvfb or set DISPLAY)"
ok "Preflight passed (layout: $LAYOUT)"

# 2. Network, workspace, X11
$DRY_RUN || docker network inspect "$DOCKER_NET" >/dev/null 2>&1 || run_docker network create "$DOCKER_NET"
$DRY_RUN && run_docker network create "$DOCKER_NET"
$DRY_RUN || mkdir -p "$WORKDIR/eval_result"
if ! $HEADLESS; then
  warn "Running 'xhost +local:docker' so local containers can use the X server (reverted on exit)"
  $DRY_RUN || { xhost +local:docker >/dev/null && XHOST_SET=true; }
fi

# 3. Start simulator container
SIM_CMD=(bash scripts/run_eval_env.sh --remote_protocol=grpc --eval_env_config /cfg/chamber_server.json --ipc_host=0.0.0.0 "--ipc_port=$EVAL_PORT" --eval_record_dir /workspace/robofinals/eval_result/episodes)
$HEADLESS && SIM_CMD=(xvfb-run -a "${SIM_CMD[@]}")
X_ARGS=()
$HEADLESS || X_ARGS=(-e DISPLAY -e XAUTHORITY=/tmp/.Xauthority -v /tmp/.X11-unix:/tmp/.X11-unix -v "${XAUTHORITY:-$HOME/.Xauthority}:/tmp/.Xauthority:ro")
CPU_ARGS=()
[ -n "$EVAL_CPUSET" ] && CPU_ARGS=(--cpuset-cpus "$EVAL_CPUSET")

run_docker run -d --name ecm-simulator --network "$DOCKER_NET" --gpus all "${CPU_ARGS[@]}" "${X_ARGS[@]}" \
  -v "$CONFIG:/cfg/chamber_server.json:ro" -v "$WORKDIR/eval_result:/workspace/robofinals/eval_result" \
  -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES "$EVAL_IMAGE" "${SIM_CMD[@]}"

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
if $DRY_RUN; then
  run_docker run --name ecm-policy --network "$DOCKER_NET" -e "ECM27_EVAL_ENDPOINT=ecm-simulator:$EVAL_PORT" "$POLICY_IMAGE"
else
  docker run --name ecm-policy --network "$DOCKER_NET" -e "ECM27_EVAL_ENDPOINT=ecm-simulator:$EVAL_PORT" "$POLICY_IMAGE" 2>&1 | tee "$WORKDIR/eval_result/policy.log"
fi
