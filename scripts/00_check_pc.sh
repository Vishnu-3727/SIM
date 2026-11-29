#!/usr/bin/env bash
# scripts/00_check_pc.sh - Read-only preflight audit of the machine for ECM 2027.
# Usage: ./scripts/00_check_pc.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/.env" ] && set -a && . "$ROOT/.env" && set +a
: "${EVAL_IMAGE:=robofinals:ecm2027-chamber-service-1fd0e3ea9}"
: "${EVAL_CPUSET:=0-7}"
: "${WORKDIR:=$HOME/sim-work}"

OK=0; WARN=0; FAIL=0
_c() { [ -t 1 ] && printf '\033[%sm' "$1" || true; }
ok()   { OK=$((OK+1));   printf '%s[ OK ]%s %s\n' "$(_c 32)" "$(_c 0)" "$*"; }
warn() { WARN=$((WARN+1)); printf '%s[WARN]%s %s\n' "$(_c 33)" "$(_c 0)" "$*"; }
bad()  { FAIL=$((FAIL+1)); printf '%s[FAIL]%s %s\n' "$(_c 31)" "$(_c 0)" "$*"; }

os="$(uname -s)" arch="$(uname -m)" distro="unknown"
[ -r /etc/os-release ] && distro="$(. /etc/os-release && echo "${ID:-} ${VERSION_ID:-}")"
if [ "$os" != "Linux" ] || [ "$arch" != "x86_64" ]; then
  bad "OS: $os $arch (requires Linux x86_64)"
elif [ "$distro" = "ubuntu 22.04" ] || [ "$distro" = "ubuntu 24.04" ]; then
  ok "OS: $os $arch ($distro)"
else
  warn "OS: $os $arch ($distro; expected Ubuntu 22.04 or 24.04)"
fi

if gpu="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits 2>/dev/null | head -n1)" && [ -n "$gpu" ]; then
  IFS=',' read -r gname gvram gdrv <<<"$gpu"
  gvram="${gvram// /}"; gdrv="${gdrv// /}"
  if [ "${gvram%.*}" -lt 15500 ] 2>/dev/null; then
    bad "GPU: $gname (${gvram} MiB < 15500 MiB minimum, driver $gdrv)"
  elif [ "${gdrv%%.*}" -lt 580 ] 2>/dev/null; then
    warn "GPU: $gname (${gvram} MiB, driver $gdrv < 580; tested 580.95.05)"
  else
    ok "GPU: $gname (${gvram} MiB, driver $gdrv)"
  fi
else
  bad "GPU: nvidia-smi failed or no NVIDIA GPU found"
fi

mem_gb=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1048576 ))
if [ "$mem_gb" -lt 30 ]; then bad "RAM: ${mem_gb} GiB (< 30 GiB; minimum 32 GB)"
elif [ "$mem_gb" -lt 60 ]; then warn "RAM: ${mem_gb} GiB (< 60 GiB; minimum 32 GB)"
else ok "RAM: ${mem_gb} GiB"; fi

p="$WORKDIR"; while [ ! -e "$p" ] && [ "$p" != "/" ]; do p="$(dirname "$p")"; done
disk_gb="$(df -BG --output=avail "$p" | tail -n1 | tr -dc '0-9')"
[ "${disk_gb:-0}" -lt 100 ] && bad "Disk ($p): ${disk_gb:-0} GB free (< 100 GB)" || ok "Disk ($p): ${disk_gb} GB free"

cpus="$(nproc)"
[ "$cpus" -lt 8 ] && warn "CPU: $cpus cores (< 8; EVAL_CPUSET=$EVAL_CPUSET needs 0-7, else set EVAL_CPUSET= in .env)" || ok "CPU: $cpus cores"

docker_ok=0
if ! command -v docker >/dev/null 2>&1; then
  bad "Docker: not installed"
else
  if dinfo="$(docker info 2>/dev/null)"; then
    docker_ok=1
    ok "Docker: accessible without sudo"
  else
    warn "Docker: installed, but 'docker info' failed without sudo (user not in docker group)"
    dinfo="$(sudo -n docker info 2>/dev/null || true)"
  fi
  if printf '%s' "$dinfo" | grep -qi 'nvidia' || command -v nvidia-ctk >/dev/null 2>&1; then
    ok "NVIDIA Container Toolkit: nvidia runtime or nvidia-ctk present"
  else
    bad "NVIDIA Container Toolkit: missing ('nvidia' runtime not in docker info and no nvidia-ctk)"
  fi
  root_dir="$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || sudo -n docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)"
  p="$root_dir"; while [ ! -e "$p" ] && [ "$p" != "/" ]; do p="$(dirname "$p")"; done
  ddisk_gb="$(df -BG --output=avail "$p" 2>/dev/null | tail -n1 | tr -dc '0-9' || true)"
  if docker image inspect "$EVAL_IMAGE" >/dev/null 2>&1 || sudo -n docker image inspect "$EVAL_IMAGE" >/dev/null 2>&1; then
    ok "Docker data dir ($root_dir): ${ddisk_gb:-0} GB free (evaluator image already loaded)"
  elif [ "${ddisk_gb:-0}" -lt 60 ]; then
    bad "Docker data dir ($root_dir): ${ddisk_gb:-0} GB free (< 60 GB needed for the 53 GB evaluator image; see PC_SETUP.md 'Move Docker data')"
  else
    ok "Docker data dir ($root_dir): ${ddisk_gb:-0} GB free"
  fi
fi

if [ "$docker_ok" -eq 1 ]; then
  if docker image inspect "$EVAL_IMAGE" >/dev/null 2>&1; then
    if out="$(docker run --rm --gpus all --entrypoint nvidia-smi "$EVAL_IMAGE" -L 2>/dev/null | head -n1)" && [ -n "$out" ]; then
      ok "Docker GPU: $out"
    else
      bad "Docker GPU: failed running nvidia-smi inside $EVAL_IMAGE"
    fi
  else
    ok "Docker GPU: skipped ($EVAL_IMAGE not loaded yet)"
  fi
else
  warn "Docker GPU: skipped (docker not usable without sudo)"
fi

if [ -n "${DISPLAY:-}" ] && { xdpyinfo >/dev/null 2>&1 || [ -d /tmp/.X11-unix ]; }; then
  ok "X11: DISPLAY=$DISPLAY"
else
  warn "X11: DISPLAY/socket missing (evaluator README says headless is not validated)"
fi

for cmd in git curl; do
  command -v "$cmd" >/dev/null 2>&1 && ok "$cmd: $(command -v "$cmd")" || bad "$cmd: not found"
done
if command -v python3 >/dev/null 2>&1; then
  pyver="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' && ok "python3: $pyver" || bad "python3: $pyver (< 3.10 required)"
  python3 -c 'import venv' 2>/dev/null && ok "python3-venv: importable" || bad "python3-venv: not importable"
else
  bad "python3: not found"
fi

if command -v curl >/dev/null 2>&1 && code="$(curl -sI --max-time 8 -o /dev/null -w '%{http_code}' https://huggingface.co)" && [ "$code" != "000" ]; then
  ok "HTTPS huggingface.co: reachable (HTTP $code)"
else
  bad "HTTPS huggingface.co: unreachable"
fi

printf 'Summary: %d ok, %d warn, %d fail\n' "$OK" "$WARN" "$FAIL"
[ "$FAIL" -eq 0 ]
