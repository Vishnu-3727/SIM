#!/usr/bin/env bash
# One command: fresh Ubuntu 22.04/24.04 PC (NVIDIA driver >= 580 already installed) -> evaluator + policy images ready.
# Usage: ./setup.sh [-y]   (safe to re-run; -y skips the install confirmation)
set -euo pipefail

if [[ ${EUID} -eq 0 ]]; then
  echo "Do not run setup.sh as root; run as your normal user (it will use sudo when needed)." >&2
  exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Created .env from .env.example"
fi

echo "== step 1/5: initial PC audit =="
if ! "$ROOT/scripts/00_check_pc.sh"; then
  echo "audit has FAILs; continuing - step 01 fixes Docker/toolkit ones"
fi

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  echo "Error: NVIDIA driver (>= 580) must be installed first. See docs/PC_SETUP.md step 3." >&2
  exit 1
fi

echo "== step 2/5: install prerequisites =="
"$ROOT/scripts/01_install_prereqs.sh" "$@"

run_with_docker() {
  local script="$1"
  if docker info >/dev/null 2>&1; then
    "$script"
  elif ! sg docker -c "$(printf '%q' "$script")"; then
    echo "Docker group not active yet. Log out and back in, then re-run ./setup.sh (it is safe to re-run)." >&2
    exit 1
  fi
}

echo "== step 3/5: fetch evaluator image =="
run_with_docker "$ROOT/scripts/02_fetch_evaluator_image.sh"

echo "== step 4/5: build policy image =="
run_with_docker "$ROOT/scripts/03_build_policy_image.sh"

echo "== step 5/5: final PC audit =="
run_with_docker "$ROOT/scripts/00_check_pc.sh"
echo "Setup done. Start the simulator + policy with: ./scripts/04_run_eval.sh"
