#!/usr/bin/env bash
# Usage: scripts/01_install_prereqs.sh [--dry-run] [-y]
# Checks NVIDIA driver and installs missing apt, Docker, and NVIDIA Container Toolkit prereqs.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/.env" ] && set -a && . "$ROOT/.env" && set +a

if [ -t 1 ]; then
  C_G='\033[0;32m' C_Y='\033[0;33m' C_R='\033[0;31m' C_0='\033[0m'
else
  C_G='' C_Y='' C_R='' C_0=''
fi
ok()   { printf "${C_G}[ OK ]${C_0} %s\n" "$*"; }
warn() { printf "${C_Y}[WARN]${C_0} %s\n" "$*"; }
bad()  { printf "${C_R}[FAIL]${C_0} %s\n" "$*" >&2; }

DRY_RUN=false
YES=false
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=true ;;
    -y|--yes)  YES=true ;;
    *) bad "Unknown option: $arg"; exit 2 ;;
  esac
done

run() {
  printf '+ %s\n' "$*"
  [ "$DRY_RUN" = true ] && return 0
  "$@"
}

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  bad "nvidia-smi missing or failed; install the NVIDIA driver (>= 580) with Ubuntu's ubuntu-drivers or the .run installer, reboot, then re-run"
  exit 1
fi
ok "NVIDIA driver present"

APT_PKGS=(git git-lfs curl ca-certificates gnupg python3 python3-venv python3-pip xauth x11-xserver-utils x11-utils)
MISSING_PKGS=()
for p in "${APT_PKGS[@]}"; do
  dpkg -s "$p" >/dev/null 2>&1 || MISSING_PKGS+=("$p")
done
NEED_LFS_INIT=false
git config --global --get filter.lfs.process >/dev/null 2>&1 || NEED_LFS_INIT=true
NEED_DOCKER=false
command -v docker >/dev/null 2>&1 || NEED_DOCKER=true
NEED_DOCKER_GRP=false
id -nG "$USER" 2>/dev/null | grep -qw docker || NEED_DOCKER_GRP=true
NEED_CTK=false
command -v nvidia-ctk >/dev/null 2>&1 || NEED_CTK=true

echo "Plan:"
[ ${#MISSING_PKGS[@]} -gt 0 ] && echo "  - Install apt packages: ${MISSING_PKGS[*]}" || ok "apt packages already installed"
[ "$NEED_LFS_INIT" = true ] && echo "  - Configure git-lfs (git lfs install --skip-repo)" || ok "git-lfs already configured"
[ "$NEED_DOCKER" = true ] && echo "  - Install and start docker.io" || ok "Docker already installed"
[ "$NEED_DOCKER_GRP" = true ] && echo "  - Add $USER to docker group" || ok "$USER already in docker group"
[ "$NEED_CTK" = true ] && echo "  - Install and configure nvidia-container-toolkit" || ok "nvidia-ctk already installed"
echo "  - Verify Docker NVIDIA runtime"

if [ "$DRY_RUN" = false ] && [ "$YES" = false ]; then
  read -r -p "Proceed? [y/N] " ans
  [[ "$ans" =~ ^[Yy]$ ]] || { warn "Aborted."; exit 0; }
fi

if [ ${#MISSING_PKGS[@]} -gt 0 ]; then
  run sudo apt-get update
  run sudo apt-get install -y "${MISSING_PKGS[@]}"
fi
if [ "$NEED_LFS_INIT" = true ]; then
  run git lfs install --skip-repo
fi
if [ "$NEED_DOCKER" = true ]; then
  [ ${#MISSING_PKGS[@]} -eq 0 ] && run sudo apt-get update
  run sudo apt-get install -y docker.io
  run sudo systemctl enable --now docker
fi
if [ "$NEED_DOCKER_GRP" = true ]; then
  run sudo usermod -aG docker "$USER"
  warn "Added $USER to docker group; log out/in or run 'newgrp docker'"
fi
if [ "$NEED_CTK" = true ]; then
  run bash -c 'curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg'
  run bash -c "curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null"
  run sudo apt-get update
  run sudo apt-get install -y nvidia-container-toolkit
  run sudo nvidia-ctk runtime configure --runtime=docker
  run sudo systemctl restart docker
fi

if [ "$DRY_RUN" = true ]; then
  run bash -c 'docker info | grep -i nvidia'
else
  info_out=$( (docker info 2>/dev/null || sudo docker info 2>/dev/null) | grep -i nvidia || true )
  if [ -n "$info_out" ]; then
    ok "Docker NVIDIA runtime: $info_out"
  else
    bad "NVIDIA runtime not found in 'docker info'"
    exit 1
  fi
fi
