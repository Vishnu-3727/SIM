# PC setup — what to install first, in order

Target: the friend's Linux PC. Time: about 1.5 hours, mostly downloads. Needs `sudo` once (step 4).
Nothing here touches the NVIDIA driver, and no password is ever stored in a file.

## 0. Requirements (from NVIDIA's Isaac Sim 6.0 page + the ECM image README)
| Item | Minimum | Notes |
|---|---|---|
| OS | Ubuntu 22.04 / 24.04, x86_64 | The ECM installer and image are Linux-only. WSL2 is **not documented** by NVIDIA or ECM — don't use it for the simulator. |
| GPU | RTX 4080-class, **16 GB VRAM** | RTX 5080 = "good". RTX 5060 Ti 16 GB meets VRAM but is not on NVIDIA's named list: unverified. |
| RAM | 32 GB (64 GB good) | |
| CPU | 8+ cores | The verified ECM run pinned CPUs 0-7 (`EVAL_CPUSET` in `.env`). |
| Disk | 100 GB free | 15 GB archive + ~53 GB loaded image + results. |
| Driver | NVIDIA >= 580 | NVIDIA tested 580.95.05 (Linux). |
| Display | X11 session (or xvfb) | The ECM image was verified with X11; headless is **not validated**. |
| Network | HTTPS to huggingface.co, docker/pypi, nvidia.github.io | The simulator itself needs internet for some Isaac assets on first run. |

Ask the friend for: sudo access for ~10 minutes, a user account in the `docker` group (step 4 does it), and a
reboot-free time slot. If their PC currently boots Windows only, a Linux install (dual boot) is a prerequisite.

## 1. Get this repo onto the PC
```bash
git clone <repo-url> SIM && cd SIM        # or copy the folder on a USB stick
cp .env.example .env
```
Edit `.env`: set `WORKDIR` to a disk with >= 100 GB free (default `~/sim-work`). Leave the rest.

## 2. Audit the machine (read-only)
```bash
./scripts/00_check_pc.sh
```
It prints `[ OK ]`/`[WARN]`/`[FAIL]` for OS, GPU/VRAM, RAM, disk, CPU cores, Docker, NVIDIA Container Toolkit,
X11, git/python, and Hugging Face reachability. **Stop here if GPU/RAM/disk fail** — nothing below fixes those.
At this point the only expected FAIL is "NVIDIA Container Toolkit missing" (and Docker if not installed).

## 3. NVIDIA driver (manual — the scripts deliberately never change drivers)
If `nvidia-smi` already works with a driver >= 580, skip. Otherwise:
```bash
ubuntu-drivers devices && sudo ubuntu-drivers install     # or NVIDIA's .run installer
sudo reboot
```
Verify with `nvidia-smi` (shows the GPU, VRAM and driver version).

## 4. Install the prerequisites
```bash
./scripts/01_install_prereqs.sh --dry-run     # prints every command it would run; changes nothing
./scripts/01_install_prereqs.sh               # shows the plan, asks "Proceed? [y/N]"
```
Installs (only what is missing): `git git-lfs curl ca-certificates gnupg python3 python3-venv python3-pip xauth x11-utils`,
Docker (`docker.io` from Ubuntu), adds you to the `docker` group, and the **NVIDIA Container Toolkit** (official
NVIDIA apt repo, `nvidia-ctk runtime configure --runtime=docker`, docker restart). Finally it checks that
`docker info` lists the `nvidia` runtime.
**Then log out and back in** (or `newgrp docker`) so the docker group applies. Re-run step 2: everything should be `[ OK ]`.

## 5. Download and load the official evaluator image
```bash
./scripts/02_fetch_evaluator_image.sh --check   # lists the 15 GB archive, checks disk, downloads nothing
./scripts/02_fetch_evaluator_image.sh           # download (resumable) -> sha256 check -> docker load
```
- Source: Hugging Face `rocochallenge2025/ecm2027_sim_data`, folder `docker/chamber_service/1fd0e3ea9/`.
- The script **refuses to continue on a sha256 mismatch** (expected `f8973cdc…6a69`) — delete the file and re-download;
  never skip the check.
- It is a `docker save` archive, so it is loaded with `docker load` (not `docker import`).
- Optional: set `HF_TOKEN` in `.env` for faster downloads.

## 6. Build our policy image
```bash
./scripts/03_build_policy_image.sh          # add --save to also write a .tar + sha256 for delivery
```
Clones the official repo at the pinned commit (no LFS), copies the 4 files the gRPC client needs, builds
`ecm27-bc:v0` (CPU torch, ~1.7 GB), and runs an **offline** smoke test (`--network none`).

## 7. Run it → [RUN_GUIDE.md](RUN_GUIDE.md)

## Troubleshooting
| Symptom | Fix |
|---|---|
| `permission denied ... docker.sock` | Not in the docker group yet: log out/in or `newgrp docker`. |
| `could not select device driver "" with capabilities: [[gpu]]` | NVIDIA Container Toolkit not configured: rerun step 4, check `docker info | grep -i nvidia`. |
| `nvidia-smi` fails | Driver problem (Secure Boot/MOK enrollment is the usual cause on laptops/desktops): fix before anything else. |
| `[FAIL] Disk` | Point `WORKDIR` at a bigger disk in `.env`. |
| sha256 mismatch | Delete `$WORKDIR/hf/docker/...` file, rerun `02`. Do not bypass. |
| Download stalls | Re-run `02` — `snapshot_download` resumes. |
| pip hash mismatch (anywhere) | Transient corrupted download: clear that wheel/cache and retry. Never disable hash checking. |
