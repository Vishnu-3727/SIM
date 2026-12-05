# SIM — run the ECM 2027 evaluator + our policy on a Linux GPU PC

Everything needed to take a fresh Linux PC to "official ECM Chamber Service simulator running, our
policy playing against it". Built for team ECM-197 (Singapore Embodied AI Challenge for Manufacturing).

**Why this exists.** The laptop (RTX 4060 Laptop, 8 GB VRAM, 15 GB RAM) cannot run Isaac Sim — NVIDIA's own
compatibility checker fails it. The friend's PC can. The laptop does dev/packaging; the PC does simulation.

## Read in this order
| Step | File | What |
|---|---|---|
| 1 | [docs/PC_SETUP.md](docs/PC_SETUP.md) | **Install guide** — what to install first, in order, with the script for each step |
| 2 | [docs/RUN_GUIDE.md](docs/RUN_GUIDE.md) | **Run guide** — start the simulator + policy, read results, swap policies, train more |

## Quick path (one command, once the PC has an NVIDIA driver >= 580)
```bash
git clone https://github.com/Vishnu-3727/SIM.git && cd SIM && ./setup.sh
```
No git? On GitHub click **Code → Download ZIP**, unzip, open a terminal in the folder, run `./setup.sh`.

`setup.sh` runs the steps below in order and is safe to re-run: audit → install Docker + NVIDIA Container Toolkit
(asks for sudo; `-y` skips the confirmation) → download + verify + load the evaluator image (~15 GB download, ~53 GB loaded)
→ build our policy image `ecm27-bc:v11` → final audit. Then start a run with `./scripts/04_run_eval.sh` (Ctrl+C stops it;
results in `$WORKDIR/eval_result`). To put the work files on another disk, edit `WORKDIR` in `.env` (created on the first run).

Same thing step by step: `00_check_pc.sh` → `01_install_prereqs.sh` (log out/in afterwards) → `02_fetch_evaluator_image.sh`
→ `03_build_policy_image.sh` → `04_run_eval.sh`, explained in [docs/PC_SETUP.md](docs/PC_SETUP.md).

## Which Linux? (Isaac Sim 6.0.1, the version the competition pins)
The simulator is Isaac Sim **6.0.1** (`isaacsim==6.0.1.0` in the official repo), shipped inside the evaluator Docker image,
which is itself Ubuntu 24.04 (linux/amd64). The host only needs the NVIDIA driver, Docker and the NVIDIA Container Toolkit.

| Host OS (x86_64) | Isaac Sim 6.0 support | NVIDIA Container Toolkit | This repo's scripts |
|---|---|---|---|
| **Ubuntu 24.04 LTS** | official | tested | **yes (recommended)** |
| **Ubuntu 22.04 LTS** | official | tested | **yes** |
| Ubuntu 26.04 | not listed | tested | probably; `00` warns |
| Debian 11 / other Debian-based (Mint, Pop!_OS) | not listed | Debian 11 tested, others "should work" (apt) | probably (apt-based); `00` warns |
| RHEL 8/9/10, Rocky 9, CentOS 8, Fedora, Amazon Linux | not listed | tested (dnf) | no: `01` uses apt; install Docker + toolkit by hand, then run `02`–`04` |
| openSUSE / SLES 15 | not listed | tested (zypper) | no, same as above |
| Windows 11 | official (native install, not this Docker setup) | — | no (the Isaac Sim container is Linux-only) |
| Windows 10, macOS, WSL2 | not supported | — | no |

Only Ubuntu 22.04 and 24.04 are officially supported for Isaac Sim 6.0. Anything else may work because the simulator
runs inside the Ubuntu container, but it hasn't been tested.
NVIDIA's requirements for 6.0: driver **580.95.05** (the version it was tested with), GPU with RT cores (GeForce RTX 4080 minimum,
**16 GB VRAM**; A100/H100 are not supported), **32 GB RAM** (64 GB good), 4+ cores (8 good), 50 GB+ SSD (this setup needs ≈100 GB
plus ≈60 GB in Docker's folder). Sources: docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/requirements.html and
docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/supported-platforms.html (checked 2026-12-05).

## Layout
```
setup.sh   one command: runs 00 → 01 → 02 → 03 → 00
scripts/   00 check · 01 install prereqs · 02 fetch evaluator image · 03 build policy image · 04 run
config/    chamber_server.json  (evaluator scene/device/num_envs — edit here)
policy/    Dockerfile, policy_bc.py (gRPC client), bc_model.py, model.pt (v11 weights, 6 MB)
train/     prep_cache.py, train_bc.py, ecm_dataset.py, ecm_data.py (chunked dataset downloader), manifest.json
tools/     mock_eval.py (fake evaluator, no simulator) · episode_preview.sh (recorded episode → one video) · demo_compare.py (policy vs demo video)
.env.example   every tunable, with defaults
```

## Status (honest)
- Verified on the laptop: all scripts lint clean (shellcheck); `00` correctly rejects the laptop; `01`/`04` dry-run;
  `02 --check` reaches Hugging Face; `03` builds the pinned policy image and passes an offline smoke test;
  the policy image passes the mock evaluator.
- Since verified on the laptop with the real evaluator image (it runs there, slowly): image load, simulator start,
  full policy episodes, and the old-image gRPC overlay in `04`. Not yet run on the friend's PC.
- Image `ecm27-bc:v11` = v11 weights (`policy/model.pt`, Kaggle, all 373 episodes; spatial-softmax pooling, extra training weight
  on the first 16 s lid push; arm state hidden) + a base approach assist that parks the robot square to the chamber
  (on by default; `ECM27_APPROACH=0` turns it off). **Simulator, 2026-12-03/05:** 45 s episodes 2, 2, 2 points (lid stable open every
  time at 11–14 s); 120 s episodes 3, 2, 1 (one part lift at 16 s, then dropped). Out of 13 points; current best, not final.

Deadline: **2026-12-30 12:00 Singapore time** · max 5 submissions · official repo:
https://github.com/rocochallenge/ecm2027_sim_track (pinned commit in `.env.example`).
