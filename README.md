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

## Quick path (once the PC has an NVIDIA driver >= 580)
```bash
git clone <this repo> SIM && cd SIM
cp .env.example .env            # set WORKDIR to a disk with >= 100 GB free
./scripts/00_check_pc.sh        # read-only audit; fix every [FAIL]
./scripts/01_install_prereqs.sh --dry-run   # then without --dry-run; log out/in afterwards
./scripts/02_fetch_evaluator_image.sh       # ~15 GB download, sha256-verified, loads ~53 GB image
./scripts/03_build_policy_image.sh          # builds ecm27-bc:v5 from ./policy (offline smoke test included)
./scripts/04_run_eval.sh                    # simulator + policy; Ctrl+C to stop; results in $WORKDIR/eval_result
```

## Layout
```
scripts/   00 check · 01 install prereqs · 02 fetch evaluator image · 03 build policy image · 04 run
config/    chamber_server.json  (evaluator scene/device/num_envs — edit here)
policy/    Dockerfile, policy_bc.py (gRPC client), bc_model.py, model.pt (v4 weights, 4 MB)
train/     prep_cache.py, train_bc.py, ecm_dataset.py, ecm_data.py (chunked dataset downloader), manifest.json
tools/     mock_eval.py (fake evaluator, no simulator) · episode_preview.sh (recorded episode → one video) · demo_compare.py (policy vs demo video)
.env.example   every tunable, with defaults
```

## Status (honest)
- Verified on the laptop: all scripts lint clean (shellcheck); `00` correctly rejects the laptop; `01`/`04` dry-run;
  `02 --check` reaches Hugging Face; `03` builds the pinned policy image and passes an offline smoke test;
  the policy image passes the mock evaluator.
- **NOT verified (needs the PC):** loading the 15 GB evaluator image, starting the simulator, a full policy episode,
  and the readiness log pattern in `04`. See "Unverified" in [docs/RUN_GUIDE.md](docs/RUN_GUIDE.md).
- **Known issue:** the only public evaluator image (`1fd0e3ea9`) is older than the gRPC interface our policy uses.
  `04` detects this and overlays the newer official code into the simulator container — a workaround, untested
  until the image is loaded on the PC. If `04` fails at startup, send `$WORKDIR/eval_result/simulator.log` back.
- Image `ecm27-bc:v5` = v5 weights (Kaggle, all 373 episodes, every 8th frame; wheel/roller angles and gripper joints hidden
  from the model) + wheel deadband + arm targets kept inside the demos' range. **Ran in the real simulator on the laptop
  (2026-11-30): 1/13** (lid lifted at 22.5 s, gripper closes, stays at the chamber ~4 min, then a bad burst tipped it over;
  the range clamp now blocks that burst). Earlier models: v4 0/13 (used wheel angles as a clock), v4 patched 1/13 then fell.
  A baseline, not a tuned competition policy; held-out step-0 action error 0.041 (v4 0.041, v2 0.043, predict-the-mean 0.177).

Deadline: **2026-12-30 12:00 Singapore time** · max 5 submissions · official repo:
https://github.com/rocochallenge/ecm2027_sim_track (pinned commit in `.env.example`).
