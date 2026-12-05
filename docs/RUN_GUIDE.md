# Run guide — simulator + policy

Prerequisite: [PC_SETUP.md](PC_SETUP.md) steps 1-6 done (both Docker images present).

## 1. Start an evaluation
```bash
./scripts/04_run_eval.sh --dry-run     # prints every docker command first (recommended once)
./scripts/04_run_eval.sh               # real run
```
What it does, in order:
1. **Preflight** — Docker works; both images exist; the scene file named in `config/chamber_server.json` exists *inside*
   the evaluator image; `DISPLAY` is set.
   **gRPC check:** if the image lacks `robofinals/distributed/grpc_policy.py` (true for the current public image `1fd0e3ea9`,
   which predates the gRPC interface, `--eval_env_config` and 13-point scoring), `04` packs the non-LFS files of the official
   repo checked out by `03` into `$WORKDIR/eval_overlay.tar` and unpacks it over `/workspace/robofinals` inside the
   (throwaway) simulator container, installing `grpcio`/`protobuf` there if missing (needs internet). Run `03` before `04`.
2. Creates the docker network (`ecm-net`) and `$WORKDIR/eval_result/`; runs `xhost +local:docker` (reverted on exit) so the
   container can draw on your X server.
3. Starts the **simulator** container `ecm-simulator` (`--gpus all`, CPUs `EVAL_CPUSET`, X11 socket, config mounted read-only) running
   `scripts/run_eval_env.sh --remote_protocol=grpc --eval_env_config … --ipc_host=0.0.0.0 --ipc_port=50000 --eval_record_dir …`.
4. Waits up to 20 minutes for readiness (first start compiles shaders/loads assets — slow is normal).
5. Starts our **policy** container `ecm-policy` on the same network with `ECM27_EVAL_ENDPOINT=ecm-simulator:50000`. It connects as a
   gRPC client, receives observations, returns actions. This is exactly how the organisers run submitted images.
6. **Stop with Ctrl+C.** The script stops/removes both containers, reverts xhost, and saves `simulator.log`.

Flags: `--keep` (leave containers for inspection) · `--config FILE` · `--headless-xvfb` (wraps the simulator in `xvfb-run -a`; unvalidated).

## 2. Results
```
$WORKDIR/eval_result/episodes/     per-episode records written by the evaluator (scores, recordings)
$WORKDIR/eval_result/simulator.log evaluator output
$WORKDIR/eval_result/policy.log    our policy's output
```
Scoring (organisers' rules): max **13 points** per episode — lid lift/stabilise 2, remove & store old part 2, pick up sponge & wipe five
surfaces 6, install replacement 2, close lid 1; each point at most once, stages in order. Episode limit: 900 s of simulation time.

### Watching the robot
- **Live:** run `04` from the "Ubuntu on Xorg" desktop session; the Isaac Sim window opens and shows the robot under our policy.
- **Recorded:** the evaluator saves three camera videos per episode in
  `eval_result/episodes/<run>/env_XXXX/episode_XXXXXX/{first_person,left_hand,right_hand}_camera_rgb.mp4` (+ `manifest.json`,
  `events.jsonl`). To send them back, make one small video per episode (needs `sudo apt install ffmpeg` on the host):
  ```bash
  tools/episode_preview.sh $WORKDIR/eval_result/episodes      # writes ./previews/env_0000_episode_000000_preview.mp4 ...
  ```
  These are root-owned (written by the simulator container); that's why the previews go to `./previews`, not next to them.
- **Laptop, no simulator:** `tools/demo_compare.py` plays a recorded demo next to plots of what the policy predicts vs what the
  human commanded (uses the training data and `train/` code; GPU optional):
  ```bash
  python tools/demo_compare.py --episode ~/ecm_data/store/Roco_ChamberTask_LeRobot_v30/batch3/ChamberServiceTask_1794021324956217
  ```
  That is **not** a simulation: the robot in the video follows the human's commands; only the plots show the policy.

## 3. Tuning the simulator (`config/chamber_server.json`)
| Key | Default | Notes |
|---|---|---|
| `num_envs` | 1 | Parallel environments. The policy handles any N. Raise only if VRAM allows; protocol max is 27. |
| `device` | `cpu` | The ECM example value. Try `cuda:0` if you want GPU physics — **unverified**; change one thing at a time. |
| `seed` | 42 | |
| `layout` | `/workspace/robofinals/.../scene04_1.usd` | Path *inside the image*; `04` checks it exists. `SceneWithBackgroud/scene04_1.usd` exists only in newer images (its USD files are LFS, so the overlay cannot add it). |

### Policy knob: wheel deadband
The policy sends legacy 20-dim actions, whose wheel values bypass the simulator's base smoothing. Small predicted wheel values would
make the base creep while it should stand still, so `policy_bc.py` zeroes the wheels when their mean |value| < `ECM27_WHEEL_DEADBAND`
(default **0.08**: on held-out demos it cut still-frame creep 74% and changed moving-frame error by +0.7%). Try another value for one run
without rebuilding: `ECM27_WHEEL_DEADBAND=0.12 ./scripts/04_run_eval.sh` (0 disables it). **Watch for:** the base drifting while the arms
work (raise it) or the robot refusing to drive to the table (lower it). Report which value looked best.

## 4. Test a policy WITHOUT the simulator (any machine, incl. the laptop)
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install grpcio==1.85.3 protobuf==7.36.2 numpy==2.3.1
ECM_REPO=~/sim-work/ecm2027_sim_track python tools/mock_eval.py   # = $WORKDIR from .env --port 50000 --envs 4 &
docker run --rm --network host -e ECM27_EVAL_ENDPOINT=127.0.0.1:50000 ecm27-bc:v11
```
The mock sends correctly shaped random observations and validates every action (size, finite, quaternion, range). It ends with
`PASS`/`FAIL`. It proves the *interface*, not that the policy is any good.

## 5. Replace the policy / train more
- New weights: put `model.pt` in `policy/`, bump `POLICY_IMAGE` in `.env` (e.g. `ecm27-bc:v12`), run `03`, then `04`.
- New architecture: keep `policy_bc.py`'s main loop unchanged; change `bc_model.py` + `LearnedPolicy`. Always output the **20-dim legacy
  action** if trained on this dataset (never truncate to 19).
- Training data (Hugging Face, 2.17 TB total, ~520 GB are duplicate copies): cut into chunks of <= 95 GB.
  ```bash
  python3 -m venv .venv-train && . .venv-train/bin/activate
  pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
  pip install numpy==2.3.1 pandas pyarrow av opencv-python-headless huggingface_hub
  python train/ecm_data.py fetch p0-lerobot ~/ecm_data/store      # 13.4 GB, 373 episodes, training-ready
  python train/prep_cache.py --root ~/ecm_data/store/Roco_ChamberTask_LeRobot_v30 --out ~/ecm_data/cache --episodes 72 --stride 8
  python train/train_bc.py --cache ~/ecm_data/cache --minutes 15 --out ckpt/bc.pt
  ```
  `train/manifest.json` lists every chunk (`p0-lerobot`, `p1-evalimage-batch2`, `raw-b1-01…`, `tar-b3-01…`, `tar-b4-01…`).
  **2026-11-29: the organisers deleted the raw `Roco/batch*` and `Roco/ChamberServiceTask` files**, so `p1-*` and `raw-b1-*` now
  download nothing; `p0-lerobot` (the LeRobot training set) is intact.
  On an 8 GB laptop GPU keep to <= ~45k cached frames. For more data add `--data_device cpu` (frames stay in RAM, batches
  go to the GPU; all 373 episodes at stride 8 is ~15.7 GB of RAM). GPUs without bf16 (T4, P100) use fp16 automatically.
  v0 (72 episodes, stride 8, 15 min) overfit after ~5 min. v1 (all 373 episodes, `--stride 24`, 30 min, `cache_all24`) was the
  first full-data model; v2 = v1 + quaternion-sign canonicalisation (default in `train_bc.py`; `--no_quat_canon` turns it off).
  v4 = same code, all 373 episodes at `--stride 8`, 150 min on a Kaggle T4 (`--data_device cpu`).
  v5 (shipped `policy/model.pt`) = v4 setup + `--ignore_gripper_state`, and wheel/roller angles ignored (now the default):
  44 of the 77 joints are wheel/roller angles that wrap at +-2pi; v4 used them as a clock (random wheel angles -> held-out
  error 0.041 -> 0.748) and scored 0/13 in the simulator. Hiding the gripper joints stops it copying "gripper open".
  Compare checkpoints fairly (raw action units, held-out episodes) with
  `python train/compare_ckpts.py --cache <cache> --exclude_dir <cache a model trained on> --ckpt a.pt b.pt`:
  step-0 MAE v0 0.078 · v1 0.053 · v2 0.043 · v4 0.041 · v5 0.041 · predict-the-mean 0.177 (30 held-out episodes, quaternions scored
  sign-invariantly; v4 vs v2: arms equal, gripper 0.038 vs 0.048, base 0.098 vs 0.103). Stride 8 without the quaternion fix
  scored 0.050, so the fix matters more than 3x the data.
  Why the fix: the demos store quaternions with w >= 0, so the sign flips when w ~ 0 and the model averaged q and -q toward zero
  (4% of v1's predicted arm orientations had norm < 0.5). Flipping targets to each arm's reference hemisphere removed that (v2: 0%).

## 6. Submitting to the organisers
Per the README: a Linux amd64 image whose default entrypoint starts the client with no arguments; weights and deps inside; must run without
internet. Export with `./scripts/03_build_policy_image.sh --save` (writes the `.tar` and prints its sha256) and use the official
submission form. Limit: 5 submissions, deadline 2026-12-30 12:00 SGT. **Don't spend one on an unverified policy** — run it through step 1 first.

The README asks for the image's CPU, GPU and GPU-memory requirements. Measured for `ecm27-bc:v5` (laptop, `--cpus 4`, `--network none`):

| Item | Value |
|---|---|
| GPU | **none** (CPU-only PyTorch) |
| CPU | 4 threads (`torch.set_num_threads(4)`) |
| RAM | ~0.3 GB peak RSS (reserve 1 GB) |
| Latency per `Step` | ~2 ms (1 env) · 5.5 ms (4 envs) · 11 ms (8 envs) |
| Image size | 1.71 GB |
| Network | none needed (runs with `--network none` apart from the evaluator endpoint) |

## Unverified (read before trusting)
- The gRPC overlay in `04` (newer official code on the old `1fd0e3ea9` image runtime) has never run. If it fails, the fix is an
  updated evaluator image from the organisers, not more patching.
- The evaluator image has never been loaded or run by us. Everything in `04` follows the ECM README and the image README, but the
  readiness pattern (`listening|serving|ready|50000`) is a guess and is deliberately loose; the policy container waits for the server
  anyway, so a false positive is harmless.
- `device: cpu` with `--gpus all`, `--cpuset-cpus 0-7`, and X11 are copied from the image README's "verified configuration"; other
  setups (headless, other GPUs, `cuda:0`) are untested.
- The recorded dataset is 30 fps; the simulator control step is 0.02 s. The relationship is unknown and can break a policy that trains well.
- The policy uses only the first action of an 8-step prediction; no temporal smoothing.
- The evaluator README states a full 900 s rollout and sustained stability were **not** established by its own packaging checks.
