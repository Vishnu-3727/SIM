# PC setup — step-by-step installation guide

This guide takes a Linux PC from "nothing installed" to "official ECM 2027 simulator + our policy image ready".
Follow the steps **in order**. Each step says what to type, what you should see, and what to do if it fails.

- **Time:** about 1.5–2 hours, mostly downloading (≈15 GB) and unpacking.
- **You need:** your `sudo` password, a stable internet connection, and about 100 GB of free disk.
- **Typing commands:** open a terminal with `Ctrl+Alt+T`. Paste with `Ctrl+Shift+V`. Lines starting with `#` are comments — don't type them.
- **Safe to re-run:** every script in `scripts/` can be run again; it skips what's already done.
- **Shortcut:** `./setup.sh` runs steps 1.3, 2, 4, 5 and 6 below in one go (after step 3, the driver). Use the steps below when it stops with an error.
- **When stuck:** copy the full terminal output and send it to Vishnu. Don't "fix" it by skipping checks.

---

## 0. Check the PC can do it (5 minutes, changes nothing)

Run these one by one and compare with the "need" column:

| Check | Command | Need |
|---|---|---|
| Ubuntu version | `lsb_release -ds` | Ubuntu 22.04 or 24.04 (64-bit), the only Linux versions Isaac Sim 6.0.1 officially supports. Other distros: see "Which Linux?" in the README. Windows/macOS/WSL2 will **not** work. |
| NVIDIA GPU present | `lspci \| grep -i nvidia` | A line mentioning an NVIDIA GPU. RTX 4080-class with **16 GB VRAM** or more. |
| RAM | `free -g` | `Mem: total` ≥ 31 (32 GB). 64 GB is better. |
| CPU cores | `nproc` | 8 or more. |
| Free disk | `df -h ~` | ≥ 100 GB "Avail" on the disk you'll use (see step 1.3). |
| Desktop session type | `echo $XDG_SESSION_TYPE` | `x11` is best. If it says `wayland`, see below. |

**If the session is `wayland`:** the simulator was only verified with X11 (Xorg). Log out → click your user name →
click the **gear icon** (bottom-right of the login screen) → choose **"Ubuntu on Xorg"** → log in. Re-run
`echo $XDG_SESSION_TYPE`; it should print `x11`. Ubuntu remembers the choice.

If the GPU has less than 16 GB VRAM or RAM is below 32 GB: stop and tell Vishnu — nothing below can fix that.

---

## 1. Get this repo onto the PC (5 minutes)

### 1.1 Install git (if missing)
```bash
git --version || { sudo apt-get update && sudo apt-get install -y git; }
```

### 1.2 Clone
```bash
cd ~
git clone https://github.com/Vishnu-3727/SIM.git
cd ~/SIM
ls        # you should see: README.md  config  docs  policy  scripts  tools  train
```
Every command in this guide is run from inside `~/SIM` unless it says otherwise. If you open a new terminal, type `cd ~/SIM` first.

### 1.3 Create your settings file and pick a disk
```bash
cp .env.example .env
df -h      # look at the "Avail" column and "Mounted on" column
```
- If your home disk (`/` or `/home`) has **≥ 100 GB Avail**, you don't need to change anything (work files go to `~/sim-work`).
- If another disk has more space (e.g. mounted at `/mnt/data`), point the scripts at it:
  ```bash
  mkdir -p /mnt/data/sim-work
  nano .env          # change the line  WORKDIR=$HOME/sim-work  to  WORKDIR=/mnt/data/sim-work
                     # save: Ctrl+O, Enter   exit: Ctrl+X
  ```
- Leave every other line in `.env` as it is.

> **Important — Docker uses a second location.** The 53 GB simulator image is unpacked into Docker's own folder
> (normally `/var/lib/docker`, i.e. the system disk `/`), **not** into `WORKDIR`. So you need ≈60 GB free on `/` as well,
> or you move Docker's folder (section **"Move Docker data"** at the bottom) after step 4.

---

## 2. Audit the machine (1 minute, read-only)
```bash
./scripts/00_check_pc.sh
```
It prints one line per check: `[ OK ]` good, `[WARN]` probably fine, `[FAIL]` must be fixed. Example of a fresh PC:
```
[ OK ] OS: Linux x86_64 (ubuntu 24.04)
[ OK ] GPU: NVIDIA GeForce RTX 4080 (16376 MiB, driver 580.95.05)
[ OK ] RAM: 62 GiB
[ OK ] Disk (/home/you): 412 GB free
[ OK ] CPU: 16 cores
[FAIL] Docker: not installed               <- expected now, step 4 fixes it
[ OK ] X11: DISPLAY=:1
...
Summary: 12 ok, 0 warn, 1 fail
```
What each FAIL means:

| FAIL line | Meaning | Fix |
|---|---|---|
| `GPU: nvidia-smi failed` | No working NVIDIA driver | Step 3 |
| `GPU: ... < 15500 MiB` | GPU too small | Stop; tell Vishnu |
| `RAM` / `Disk` | Not enough memory / space | Free disk or choose another disk (step 1.3) |
| `Docker: not installed` | Normal before step 4 | Step 4 |
| `NVIDIA Container Toolkit: missing` | Normal before step 4 | Step 4 |
| `Docker data dir: ... < 60 GB` | Docker's folder is on a small disk | "Move Docker data" at the bottom |
| `HTTPS huggingface.co: unreachable` | Internet/firewall/proxy issue | Fix the network; try `ping huggingface.co` |

---

## 3. NVIDIA driver (skip if `nvidia-smi` works and shows driver ≥ 580)

Check:
```bash
nvidia-smi
```
If it prints a table with your GPU name, memory, and `Driver Version: 580.xx` or higher → **skip to step 4**.

Otherwise install the driver (the scripts deliberately never touch drivers):
```bash
sudo apt-get update
ubuntu-drivers devices               # lists drivers; note the one marked "recommended"
sudo apt-get install -y nvidia-driver-580    # or the recommended version if it is >= 580
sudo reboot
```
If `nvidia-driver-580` is "not found" on Ubuntu 22.04, add the official graphics PPA first:
`sudo add-apt-repository ppa:graphics-drivers/ppa && sudo apt-get update`, then repeat the install line.

**Secure Boot (very common cause of "driver installed but nvidia-smi fails"):**
- Check: `mokutil --sb-state`. If it says `SecureBoot enabled`, the installer asks you to **set a password** — remember it.
- On the reboot a **blue "MOK management" screen** appears. Choose **Enroll MOK → Continue → Yes**, type that password,
  then **Reboot**. If you miss the screen (it times out), run `sudo update-secureboot-policy --enroll-key`, reboot, and do it again.

After the reboot `nvidia-smi` must show the table. Don't continue until it does.

---

## 4. Install Docker + NVIDIA Container Toolkit (10 minutes)

First preview — this prints every command and changes nothing:
```bash
./scripts/01_install_prereqs.sh --dry-run
```
Then run it for real. It shows a plan and asks `Proceed? [y/N]` — type `y` and Enter. It asks for your sudo password.
```bash
./scripts/01_install_prereqs.sh
```
It installs only what's missing: basic tools (`git-lfs curl python3-venv xauth x11-utils …`), Docker (`docker.io`),
adds you to the `docker` group, installs the **NVIDIA Container Toolkit** from NVIDIA's official repository, connects it
to Docker and restarts Docker. It ends with `[ OK ] Docker NVIDIA runtime: ...`.

**Then log out and log back in** (or reboot). This is required so your user can use Docker without sudo.

Verify (each must work, in this order):
```bash
docker run --rm hello-world                                  # prints "Hello from Docker!"
docker run --rm --gpus all ubuntu:22.04 nvidia-smi           # prints the same GPU table as step 3
./scripts/00_check_pc.sh                                     # should now end with "0 fail"
```
If `docker run` says `permission denied ... docker.sock` → you didn't log out/in yet (or run `newgrp docker`).
If the `--gpus all` test says `could not select device driver "" with capabilities: [[gpu]]` → rerun step 4 and send the output.

If Docker was already installed before (e.g. Docker Desktop or the snap version), tell Vishnu: the snap version does
**not** work with the NVIDIA toolkit (`snap list | grep docker` shows it). Remove it with `sudo snap remove docker`, then rerun step 4.

---

## 5. Download and load the official simulator image (30–90 minutes)

Preview (downloads nothing, checks space and access):
```bash
./scripts/02_fetch_evaluator_image.sh --check
```
You should see the file list (~15 GiB archive) and `[ OK ] Free disk ...`.

Real run:
```bash
./scripts/02_fetch_evaluator_image.sh
```
What happens:
1. Downloads ~15 GB from Hugging Face into `WORKDIR/hf/` (a progress bar). **If it stops or your internet drops, just run the same command again — it resumes.**
2. Verifies the file's SHA256 fingerprint. If it says `SHA256 mismatch`: delete the file it names and run again.
   **Never skip this check.**
3. `docker load` unpacks it into Docker (~53 GB, 10–20 minutes, little output — be patient).
4. Ends with `[ OK ] Evaluator image ready: robofinals:ecm2027-chamber-service-1fd0e3ea9 (52.xx GiB)`.

Check: `docker images` lists `robofinals   ecm2027-chamber-service-1fd0e3ea9`.
Optional: once loaded, you can delete the 15 GB download to free space: `rm -rf ~/sim-work/hf` (use your `WORKDIR`).

Optional, only if downloads are very slow: create a free Hugging Face account → Settings → Access Tokens → "Read" token,
and put it in `.env` as `HF_TOKEN=hf_...`. Never share or commit that token.

---

## 6. Build our policy image (5–15 minutes)
```bash
./scripts/03_build_policy_image.sh
```
What happens: clones the official competition repo (pinned version) into `WORKDIR/ecm2027_sim_track`, builds the Docker
image `ecm27-bc:v11` (~1.7 GB, downloads Python packages), then runs an **offline** test of it. It must end with:
```
[ OK ] Offline smoke test passed
```
Check: `docker images` now also lists `ecm27-bc   v11`.

---

## 7. You're installed → run it: [RUN_GUIDE.md](RUN_GUIDE.md)
Short version:
```bash
./scripts/04_run_eval.sh --dry-run    # shows what it will do
./scripts/04_run_eval.sh              # starts simulator, waits (first start can take up to 20 min), then our policy
                                      # stop with Ctrl+C
```
Then send Vishnu the logs:
```bash
cd ~/sim-work && tar czf ~/ecm_logs.tgz eval_result/simulator.log eval_result/policy.log && ls -lh ~/ecm_logs.tgz
du -sh ~/sim-work/eval_result/episodes      # tell Vishnu this size; send the folder only if he asks (it can be big)
```

---

## Move Docker data (only if `/` has < 60 GB free)
Docker keeps images in `/var/lib/docker`. To put them on a bigger disk (example `/mnt/data/docker`):
```bash
sudo systemctl stop docker docker.socket
sudo mkdir -p /mnt/data/docker
sudo rsync -aP /var/lib/docker/ /mnt/data/docker/
sudo nano /etc/docker/daemon.json
```
The file already contains an `"runtimes"` section written by the NVIDIA toolkit — **keep it** and add a `"data-root"` line, so
the whole file looks like this (commas matter):
```json
{
    "data-root": "/mnt/data/docker",
    "runtimes": {
        "nvidia": {
            "args": [],
            "path": "nvidia-container-runtime"
        }
    }
}
```
```bash
sudo systemctl start docker
docker info -f '{{.DockerRootDir}}'        # must print /mnt/data/docker
docker run --rm --gpus all ubuntu:22.04 nvidia-smi   # GPU still works
```
The old copy in `/var/lib/docker` still uses space on `/`. Leave it until a full run (step 7) works, then ask Vishnu before deleting it.

## Freeing space afterwards
```bash
docker images                           # see what's using space
docker image rm ecm27-bc:v11             # remove our policy image (rebuild any time with step 6)
docker image rm robofinals:ecm2027-chamber-service-1fd0e3ea9   # removes the 53 GB simulator (re-load needs step 5)
docker system prune                     # removes stopped containers and build cache (asks first)
rm -rf ~/sim-work/hf                    # the 15 GB download, once the image is loaded
```

## Troubleshooting
| Symptom | Cause | Fix |
|---|---|---|
| `permission denied ... /var/run/docker.sock` | Not in the docker group yet | Log out/in (or `newgrp docker`) |
| `could not select device driver "" with capabilities: [[gpu]]` | NVIDIA Container Toolkit not connected to Docker | Rerun step 4; check `docker info \| grep -i nvidia` |
| `nvidia-smi: NVIDIA-SMI has failed ...` | Driver not loaded — usually Secure Boot | Step 3, "Secure Boot" |
| `no space left on device` during `docker load` | Docker's folder (`/var/lib/docker`) is full | "Move Docker data", then rerun step 5 |
| `[FAIL] Disk` | `WORKDIR` disk too small | Step 1.3 — point `WORKDIR` at a bigger disk |
| `SHA256 mismatch` | Corrupted download | Delete the named file, rerun step 5. Never bypass. |
| Download stuck at the same % for >10 min | Network hiccup | `Ctrl+C`, rerun step 5 (resumes) |
| `pip ... hash mismatch` | Corrupted package download | Rerun the step; never disable hash checking |
| `DISPLAY is not set` (step 7) | Running over SSH or without a desktop | Run from the PC's own desktop terminal (X11 session) |
| `xhost: unable to open display` | Wayland session or no desktop | Switch to "Ubuntu on Xorg" (step 0) |
| Anything else | — | Send Vishnu the full terminal output + `./scripts/00_check_pc.sh` output |
