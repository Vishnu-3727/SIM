#!/usr/bin/env python3
"""ECM dataset chunker. `plan` -> manifest.json; `fetch <chunk> [dest]` -> download one chunk (<=95 GB), resumable."""
import json, os, re, shutil, sys
H = os.path.dirname(os.path.abspath(__file__)); REPO = "rocochallenge2025/ecm2027_sim_data"; CAP = 95e9; G = 1e9
ep = lambda p: (re.search(r"(Chamber\w*?_\d+)", p) or [None, p])[1]

def plan():
    F = json.load(open(f"{H}/tree.json")); out = []
    def add(name, why, files):
        files = sorted(files); out.append(dict(name=name, why=why, gb=round(sum(s for _, s in files) / G, 1), files=[p for p, _ in files]))
    def pack(prefix, why, files):  # first-fit decreasing, episode-granular
        groups = {}
        for p, s in files: groups.setdefault(ep(p), []).append((p, s))
        bins = []
        for g in sorted(groups.values(), key=lambda g: -sum(s for _, s in g)):
            sz = sum(s for _, s in g)
            for b in bins:
                if b[0] + sz <= CAP: b[0] += sz; b[1] += g; break
            else: bins.append([sz, list(g)])
        for i, (_, fs) in enumerate(bins, 1): add(f"{prefix}-{i:02d}", why, fs)
    pre = lambda *ps: [(p, s) for p, s in F if p.startswith(ps)]
    add("p0-lerobot", "TRAIN FIRST: LeRobot v3.0 batch1+3 (373 single-episode datasets, 3 cams) + small index", pre("Roco_ChamberTask_LeRobot_v30/", "Roco/ChamberServiceTask/", ".gitattributes"))
    add("p1-evalimage-batch2", "official evaluator docker image + batch2 raw hdf5", pre("docker/") + [(p, s) for p, s in pre("Roco/batch2/") if p.endswith((".hdf5", ".json"))])
    pack("raw-b1", "batch1 raw hdf5 (tar.gz copy skipped: duplicate)", [(p, s) for p, s in pre("Roco/batch1/")])
    pack("tar-b3", "batch3 tar.gz (only form available; extract then delete)", pre("Roco_ChamberTask/batch3/"))
    pack("tar-b4", "batch4 tar.gz (only form available; extract then delete)", pre("Roco_ChamberTask/batch4/"))
    json.dump(out, open(f"{H}/manifest.json", "w"), indent=1)
    used = {p for c in out for p in c["files"]}; skipped = sum(s for p, s in F if p not in used)
    for c in out: print(f"{c['name']:22s} {c['gb']:6.1f} GB  {len(c['files']):4d} files  {c['why']}")
    print(f"planned {sum(c['gb'] for c in out):.0f} GB of {sum(s for _, s in F)/G:.0f} GB; skipped duplicates/aliases {skipped/G:.0f} GB")

def fetch(name, dest):
    from huggingface_hub import snapshot_download
    c = next(c for c in json.load(open(f"{H}/manifest.json")) if c["name"] == name)
    assert c["gb"] * G <= 100e9, "chunk exceeds the 100 GB cap"
    os.makedirs(dest, exist_ok=True); free = shutil.disk_usage(dest).free
    assert free > c["gb"] * G + 20e9, f"need {c['gb']}+20 GB free, have {free/G:.0f} GB"
    snapshot_download(REPO, repo_type="dataset", allow_patterns=c["files"], local_dir=dest, max_workers=4)
    print("done", name, c["gb"], "GB ->", dest)

if __name__ == "__main__":
    a = sys.argv[1:]; plan() if a[:1] == ["plan"] else fetch(a[1], os.path.expanduser(a[2] if len(a) > 2 else "~/ecm_data/store"))
