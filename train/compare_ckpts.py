import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_bc import BCPolicy, QUAT_SLICES, hist_frames


def select_episodes(cache_dir: str, episodes, exclude_dirs, last_frac: float):
    cache = Path(cache_dir).expanduser()
    if episodes:
        files = [cache / Path(e).name for e in episodes]
    else:
        all_files = sorted(cache.glob("*.npz"))
        n_val = math.ceil(last_frac * len(all_files))
        files = all_files[len(all_files) - n_val :]
    excl = {p.name for d in exclude_dirs for p in Path(d).expanduser().iterdir()}
    files = [f for f in files if f.name not in excl]
    if not files:
        raise SystemExit("No episodes selected for evaluation.")
    return files


def load_data(ep_files):
    fps, lhs, rhs, sts, acts, idxs, ep_starts = [], [], [], [], [], [], []
    strides = set()
    a = 0
    for f in ep_files:
        with np.load(f) as d:
            idx = d["idx"]
            cnt = len(idx)
            if cnt >= 2:
                strides.add(int(idx[1] - idx[0]))
            fps.append(torch.from_numpy(d["fp"]).permute(0, 3, 1, 2))
            lhs.append(torch.from_numpy(d["lh"]).permute(0, 3, 1, 2))
            rhs.append(torch.from_numpy(d["rh"]).permute(0, 3, 1, 2))
            sts.append(torch.from_numpy(d["state"]))
            acts.append(d["action_full"])
            idxs.append(idx)
            ep_starts.append(torch.full((cnt,), a, dtype=torch.int64))
            a += cnt
    assert len(strides) == 1, f"Expected uniform cache stride, got {strides}"
    stride = next(iter(strides))
    return torch.cat(fps), torch.cat(lhs), torch.cat(rhs), torch.cat(sts), acts, idxs, torch.cat(ep_starts), stride


def make_targets(acts, idxs, horizon: int) -> torch.Tensor:
    offs = np.arange(horizon)[None, :]
    parts = [act[np.clip(idx[:, None] + offs, 0, len(act) - 1)] for act, idx in zip(acts, idxs)]
    return torch.from_numpy(np.concatenate(parts, axis=0))


def abs_err_quat_inv(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    err = (pred - target).abs()
    for s in QUAT_SLICES:
        e_neg = err[..., s]
        e_pos = (pred[..., s] + target[..., s]).abs()
        use_pos = e_pos.sum(dim=-1, keepdim=True) < e_neg.sum(dim=-1, keepdim=True)
        err[..., s] = torch.where(use_pos, e_pos, e_neg)
    return err


def summarize(s0: float, sa: float, sl: float, sr: float, sg: float, sb: float, n: int, h: int):
    return s0 / (n * 20), sa / (n * h * 20), sl / (n * 7), sr / (n * 7), sg / (n * 2), sb / (n * 4)


@torch.no_grad()
def eval_ckpt(ckpt, fp, lh, rh, st, ep_start, stride: int, tg, bs: int, dev: torch.device):
    horizon = int(ckpt["horizon"])
    hist_sec = ckpt.get("hist_sec", [])
    ks = [max(1, round(s * 30 / stride)) for s in hist_sec]
    model = BCPolicy(horizon, hist=len(hist_sec), grip_bce=ckpt.get("grip_bce", False), pool=ckpt.get("pool", "mean")).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    stats = ckpt["stats"]
    s_mean, s_std = stats["state_mean"].to(dev), stats["state_std"].to(dev)

    n = len(st)
    s0 = sa = sl = sr = sg = sb = 0.0
    for i in range(0, n, bs):
        j = min(i + bs, n)
        r = torch.arange(i, j, dtype=torch.int64)
        fp_hist = hist_frames(fp, ep_start, r, ks)
        if fp_hist is not None:
            fp_hist = fp_hist.to(dev)
        b_st = (st[i:j].to(dev) - s_mean) / s_std
        pred = model.decode(model(fp[i:j].to(dev), lh[i:j].to(dev), rh[i:j].to(dev), b_st, aug=False, fp_hist=fp_hist), stats)
        err = abs_err_quat_inv(pred, tg[i:j].to(dev))
        err0 = err[:, 0, :]
        sa += err.sum().item()
        s0 += err0.sum().item()
        sl += err0[:, 0:7].sum().item()
        sr += err0[:, 7:14].sum().item()
        sg += err0[:, 14:16].sum().item()
        sb += err0[:, 16:20].sum().item()
    return summarize(s0, sa, sl, sr, sg, sb, n, horizon)


def eval_mean_baseline(acts, tg: torch.Tensor):
    mean_act = torch.from_numpy(np.concatenate(acts, axis=0).mean(axis=0))
    err = abs_err_quat_inv(mean_act[None, None, :], tg)
    err0 = err[:, 0, :]
    return summarize(
        err0.sum().item(), err.sum().item(),
        err0[:, 0:7].sum().item(), err0[:, 7:14].sum().item(),
        err0[:, 14:16].sum().item(), err0[:, 16:20].sum().item(),
        len(tg), tg.shape[1],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--episodes", nargs="+", default=None)
    p.add_argument("--exclude_dir", nargs="+", default=[])
    p.add_argument("--last_frac", type=float, default=0.1)
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--bs", type=int, default=256)
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ep_files = select_episodes(args.cache, args.episodes, args.exclude_dir, args.last_frac)
    fp, lh, rh, st, acts, idxs, ep_start, stride = load_data(ep_files)

    targets = {}
    rows = []
    first_h = None
    for ckpt_path in args.ckpt:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        h = int(ckpt["horizon"])
        if first_h is None:
            first_h = h
        if h not in targets:
            targets[h] = make_targets(acts, idxs, h)
        rows.append((Path(ckpt_path).name, *eval_ckpt(ckpt, fp, lh, rh, st, ep_start, stride, targets[h], args.bs, dev)))

    rows.append(("mean-action", *eval_mean_baseline(acts, targets[first_h])))

    print(f"Evaluated {len(ep_files)} episodes, {len(st)} frames (device={dev})")
    print("quaternion dims scored sign-invariantly (q == -q)")
    w = max([len("name"), len("mean-action")] + [len(Path(c).name) for c in args.ckpt])
    hdr = f"{'name':<{w}} | {'step0_MAE':>9} | {'all_MAE':>9} | {'larm':>8} | {'rarm':>8} | {'grip':>8} | {'base':>8}"
    print(hdr)
    print("-" * len(hdr))
    for name, s0, sa, la, ra, gr, ba in rows:
        print(f"{name:<{w}} | {s0:9.5f} | {sa:9.5f} | {la:8.5f} | {ra:8.5f} | {gr:8.5f} | {ba:8.5f}")


if __name__ == "__main__":
    main()
