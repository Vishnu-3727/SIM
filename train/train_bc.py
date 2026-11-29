import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_cnn():
    layers = []
    for cin, cout, k, s in ((3, 32, 5, 2), (32, 64, 3, 2), (64, 128, 3, 2), (128, 128, 3, 1)):
        layers += [nn.Conv2d(cin, cout, k, stride=s, padding=k // 2, bias=False), nn.GroupNorm(8, cout), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


def rand_shift(x, pad=4):
    _, _, h, w = x.shape
    x = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    t = int(torch.randint(0, 2 * pad + 1, (1,)).item())
    l = int(torch.randint(0, 2 * pad + 1, (1,)).item())
    return x[:, :, t : t + h, l : l + w]


class BCPolicy(nn.Module):
    def __init__(self, horizon: int):
        super().__init__()
        self.horizon = horizon
        self.fp_enc = make_cnn()
        self.lh_enc = make_cnn()
        self.rh_enc = make_cnn()
        self.state_mlp = nn.Sequential(nn.Linear(77, 128), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Linear(512, horizon * 20))

    def forward(self, fp, lh, rh, state, aug: bool = False):
        imgs = [fp.float() / 255.0, lh.float() / 255.0, rh.float() / 255.0]
        if aug:
            imgs = [rand_shift(im) for im in imgs]
        feats = [enc(im).mean(dim=(-2, -1)) for enc, im in zip((self.fp_enc, self.lh_enc, self.rh_enc), imgs)]
        feats.append(self.state_mlp(state))
        return self.head(torch.cat(feats, dim=-1)).view(-1, self.horizon, 20)


def load_episodes(cache_dir: str, val_frac: float, horizon: int, dev: torch.device):
    files = sorted(Path(cache_dir).expanduser().glob("*.npz"))
    n_val = math.ceil(val_frac * len(files))
    n_tr = len(files) - n_val
    offs = np.arange(horizon)[None, :]

    def pack(ep_files):
        fps, lhs, rhs, sts, tgs = [], [], [], [], []
        for f in ep_files:
            with np.load(f) as d:
                fps.append(d["fp"])
                lhs.append(d["lh"])
                rhs.append(d["rh"])
                sts.append(d["state"])
                act = d["action_full"]
                g = np.clip(d["idx"][:, None] + offs, 0, len(act) - 1)
                tgs.append(act[g])
        to_img = lambda a: torch.from_numpy(np.concatenate(a)).permute(0, 3, 1, 2).contiguous().to(dev)
        return (
            to_img(fps),
            to_img(lhs),
            to_img(rhs),
            torch.from_numpy(np.concatenate(sts)).to(dev, dtype=torch.float32),
            torch.from_numpy(np.concatenate(tgs)).to(dev, dtype=torch.float32),
        )

    tr = pack(files[:n_tr])
    va = pack(files[n_tr:])
    s_mean = tr[3].mean(dim=0, keepdim=True)
    s_std = tr[3].std(dim=0, keepdim=True).clamp(min=1e-3)
    a_mean = tr[4].mean(dim=(0, 1), keepdim=True)
    a_std = tr[4].std(dim=(0, 1), keepdim=True).clamp(min=1e-3)
    tr = (*tr[:3], (tr[3] - s_mean) / s_std, (tr[4] - a_mean) / a_std)
    va = (*va[:3], (va[3] - s_mean) / s_std, (va[4] - a_mean) / a_std)
    stats = {"state_mean": s_mean.cpu(), "state_std": s_std.cpu(), "act_mean": a_mean.cpu(), "act_std": a_std.cpu()}
    return tr, va, stats


@torch.no_grad()
def eval_val(model, va, bs: int):
    model.eval()
    n = min(len(va[3]), 4096)
    losses, total = 0.0, 0
    for i in range(0, n, bs):
        j = min(i + bs, n)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model(va[0][i:j], va[1][i:j], va[2][i:j], va[3][i:j], aug=False)
            loss = F.smooth_l1_loss(pred, va[4][i:j])
        losses += loss.item() * (j - i)
        total += j - i
    model.train()
    return losses / max(total, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--minutes", type=float, default=25.0)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", default="~/ecm_data/ckpt/bc.pt")
    p.add_argument("--val_frac", type=float, default=0.1)
    args = p.parse_args()

    dev = torch.device("cuda")
    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tr, va, stats = load_episodes(args.cache, args.val_frac, args.horizon, dev)
    n_train = len(tr[3])

    model = BCPolicy(args.horizon).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    budget = args.minutes * 60.0
    t0 = last_log = time.monotonic()
    step = samples = 0
    best_val = float("inf")
    tr_loss_acc = tr_count = 0.0

    model.train()
    while (elapsed := time.monotonic() - t0) < budget:
        lr_scale = (step + 1) / 100.0 if step < 100 else 0.5 * (1.0 + math.cos(math.pi * min(1.0, elapsed / budget)))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_scale

        idx = torch.randint(0, n_train, (args.bs,), device=dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model(tr[0][idx], tr[1][idx], tr[2][idx], tr[3][idx], aug=True)
            loss = F.smooth_l1_loss(pred, tr[4][idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        step += 1
        samples += args.bs
        tr_loss_acc += loss.item()
        tr_count += 1

        now = time.monotonic()
        if now - last_log >= 60.0 or now - t0 >= budget:
            val_loss = eval_val(model, va, args.bs)
            if val_loss < best_val:
                best_val = val_loss
                torch.save({"state_dict": model.state_dict(), "stats": stats, "args": vars(args), "horizon": args.horizon}, out_path)
            print(f"step={step} sps={samples / (now - t0):.1f} train_loss={tr_loss_acc / tr_count:.4f} val_loss={val_loss:.4f}", flush=True)
            tr_loss_acc = tr_count = 0.0
            last_log = now

    print(f"steps={step} samples={samples} epochs={samples / n_train:.2f} best_val={best_val:.4f} peak_mem_mb={torch.cuda.max_memory_allocated() / 1e6:.1f} out={out_path}")


if __name__ == "__main__":
    main()
