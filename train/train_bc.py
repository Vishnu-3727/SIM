import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QUAT_SLICES = (slice(3, 7), slice(10, 14))
WHEEL_JOINTS = [1, 2, 3, 4] + list(range(6, 46))  # wheel1-4 + 40 passive rollers (robofinals/distributed/chamber_schema.py JOINT_NAMES)
GRIPPER_JOINTS = list(range(65, 77))  # left/right gripper + knuckle + finger joints
ARM_JOINTS = [50, 51] + list(range(53, 65))  # left/right arm joints 1-7 (chamber_schema JOINT_NAMES)


def quat_refs(tg):  # tg: float tensor [N, H, 20]
    refs = []
    for s in QUAT_SLICES:
        q = tg[:, 0, s].double()
        refs.append(torch.linalg.eigh(q.T @ q).eigenvectors[:, -1].float())
    return refs


def canon_quats(tg, refs):  # in place, every horizon step
    for s, r in zip(QUAT_SLICES, refs):
        q = tg[..., s]
        sign = torch.where((q * r.to(q.device)).sum(-1, keepdim=True) < 0, -1.0, 1.0)
        tg[..., s] = q * sign


def make_cnn():
    layers = []
    for cin, cout, k, s in ((3, 32, 5, 2), (32, 64, 3, 2), (64, 128, 3, 2), (128, 128, 3, 1)):
        layers += [nn.Conv2d(cin, cout, k, stride=s, padding=k // 2, bias=False), nn.GroupNorm(8, cout), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


AUG_PAD = 4
AUG_COLOR = False


def rand_shift(x, pad=4):  # independent integer shift per sample (v0-v7 shifted the whole batch by one offset)
    b, c, h, w = x.shape
    x = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    t = torch.randint(0, 2 * pad + 1, (b, 1, 1, 1), device=x.device)
    l = torch.randint(0, 2 * pad + 1, (b, 1, 1, 1), device=x.device)
    rows = t + torch.arange(h, device=x.device).view(1, 1, h, 1)
    cols = l + torch.arange(w, device=x.device).view(1, 1, 1, w)
    return x[torch.arange(b, device=x.device).view(b, 1, 1, 1), torch.arange(c, device=x.device).view(1, c, 1, 1), rows, cols]


def color_jitter(x, b=0.2, c=0.2):  # per-sample brightness and contrast
    bf = torch.empty(x.shape[0], 1, 1, 1, device=x.device, dtype=x.dtype).uniform_(1.0 - b, 1.0 + b)
    cf = torch.empty(x.shape[0], 1, 1, 1, device=x.device, dtype=x.dtype).uniform_(1.0 - c, 1.0 + c)
    x = x * bf
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - m) * cf + m).clamp(0.0, 1.0)


def augment(x):
    x = rand_shift(x, AUG_PAD)
    return color_jitter(x) if AUG_COLOR else x


class SpatialSoftmax(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_temp = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        b, c, h, w = x.shape
        temp = self.log_temp.exp().float()
        attn = F.softmax((x.float() / temp).reshape(b, c, h * w), dim=-1)
        xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=x.device, dtype=x.dtype)
        ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=x.device, dtype=x.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        ex = (attn * gx.float().reshape(1, 1, h * w)).sum(dim=-1)
        ey = (attn * gy.float().reshape(1, 1, h * w)).sum(dim=-1)
        return torch.cat([ex, ey], dim=-1).to(x.dtype)


class BCPolicy(nn.Module):
    def __init__(self, horizon: int, hist: int = 0, grip_bce: bool = False, pool: str = "mean"):
        super().__init__()
        self.horizon = horizon
        self.grip_bce = grip_bce  # gripper dims 14:16 are open/close logits (>0 = close), not regressed values
        self.hist = hist  # number of past first-person frames (fp_hist); 0 = single-frame model (v0-v5)
        self.pool = pool
        self.fp_enc = make_cnn()
        self.lh_enc = make_cnn()
        self.rh_enc = make_cnn()
        if pool == "spatial":
            self.fp_pool = SpatialSoftmax()
            self.lh_pool = SpatialSoftmax()
            self.rh_pool = SpatialSoftmax()
            feat = 256
        elif pool == "mean":
            feat = 128
        else:
            raise ValueError(f"Unknown pool: {pool!r}")
        self.state_mlp = nn.Sequential(nn.Linear(77, 128), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Linear(3 * feat + 128 + feat * hist, 512), nn.ReLU(inplace=True), nn.Linear(512, horizon * 20))

    def _pool(self, name, x):
        if self.pool == "spatial":
            return getattr(self, f"{name}_pool")(x)
        return x.mean(dim=(-2, -1))

    def forward(self, fp, lh, rh, state, aug: bool = False, fp_hist=None):
        # fp_hist: uint8 [B, hist, 3, H, W], past first-person frames (oldest last is fine; order must match training)
        imgs = [fp.float() / 255.0, lh.float() / 255.0, rh.float() / 255.0]
        if aug:
            imgs = [augment(im) for im in imgs]
        feats = [
            self._pool(name, enc(im))
            for name, enc, im in zip(("fp", "lh", "rh"), (self.fp_enc, self.lh_enc, self.rh_enc), imgs)
        ]
        feats.append(self.state_mlp(state))
        if self.hist:
            if fp_hist is None:  # tools without history (demo_compare etc.): treat the past as the present
                fp_hist = fp.unsqueeze(1).expand(-1, self.hist, -1, -1, -1)
            h = fp_hist.flatten(0, 1).float() / 255.0
            if aug:
                h = augment(h)
            feats.append(self._pool("fp", self.fp_enc(h)).reshape(fp.shape[0], -1))
        return self.head(torch.cat(feats, dim=-1)).view(-1, self.horizon, 20)

    def decode(self, pred, stats):
        # normalised model output [B, H, 20] -> raw actions; the ONE place that turns predictions into commands
        act = pred * stats["act_std"].to(pred.device) + stats["act_mean"].to(pred.device)
        if self.grip_bce:
            act[..., 14:16] = torch.where(pred[..., 14:16] > 0, -1.0, 1.0)  # demo grippers are exactly +-1; negative closes
        return act


def hist_frames(fp, ep_start, idx, ks):
    if not ks:
        return None
    start = ep_start[idx]
    return torch.stack([fp[torch.maximum(idx - k, start)] for k in ks], dim=1)


def load_episodes(cache_dir: str, val_frac: float, horizon: int, data_dev: torch.device, quat_canon: bool = True,
                  ignore_wheels: bool = True, ignore_gripper: bool = False, ignore_arm: bool = False):
    files = sorted(Path(cache_dir).expanduser().glob("*.npz"))
    n_val = math.ceil(val_frac * len(files))
    n_tr = len(files) - n_val
    offs = np.arange(horizon)[None, :]
    strides = set()

    def pack(ep_files):
        counts = []
        for f in ep_files:
            with np.load(f) as d:
                idx = d["idx"]
                counts.append(len(idx))
                if len(idx) >= 2:
                    strides.add(int(idx[1] - idx[0]))
        n = sum(counts)
        with np.load(ep_files[0]) as d:
            _, fp_h, fp_w, _ = d["fp"].shape
            _, lh_h, lh_w, _ = d["lh"].shape
            _, rh_h, rh_w, _ = d["rh"].shape

        fp = torch.empty((n, 3, fp_h, fp_w), dtype=torch.uint8, device=data_dev)
        lh = torch.empty((n, 3, lh_h, lh_w), dtype=torch.uint8, device=data_dev)
        rh = torch.empty((n, 3, rh_h, rh_w), dtype=torch.uint8, device=data_dev)
        st = torch.empty((n, 77), dtype=torch.float32, device=data_dev)
        tg = torch.empty((n, horizon, 20), dtype=torch.float32, device=data_dev)
        ep_start = torch.empty((n,), dtype=torch.int64, device=data_dev)
        grasp_t = torch.full((n,), float("inf"), dtype=torch.float32, device=data_dev)

        a = 0
        for f, cnt in zip(ep_files, counts):
            b = a + cnt
            with np.load(f) as d:
                fp[a:b] = torch.from_numpy(d["fp"]).permute(0, 3, 1, 2)
                lh[a:b] = torch.from_numpy(d["lh"]).permute(0, 3, 1, 2)
                rh[a:b] = torch.from_numpy(d["rh"]).permute(0, 3, 1, 2)
                st[a:b] = torch.from_numpy(d["state"])
                act = d["action_full"]
                g = np.clip(d["idx"][:, None] + offs, 0, len(act) - 1)
                tg[a:b] = torch.from_numpy(act[g])
                c = np.where(act[:, 15] < 0)[0]
                if len(c):
                    grasp_t[a:b] = torch.from_numpy((d["idx"] - c[0]).astype(np.float32) / 30.0)
            ep_start[a:b] = a
            a = b
        return fp, lh, rh, st, tg, ep_start, grasp_t

    tr = pack(files[:n_tr])
    va = pack(files[n_tr:])
    assert len(strides) == 1, f"Expected uniform cache stride, got {strides}"
    stride = next(iter(strides))
    print(f"loaded train={len(tr[3])} val={len(va[3])} frames from {len(files)} files on {data_dev}")
    if quat_canon:
        refs = quat_refs(tr[4])
        canon_quats(tr[4], refs)
        canon_quats(va[4], refs)
        print(f"quat refs: {[r.tolist() for r in refs]}")
    s_mean = tr[3].mean(dim=0, keepdim=True)
    s_std = tr[3].std(dim=0, keepdim=True).clamp(min=1e-3)
    if ignore_wheels:
        # Wheel/roller angles wrap at +-2pi and carry no task info, but act as a hidden episode clock: v4 with random
        # wheel angles had 18x the held-out error, and the sim feeds arbitrary ones. Huge std => any value normalises to ~0,
        # baked into the checkpoint so the policy and eval tools need no change.
        s_mean[:, WHEEL_JOINTS] = 0.0
        s_std[:, WHEEL_JOINTS] = 1e6
    if ignore_gripper:  # copycat guard: v4 leaned on current gripper joints (shuffled -> gripper error 0.04 -> 0.47)
        s_mean[:, GRIPPER_JOINTS] = 0.0
        s_std[:, GRIPPER_JOINTS] = 1e6
    if ignore_arm:  # copycat guard: v7 arm targets ~= current arm pose (arm state shuffled -> right-arm error 0.038 -> 0.197, images shuffled only 0.057)
        s_mean[:, ARM_JOINTS] = 0.0
        s_std[:, ARM_JOINTS] = 1e6
    a_mean = tr[4].mean(dim=(0, 1), keepdim=True)
    a_std = tr[4].std(dim=(0, 1), keepdim=True).clamp(min=1e-3)
    tr = (*tr[:3], (tr[3] - s_mean) / s_std, (tr[4] - a_mean) / a_std, tr[5], tr[6])
    va = (*va[:3], (va[3] - s_mean) / s_std, (va[4] - a_mean) / a_std, va[5], va[6])
    stats = {"state_mean": s_mean.cpu(), "state_std": s_std.cpu(), "act_mean": a_mean.cpu(), "act_std": a_std.cpu()}
    if quat_canon:
        stats["quat_refs"] = torch.stack(refs).cpu()
    return tr, va, stats, stride


def bc_loss(pred, tg, grip_bce, a_mean, a_std):
    pred = pred.float()
    tg = tg.float()
    if not grip_bce:
        return F.smooth_l1_loss(pred, tg)
    reg = F.smooth_l1_loss(torch.cat([pred[..., :14], pred[..., 16:]], -1), torch.cat([tg[..., :14], tg[..., 16:]], -1))
    closed = ((tg[..., 14:16] * a_std[..., 14:16] + a_mean[..., 14:16]) < 0).float()  # tg is normalised; raw gripper <0 means closed
    return reg + F.binary_cross_entropy_with_logits(pred[..., 14:16], closed)


@torch.no_grad()
def eval_val(model, va, val_idx, bs: int, dev: torch.device, amp_dtype: torch.dtype, ks=(), grip_bce: bool = False, a_mean=None, a_std=None):
    model.eval()
    n = len(val_idx)
    losses, total = 0.0, 0
    for i in range(0, n, bs):
        idx = val_idx[i : min(i + bs, n)]
        fp = va[0][idx].to(dev, non_blocking=True)
        lh = va[1][idx].to(dev, non_blocking=True)
        rh = va[2][idx].to(dev, non_blocking=True)
        st = va[3][idx].to(dev, non_blocking=True)
        tg = va[4][idx].to(dev, non_blocking=True)
        fp_hist = hist_frames(va[0], va[5], idx, ks)
        if fp_hist is not None:
            fp_hist = fp_hist.to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            pred = model(fp, lh, rh, st, aug=False, fp_hist=fp_hist)
            loss = bc_loss(pred, tg, grip_bce, a_mean, a_std)
        losses += loss.item() * len(idx)
        total += len(idx)
    model.train()
    return losses / max(total, 1)


def main():
    global AUG_PAD, AUG_COLOR
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--minutes", type=float, default=25.0)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", default="~/ecm_data/ckpt/bc.pt")
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--data_device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--no_quat_canon", action="store_true")
    p.add_argument("--keep_wheel_state", action="store_true", help="feed wheel/roller angles to the model (v4 behaviour)")
    p.add_argument("--ignore_gripper_state", action="store_true", help="hide gripper joints from the model (copycat guard)")
    p.add_argument("--ignore_arm_state", action="store_true", help="hide arm joints from the model (copycat guard)")
    p.add_argument("--hist_sec", type=str, default="", help="comma-separated past frame offsets in seconds, e.g. 2,4")
    p.add_argument("--grip_bce", action="store_true")
    p.add_argument("--aug_pad", type=int, default=4)
    p.add_argument("--aug_color", action="store_true")
    p.add_argument("--state_noise", type=float, default=0.0)
    p.add_argument("--state_drop", type=float, default=0.0)
    p.add_argument("--pool", choices=["mean", "spatial"], default="mean")
    p.add_argument("--early_sec", type=float, default=0.0, help="oversample frames earlier than this many seconds into each episode")
    p.add_argument("--early_weight", type=float, default=1.0)
    p.add_argument("--grasp_window", type=str, default="", help="a,b: oversample frames from a to b seconds relative to the first right-gripper close, e.g. -6,3")
    p.add_argument("--grasp_weight", type=float, default=1.0)
    args = p.parse_args()
    AUG_PAD, AUG_COLOR = args.aug_pad, args.aug_color

    hist_sec = [float(s) for s in args.hist_sec.split(",") if s.strip()]
    dev = torch.device("cuda")
    data_dev = torch.device(args.data_device)
    amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    print(f"amp_dtype={amp_dtype}")

    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tr, va, stats, stride = load_episodes(args.cache, args.val_frac, args.horizon, data_dev, quat_canon=not args.no_quat_canon,
                                          ignore_wheels=not args.keep_wheel_state, ignore_gripper=args.ignore_gripper_state,
                                          ignore_arm=args.ignore_arm_state)
    a_mean, a_std = stats["act_mean"].to(dev), stats["act_std"].to(dev)
    ks = [max(1, round(s * 30 / stride)) for s in hist_sec]
    print(f"history: sec={hist_sec} rows_back={ks} stride={stride}")
    n_train = len(tr[3])
    t_sec = (torch.arange(n_train, device=tr[5].device) - tr[5]).float() * stride / 30.0
    use_early = args.early_sec > 0 and args.early_weight != 1.0
    use_grasp = bool(args.grasp_window) and args.grasp_weight != 1.0
    samp_w = torch.ones(n_train, device=tr[5].device) if (use_early or use_grasp) else None
    if use_early:
        early = t_sec < args.early_sec
        samp_w[early] = args.early_weight
        early_frac = early.float().mean().item()
        share = early_frac * args.early_weight / (early_frac * args.early_weight + 1.0 - early_frac)
        print(f"early_oversample: sec<{args.early_sec} weight={args.early_weight} early_frac={early_frac:.3f} sampling_share={share:.3f}")
    if use_grasp:
        a_s, b_s = (float(x) for x in args.grasp_window.split(","))
        g = (tr[6] >= a_s) & (tr[6] < b_s)
        samp_w[g] *= args.grasp_weight
        grasp_frac = g.float().mean().item()
        share = (samp_w[g].sum() / samp_w.sum()).item()
        print(f"grasp_oversample: window=[{a_s},{b_s}) weight={args.grasp_weight} grasp_frac={grasp_frac:.3f} sampling_share={share:.3f}")
    val_idx = torch.from_numpy(np.linspace(0, len(va[3]) - 1, min(len(va[3]), 8192), dtype=np.int64)).to(data_dev)

    model = BCPolicy(args.horizon, hist=len(hist_sec), grip_bce=args.grip_bce, pool=args.pool).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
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

        idx = torch.multinomial(samp_w, args.bs, replacement=True).to(data_dev) if samp_w is not None else torch.randint(0, n_train, (args.bs,), device=data_dev)
        fp = tr[0][idx].to(dev, non_blocking=True)
        lh = tr[1][idx].to(dev, non_blocking=True)
        rh = tr[2][idx].to(dev, non_blocking=True)
        st = tr[3][idx].to(dev, non_blocking=True)
        if args.state_noise > 0 or args.state_drop > 0:
            st = st.clone()
            if args.state_noise > 0:
                st[:, ARM_JOINTS] += torch.randn(st.shape[0], len(ARM_JOINTS), device=dev, dtype=st.dtype) * args.state_noise
            if args.state_drop > 0:
                drop = torch.rand(st.shape[0], 1, device=dev) < args.state_drop
                st[:, ARM_JOINTS] = st[:, ARM_JOINTS].masked_fill(drop, 0.0)
        tg = tr[4][idx].to(dev, non_blocking=True)
        fp_hist = hist_frames(tr[0], tr[5], idx, ks)
        if fp_hist is not None:
            fp_hist = fp_hist.to(dev, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            pred = model(fp, lh, rh, st, aug=True, fp_hist=fp_hist)
            loss = bc_loss(pred, tg, args.grip_bce, a_mean, a_std)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        step += 1
        samples += args.bs
        tr_loss_acc += loss.item()
        tr_count += 1

        now = time.monotonic()
        if now - last_log >= 60.0 or now - t0 >= budget:
            val_loss = eval_val(model, va, val_idx, args.bs, dev, amp_dtype, ks, args.grip_bce, a_mean, a_std)
            if val_loss < best_val:
                best_val = val_loss
                torch.save({"state_dict": model.state_dict(), "stats": stats, "args": vars(args), "horizon": args.horizon, "hist_sec": hist_sec, "stride": stride, "grip_bce": args.grip_bce, "pool": args.pool}, out_path)
            print(f"step={step} sps={samples / (now - t0):.1f} train_loss={tr_loss_acc / tr_count:.4f} val_loss={val_loss:.4f}", flush=True)
            tr_loss_acc = tr_count = 0.0
            last_log = now

    print(f"steps={step} samples={samples} epochs={samples / n_train:.2f} best_val={best_val:.4f} peak_mem_mb={torch.cuda.max_memory_allocated() / 1e6:.1f} out={out_path}")


if __name__ == "__main__":
    main()
