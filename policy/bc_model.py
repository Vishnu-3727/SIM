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
            imgs = [rand_shift(im) for im in imgs]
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
                h = rand_shift(h)
            feats.append(self._pool("fp", self.fp_enc(h)).reshape(fp.shape[0], -1))
        return self.head(torch.cat(feats, dim=-1)).view(-1, self.horizon, 20)

    def decode(self, pred, stats):
        # normalised model output [B, H, 20] -> raw actions; the ONE place that turns predictions into commands
        act = pred * stats["act_std"].to(pred.device) + stats["act_mean"].to(pred.device)
        if self.grip_bce:
            act[..., 14:16] = torch.where(pred[..., 14:16] > 0, -1.0, 1.0)  # demo grippers are exactly +-1; negative closes
        return act
