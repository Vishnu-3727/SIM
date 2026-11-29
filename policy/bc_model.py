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
