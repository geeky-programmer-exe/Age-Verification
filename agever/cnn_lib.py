import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CROP = 200


def prep(x):
    x = np.asarray(x, np.float32)
    return (x - x.mean()) / (x.std() + 1e-5)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        ch = [1, 16, 32, 48, 64]
        self.convs = nn.ModuleList([nn.Sequential(nn.Conv2d(ch[i], ch[i+1], 3, padding=1), nn.BatchNorm2d(ch[i+1]), nn.ReLU(),
                                               nn.MaxPool2d((2, 2) if i < 3 else (2, 1))) for i in range(4)])
        self.att = nn.Conv1d(64 * 4, 1, 1)
        self.emb = nn.Linear(64 * 4 * 2, 64)
        self.out = nn.Linear(64, 1)

    def embed(self, x):
        h = x.unsqueeze(1).transpose(2, 3)
        for c in self.convs:
            h = c(h)
        h = h.flatten(1, 2)
        w = torch.softmax(self.att(h), -1)
        mu = (h * w).sum(-1)
        sd = ((h - mu[..., None]) ** 2 * w).sum(-1).clamp_min(1e-6).sqrt()
        return F.relu(self.emb(torch.cat([mu, sd], 1)))

    def forward(self, x):
        return self.out(self.embed(x)).squeeze(1)


def _crop(x, train, rng):
    if len(x) < CROP:
        x = np.pad(x, ((0, CROP - len(x)), (0, 0)))
    st = rng.integers(0, len(x) - CROP + 1) if train else (len(x) - CROP) // 2
    return x[st:st + CROP]


def train_cnn(L, y, trix, evalix, epochs=8, seed=0, return_net=False):
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * int(np.ceil(len(trix) / 64)))
    w1, w0 = 0.5 / y[trix].mean(), 0.5 / (1 - y[trix].mean())
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(trix)
        for b in range(0, len(perm), 64):
            ix = perm[b:b + 64]
            xb = torch.tensor(np.stack([_crop(L[i], True, rng) for i in ix])).to(dev)
            f0 = rng.integers(0, 56)
            xb[:, :, f0:f0 + rng.integers(0, 8)] = 0
            yb = torch.tensor(y[ix], dtype=torch.float32, device=dev)
            loss = (F.binary_cross_entropy_with_logits(net(xb), yb, reduction="none") * torch.where(yb > .5, w1, w0)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    net.eval()
    lo, em = np.zeros(len(evalix)), np.zeros((len(evalix), 64), np.float32)
    with torch.no_grad():
        for j, i in enumerate(evalix):
            x = L[i] if len(L[i]) >= CROP else np.pad(L[i], ((0, CROP - len(L[i])), (0, 0)))
            t = torch.tensor(x[:800])[None].to(dev)
            lo[j] = net(t).item()
            em[j] = net.embed(t)[0].cpu().numpy()
        tr_s = [net(torch.tensor(_crop(L[i], False, rng))[None].to(dev)).item() for i in rng.choice(trix, min(400, len(trix)), replace=False)]
    return (lo, em, float(np.std(tr_s)), net.cpu()) if return_net else (lo, em, float(np.std(tr_s)))


def block_features(net, x):
    h = x.unsqueeze(1).transpose(2, 3)
    out = []
    for c in net.convs:
        h = c(h)
        out.append(torch.cat([h.mean((2, 3)), h.std((2, 3))], 1))
    return out
