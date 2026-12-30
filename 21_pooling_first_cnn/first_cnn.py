"""Day 21: max pooling, receptive field and a first CNN on CIFAR-10.

python 21_pooling_first_cnn/first_cnn.py --epochs 5"""
import argparse
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "25_cifar10"))
from data import load  # noqa: E402  (downloads CIFAR-10 on the first run)


def max_pool(x, k=2):
    h, w = x.shape[0] // k, x.shape[1] // k
    return x[:h * k, :w * k].reshape(h, k, w, k).amax((1, 3))


def receptive_field(layers):
    """layers = [(kernel, stride), ...] -> side of the input square that one output value can see"""
    size, jump = 1, 1
    for k, s in layers:
        size += (k - 1) * jump
        jump *= s
    return size


def first_cnn():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 16 x 16 x 16
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 32 x 8 x 8
        nn.Flatten(), nn.Linear(32 * 8 * 8, 10))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args()
    torch.manual_seed(21)

    print("max pool:", max_pool(torch.arange(16.0).reshape(4, 4)).tolist())
    conv, pool = (3, 1), (2, 2)
    print("receptive field after conv, pool, conv:",
          [receptive_field([conv, pool, conv][:n]) for n in (1, 2, 3)])

    model = first_cnn()
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    xtr, ytr, xte, yte = [torch.from_numpy(a) for a in load()]
    norm = lambda b: (b.float() / 255 - 0.5) / 0.25
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for i in torch.randperm(len(xtr)).split(128):
            opt.zero_grad()
            nn.functional.cross_entropy(model(norm(xtr[i])), ytr[i].long()).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(norm(b)).argmax(1) for b in xte.split(500)])
        print(f"epoch {epoch}: test accuracy {(pred == yte).float().mean():.1%}")
