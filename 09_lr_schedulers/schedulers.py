"""Day 9: learning rate (too small, right, too big), then step decay, cosine decay and warmup."""
import sys
from pathlib import Path

import torch
from torch import nn
from torch.optim import lr_scheduler as S

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.toy import wave  # noqa: E402


def valley(lr, steps=10, w=4.0):
    """gradient descent on loss = w^2 (gradient 2w)"""
    for _ in range(steps):
        w -= lr * 2 * w
    return w


def train(make_scheduler=None, lr=0.1, epochs=300):
    torch.manual_seed(9)
    _, _, x, y = wave()
    x, y = x[:, None], y[:, None]
    model = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    sch = make_scheduler(opt) if make_scheduler else None
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(32):
            opt.zero_grad()
            nn.functional.mse_loss(model(x[i]), y[i]).backward()
            opt.step()
        if sch:
            sch.step()                  # once per epoch, after optimizer.step()
    with torch.no_grad():
        return nn.functional.mse_loss(model(x), y).item()


if __name__ == "__main__":
    print("toy valley, w starts at 4, 10 steps")
    for lr in (0.05, 0.4, 1.0, 1.1):
        print(f"  lr {lr:<4} -> w = {valley(lr):.4f}")

    print("\nsmall network, final training error")
    for lr in (0.001, 0.1, 0.3):
        print(f"  constant lr {lr}: {train(lr=lr):.4f}")
    print(f"  step decay (/10 every 100): {train(lambda o: S.StepLR(o, 100, 0.1)):.4f}")
    print(f"  cosine decay:               {train(lambda o: S.CosineAnnealingLR(o, T_max=300)):.4f}")
    warm = lambda o: S.SequentialLR(o, [S.LinearLR(o, start_factor=0.2, total_iters=4),
                                        S.CosineAnnealingLR(o, T_max=296)], milestones=[4])
    print(f"  warmup + cosine:            {train(warm):.4f}")

    opt = torch.optim.SGD([torch.zeros(1)], lr=0.3)
    ramp = S.LinearLR(opt, start_factor=0.2, total_iters=4)
    lrs = []
    for _ in range(5):
        lrs.append(round(opt.param_groups[0]["lr"], 2))
        opt.step()
        ramp.step()
    print("warmup learning rates, epochs 1-5:", lrs)
