"""Day 18: seeds, the loss at step 0, and overfitting one batch before real training."""
import math
import random

import numpy as np
import torch
from torch import nn
from torchvision import datasets


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def one_batch(n=64):
    d = datasets.MNIST("data", train=True, download=True)
    x = ((d.data[:n].float() / 255 - 0.1307) / 0.3081).flatten(1)
    return x, d.targets[:n]


def sanity_check(double_softmax=False, seed=42, steps=200):
    seed_everything(seed)
    x, y = one_batch()
    model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
    if double_softmax:                     # a common bug: CrossEntropyLoss already applies softmax
        model.append(nn.Softmax(dim=1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = None
    for _ in range(steps):
        loss = nn.functional.cross_entropy(model(x), y)
        first = loss.item() if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    return first, loss.item()


if __name__ == "__main__":
    print(f"expected loss at step 0 for 10 classes: ln(10) = {math.log(10):.3f}")
    for name, bug in (("correct model", False), ("softmax applied twice", True)):
        first, last = sanity_check(bug)
        print(f"{name}: step 0 loss {first:.3f}, one batch after 200 steps {last:.4f}")
    print("same seed, same result:", sanity_check() == sanity_check())
