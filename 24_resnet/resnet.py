"""Day 24: ResNet and skip connections. A residual block from scratch, and a deep plain net vs a deep residual net."""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.toy import quadrants  # noqa: E402


class ResidualBlock(nn.Module):
    """output = relu(F(x) + x). If F learns zero, the block simply copies its input."""
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
            nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.shortcut = nn.Identity() if i == o and stride == 1 else nn.Sequential(
            nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))     # match the shape

    def forward(self, x):
        return torch.relu(self.f(x) + self.shortcut(x))


class Dense(nn.Module):
    """the same idea with fully connected layers, small enough to train in seconds"""
    def __init__(self, width, skip):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
        self.skip = skip

    def forward(self, x):
        return torch.relu(self.f(x) + x if self.skip else self.f(x))


def train(skip, blocks=25, steps=300):
    torch.manual_seed(24)
    x, y = quadrants()
    model = nn.Sequential(nn.Linear(2, 32), *[Dense(32, skip) for _ in range(blocks)], nn.Linear(32, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    for _ in range(steps):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return loss.item(), ((model(x) > 0) == y).double().mean().item()


if __name__ == "__main__":
    block = ResidualBlock(16, 16).eval()
    nn.init.zeros_(block.f[-1].weight)                       # F(x) = 0
    x = torch.rand(1, 16, 8, 8)
    print("F(x) = 0 -> block copies its input:", torch.allclose(block(x), x))
    print("downsampling block:", tuple(ResidualBlock(16, 32, stride=2)(x).shape))
    for name, skip in (("plain", False), ("residual", True)):
        loss, acc = train(skip)
        print(f"{name:8s} 52-layer net: training loss {loss:.3f}, accuracy {acc:.0%}")
