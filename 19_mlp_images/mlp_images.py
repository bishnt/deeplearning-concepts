"""Day 19: why MLPs struggle with images. Parameter count, shifted digits and shuffled pixels."""
import torch
from torch import nn
from torchvision import datasets


def mnist(train):
    d = datasets.MNIST("data", train=train, download=True)
    return d.data.float() / 255, d.targets


def train(x, y, epochs=3):
    torch.manual_seed(19)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            nn.functional.cross_entropy(model(x[i]), y[i]).backward()
            opt.step()
    return model


def accuracy(model, x, y):
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


def shift(x, k):
    """move every image k pixels to the right"""
    out = torch.zeros_like(x)
    out[..., k:] = x[..., :x.shape[-1] - k]
    return out


if __name__ == "__main__":
    print(f"one dense layer, 224x224x3 image -> 1000 units: {224 * 224 * 3 * 1000 + 1000:,} parameters")
    print(f"one conv layer, 64 filters of 3x3x3:           {64 * 27 + 64:,} parameters")
    (xtr, ytr), (xte, yte) = mnist(True), mnist(False)
    model = train(xtr, ytr)
    print(f"clean test digits: {accuracy(model, xte, yte):.1%}")
    for k in (2, 4):
        print(f"shifted {k} px right: {accuracy(model, shift(xte, k), yte):.1%}")
    perm = torch.randperm(784, generator=torch.Generator().manual_seed(19))
    mix = lambda x: x.flatten(1)[:, perm]
    print(f"same fixed pixel shuffle in train and test: {accuracy(train(mix(xtr), ytr), mix(xte), yte):.1%}"
          "  (the MLP never used the image's shape)")
