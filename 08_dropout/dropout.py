"""Day 8: dropout and model.eval(), on a small slice of MNIST so overfitting is easy to see."""
import torch
from torch import nn
from torchvision import datasets, transforms


def dropout(x, p):
    """from scratch: drop each value with probability p and scale the survivors by 1 / (1 - p)"""
    keep = (torch.rand_like(x) >= p).float()
    return x * keep / (1 - p)


def mnist(train, n):
    d = datasets.MNIST("data", train=train, download=True, transform=transforms.ToTensor())
    x = d.data[:n].float().flatten(1) / 255
    return x, d.targets[:n]


def build(p):
    return nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(512, 512), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(512, 10))          # never on the output layer


def accuracy(model, x, y):
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


if __name__ == "__main__":
    torch.manual_seed(8)
    print("by hand, p = 0.5:", dropout(torch.tensor([2.0, 4.0, 6.0, 8.0]), 0.5).tolist())
    xtr, ytr = mnist(True, 2000)
    xte, yte = mnist(False, 10000)
    for p in (0.0, 0.2):
        torch.manual_seed(8)
        model = build(p)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()                                 # dropout ON
        for _ in range(30):
            for i in torch.randperm(len(xtr)).split(128):
                opt.zero_grad()
                nn.functional.cross_entropy(model(xtr[i]), ytr[i]).backward()
                opt.step()
        noisy = accuracy(model, xte, yte)             # still in train mode: random neurons are off
        model.eval()                                  # dropout OFF
        print(f"p={p}: train {accuracy(model, xtr, ytr):.1%}  test {accuracy(model, xte, yte):.1%}"
              f"  (test without model.eval(): {noisy:.1%})")
