"""Day 15: activation functions, and why a network needs one (a ball inside a ring)."""
import numpy as np
import torch
from torch import nn

torch.set_default_dtype(torch.float64)
ACTIVATIONS = {
    "sigmoid": lambda x: 1 / (1 + torch.exp(-x)),
    "tanh": torch.tanh,
    "relu": lambda x: x.clamp(min=0),
    "leaky relu": lambda x: torch.where(x > 0, x, 0.01 * x),
    "gelu": lambda x: 0.5 * x * (1 + torch.erf(x / 2 ** 0.5)),
    "swish": lambda x: x * torch.sigmoid(x),
}


def softmax(z):
    e = torch.exp(z - z.max())
    return e / e.sum()


def ring_and_ball(n=300, seed=1):
    r = np.random.default_rng(seed)
    a = r.uniform(0, 2 * np.pi, (2, n))
    radius = np.stack([np.sqrt(r.uniform(0, 1.0, n)), r.uniform(2.0, 3.0, n)])
    x = np.concatenate([np.c_[radius[i] * np.cos(a[i]), radius[i] * np.sin(a[i])] for i in (0, 1)])
    y = np.r_[np.zeros(n), np.ones(n)]
    return torch.from_numpy(x), torch.from_numpy(y)


class Act(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return self.f(x)


def accuracy_on_ring(f):
    torch.manual_seed(15)
    x, y = ring_and_ball()
    model = nn.Sequential(nn.Linear(2, 8), Act(f), nn.Linear(8, 1))
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(600):
        opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(model(x)[:, 0], y).backward()
        opt.step()
    return ((model(x)[:, 0] > 0) == y).double().mean().item()


if __name__ == "__main__":
    z = torch.tensor([-1.0, 0.0, 1.0])
    for name, f in ACTIVATIONS.items():
        print(f"{name:11s} f(-1, 0, 1) = {[round(v, 3) for v in f(z).tolist()]}")
    print("softmax(2.0, 1.0, 0.1) =", [round(v, 3) for v in softmax(torch.tensor([2.0, 1.0, 0.1])).tolist()])
    print("\nring and ball, training accuracy of a 2 -> 8 -> 1 network")
    print(f"  no activation: {accuracy_on_ring(lambda v: v):.0%}   (still one straight line)")
    for name in ("relu", "tanh", "sigmoid", "gelu"):
        print(f"  {name}: {accuracy_on_ring(ACTIVATIONS[name]):.0%}")
