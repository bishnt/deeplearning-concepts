"""Day 11: weight initialization. How the spread of the signal changes through 10 layers."""
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
N, WIDTH = 1000, 256
STD = {"std 0.01": lambda i, o: 0.01, "std 1": lambda i, o: 1.0,
       "Xavier": lambda i, o: (2 / (i + o)) ** 0.5,        # nn.init.xavier_normal_
       "He": lambda i, o: (2 / i) ** 0.5}                  # nn.init.kaiming_normal_


def signal(act, std, depth=10):
    """std of the activations after each layer (no biases, no normalization, no training)"""
    r = np.random.default_rng(1)
    h = torch.from_numpy(np.random.default_rng(1).standard_normal((N, WIDTH)))
    out = []
    for _ in range(depth):
        w = torch.from_numpy(r.standard_normal((WIDTH, WIDTH))) * std(WIDTH, WIDTH)
        h = act(h @ w)
        out.append(h.std(correction=0).item())
    return out


if __name__ == "__main__":
    for act_name, act, names in (("tanh", torch.tanh, ("std 0.01", "std 1", "Xavier")),
                                 ("relu", torch.relu, ("std 1", "Xavier", "He"))):
        for name in names:
            s = signal(act, STD[name])
            print(f"{act_name} {name:9s} layer 1: {s[0]:.3g}  layer 5: {s[4]:.3g}  layer 10: {s[-1]:.3g}")
