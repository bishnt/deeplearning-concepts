"""Small shared data sets: the noisy wave of Days 6-7 and the XOR-style test set of Days 12-14."""
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
DIMS = [2] + [64] * 9 + [1]          # 10 weight layers


def wave(seed=1, noise=0.2):
    """10 noisy training points on sin(2*pi*x), plus 200 fresh points from the same source."""
    r = np.random.default_rng(seed)
    f = lambda x: np.sin(2 * np.pi * x)
    xtr = np.sort(r.uniform(0, 1, 10))
    ytr = f(xtr) + r.normal(0, noise, 10)
    xnew = r.uniform(0, 1, 200)
    ynew = f(xnew) + r.normal(0, noise, 200)
    return tuple(torch.from_numpy(a) for a in (xtr, ytr, xnew, ynew))


def quadrants(seed=1, n=256):
    """label = (x0 * x1 > 0)"""
    x = np.random.default_rng(seed).standard_normal((n, 2))
    y = (x[:, 0] * x[:, 1] > 0).astype(float)[:, None]
    return torch.from_numpy(x), torch.from_numpy(y)


def weights(kind="relu", seed=1, scale=1.0):
    """He weights for ReLU, Xavier weights for sigmoid, each of shape (n_in, n_out)."""
    r = np.random.default_rng(seed + 100)
    return [torch.from_numpy(r.standard_normal((a, b)) * np.sqrt(2 / (a + b if kind == "sigmoid" else a)) * scale)
            for a, b in zip(DIMS[:-1], DIMS[1:])]
