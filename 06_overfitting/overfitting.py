"""Day 6: underfitting vs overfitting. Three polynomials fitted to 10 noisy points of a wave."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.toy import wave  # noqa: E402


def features(x, degree):
    return torch.stack([x ** d for d in range(degree + 1)], dim=1)


def fit(x, y, degree):
    """exact least squares"""
    return torch.linalg.lstsq(features(x, degree), y[:, None], driver="gelsd").solution[:, 0]


def mse(w, x, y):
    return ((features(x, len(w) - 1) @ w - y) ** 2).mean().item()


if __name__ == "__main__":
    xtr, ytr, xte, yte = wave()
    print("degree  train error  test error")
    for degree in (1, 3, 9):
        w = fit(xtr, ytr, degree)
        print(f"{degree:>6}  {mse(w, xtr, ytr):11.4f}  {mse(w, xte, yte):10.4f}")
    print("\n1 underfits (both errors high), 3 fits, 9 overfits (train near 0, test large).")
    print("In practice split the data: train to learn, validation to choose, test once at the end.")
