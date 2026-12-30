"""Day 13: batch normalization, by hand and inside the 10-layer network of Day 12."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.toy import quadrants, weights  # noqa: E402


def batch_norm(x, gamma=1.0, beta=0.0, eps=1e-5):
    """normalise every feature (column) across the batch. nn.BatchNorm1d also keeps running averages for eval()."""
    mean, var = x.mean(0), x.var(0, correction=0)
    return gamma * (x - mean) / (var + eps).sqrt() + beta


def train(norm, scale=1.5, lr=0.05, steps=300):
    x, y = quadrants()
    ws = [w.requires_grad_() for w in weights("relu", scale=scale)]
    for step in range(steps):
        h = x
        for w in ws[:-1]:
            h = h @ w
            h = torch.relu(norm(h) if norm else h)
        loss = F.binary_cross_entropy_with_logits(h @ ws[-1], y)
        if not torch.isfinite(loss):
            return f"loss is {loss.item()} at step {step}"
        loss.backward()
        with torch.no_grad():
            for w in ws:
                w -= lr * w.grad
                w.grad = None
    return f"loss {loss.item():.3f} after {steps} steps"


if __name__ == "__main__":
    batch = torch.tensor([[2.0], [4.0], [6.0], [8.0]])
    print("[2, 4, 6, 8] ->", [round(v, 2) for v in batch_norm(batch)[:, 0].tolist()])
    print("without batch norm:", train(None))
    print("with batch norm:   ", train(batch_norm))
