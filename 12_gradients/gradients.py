"""Day 12: vanishing and exploding gradients, and gradient clipping."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.toy import quadrants, weights  # noqa: E402


def forward(ws, x, act):
    for w in ws[:-1]:
        x = act(x @ w)
    return x @ ws[-1]                       # logits


def layer_grad_norms(kind, act, scale=1.0):
    x, y = quadrants()
    ws = [w.requires_grad_() for w in weights(kind, scale=scale)]
    F.binary_cross_entropy_with_logits(forward(ws, x, act), y).backward()
    return [w.grad.norm().item() for w in ws]


def train(clip=None, steps=300, lr=0.05):
    """ReLU network with weights 1.5x too large"""
    x, y = quadrants()
    ws = [w.requires_grad_() for w in weights("relu", scale=1.5)]
    for step in range(steps):
        loss = F.binary_cross_entropy_with_logits(forward(ws, x, torch.relu), y)
        if not torch.isfinite(loss):
            return f"loss is {loss.item()} at step {step}"
        loss.backward()
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(ws, clip)
        with torch.no_grad():
            for w in ws:
                w -= lr * w.grad
                w.grad = None
    return f"loss {loss.item():.3f} after {steps} steps"


if __name__ == "__main__":
    for name, kind, act in (("sigmoid + Xavier", "sigmoid", torch.sigmoid), ("ReLU + He", "relu", torch.relu)):
        g = layer_grad_norms(kind, act)
        print(f"{name}: gradient size at layer 1 = {g[0]:.2g}, at layer 10 = {g[-1]:.2g}")
    print("without clipping:    ", train())
    print("with max_norm = 1.0: ", train(clip=1.0))
