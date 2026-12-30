"""Day 14: layer normalization normalises each sample across its own features, so the batch does not matter."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "13_batch_norm"))
from batch_norm import batch_norm, train  # noqa: E402


def layer_norm(x, gamma=1.0, beta=0.0, eps=1e-5):
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, correction=0, keepdim=True)
    return gamma * (x - mean) / (var + eps).sqrt() + beta


if __name__ == "__main__":
    a = torch.tensor([2.0, 4.0, 4.0, 6.0])
    show = lambda t: [round(v, 2) + 0.0 for v in t.tolist()]
    for name, other in (("5 x A", 5 * a), ("C", torch.tensor([6.0, 4.0, 4.0, 2.0]))):
        batch = torch.stack([a, other])
        print(f"batch {{A, {name}}}:  batch norm of A {show(batch_norm(batch)[0])}   layer norm of A {show(layer_norm(batch)[0])}")
    print("10-layer network without normalization:", train(None))
    print("10-layer network with layer norm:      ", train(layer_norm))
