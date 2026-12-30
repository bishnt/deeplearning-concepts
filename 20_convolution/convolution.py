"""Day 20: convolution from scratch with hand-made edge filters on a 16x16 cat."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "19_mlp_images"))
from cat import CAT  # noqa: E402

VERTICAL = torch.tensor([[-1.0, 0, 1]] * 3)      # finds left-right changes
HORIZONTAL = VERTICAL.T                          # finds top-bottom changes


def grey_cat():
    return torch.from_numpy(CAT.astype("float32").mean(2).round())


def conv2d(image, kernel, stride=1, padding=0):
    """slide the kernel; at each place multiply and add (no kernel flip, same as PyTorch)"""
    image = F.pad(image, (padding,) * 4)
    k = kernel.shape[0]
    h = (image.shape[0] - k) // stride + 1
    w = (image.shape[1] - k) // stride + 1
    out = torch.zeros(h, w)
    for i in range(h):
        for j in range(w):
            out[i, j] = (image[i * stride:i * stride + k, j * stride:j * stride + k] * kernel).sum()
    return out


if __name__ == "__main__":
    img = grey_cat()
    v = conv2d(img, VERTICAL)
    print(f"window on an edge -> {v[1, 0]:.0f}, flat window -> {v[0, 12]:.0f}")
    for name, kwargs in (("plain", {}), ("stride 2", {"stride": 2}), ("padding 1", {"padding": 1})):
        mine = conv2d(img, VERTICAL, **kwargs)
        torchs = F.conv2d(img[None, None], VERTICAL[None, None], **kwargs)[0, 0]
        assert torch.equal(mine, torchs)
        print(f"{name:9s}: {tuple(img.shape)} -> {tuple(mine.shape)}")
    print("horizontal filter range:", conv2d(img, HORIZONTAL).aminmax())
    print("LeNet-5 first layer parameters:", sum(p.numel() for p in torch.nn.Conv2d(1, 6, 5).parameters()))
