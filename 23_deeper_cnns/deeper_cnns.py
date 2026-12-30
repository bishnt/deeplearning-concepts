"""Day 23: how CNNs got deeper. AlexNet, VGG and GoogLeNet (Inception), and why 3x3 and 1x1 convolutions help."""
import torch
from torch import nn
from torchvision import models


def count(model):
    return sum(p.numel() for p in model.parameters())


class Inception(nn.Module):
    """look at several sizes at once; 1x1 convolutions first shrink the channels"""
    def __init__(self, i, c1, r3, c3, r5, c5, cp):
        super().__init__()
        unit = lambda a, b, k: nn.Sequential(nn.Conv2d(a, b, k, padding=k // 2), nn.ReLU())
        self.a = unit(i, c1, 1)
        self.b = nn.Sequential(unit(i, r3, 1), unit(r3, c3, 3))
        self.c = nn.Sequential(unit(i, r5, 1), unit(r5, c5, 5))
        self.d = nn.Sequential(nn.MaxPool2d(3, 1, 1), unit(i, cp, 1))

    def forward(self, x):
        return torch.cat([self.a(x), self.b(x), self.c(x), self.d(x)], dim=1)


if __name__ == "__main__":
    print("parameters")
    for name, net in (("AlexNet (2012)", models.alexnet()), ("VGG16 (2014)", models.vgg16()),
                      ("GoogLeNet (2014)", models.googlenet(aux_logits=False, init_weights=False))):
        print(f"  {name:17s} {count(net):>12,}")

    c = 64
    two = count(nn.Sequential(nn.Conv2d(c, c, 3, bias=False), nn.Conv2d(c, c, 3, bias=False)))
    one = count(nn.Conv2d(c, c, 5, bias=False))
    print(f"\ntwo 3x3 layers: {two:,} weights, one 5x5 layer: {one:,} (same 5x5 receptive field)")

    direct = count(nn.Conv2d(192, 32, 5, bias=False))
    squeezed = count(nn.Sequential(nn.Conv2d(192, 16, 1, bias=False), nn.Conv2d(16, 32, 5, bias=False)))
    print(f"5x5 on 192 channels: {direct:,} weights, after a 1x1 squeeze to 16: {squeezed:,}")

    block = Inception(192, 64, 96, 128, 16, 32, 32)
    print("Inception block:", (1, 192, 28, 28), "->", tuple(block(torch.zeros(1, 192, 28, 28)).shape))
