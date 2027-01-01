"""ResNet18 with the layer names of the pytorchcv ImageNet weights, and the ants-vs-bees photos (244 train, 153 test)."""
import tarfile, urllib.request, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent

URL = "https://github.com/osmr/imgclsmob/releases/download/v0.0.478/resnet18-0896-77a56f15.pth.zip"
DATA = "https://codeload.github.com/MartinBanner/hymenoptera_data/tar.gz/refs/heads/master"
PHOTOS = HERE / "cache/hymenoptera_data-master/hymenoptera_data"
CLASSES = ["ant", "bee"]
MEAN = torch.tensor([.485, .456, .406])[:, None, None]
STD = torch.tensor([.229, .224, .225])[:, None, None]

class Conv(nn.Module):
    def __init__(s, i, o, k, stride=1, act=True):
        super().__init__(); s.conv = nn.Conv2d(i, o, k, stride, k // 2, bias=False); s.bn = nn.BatchNorm2d(o); s.act = act
    def forward(s, x):
        x = s.bn(s.conv(x)); return F.relu(x) if s.act else x

class Unit(nn.Module):
    def __init__(s, i, o, stride):
        super().__init__()
        s.body = nn.ModuleDict(dict(conv1=Conv(i, o, 3, stride), conv2=Conv(o, o, 3, act=False)))
        if i != o or stride != 1: s.identity_conv = Conv(i, o, 1, stride, act=False)
    def forward(s, x):
        y = s.body["conv2"](s.body["conv1"](x))
        return F.relu(y + (s.identity_conv(x) if hasattr(s, "identity_conv") else x))

class ResNet18(nn.Module):
    def __init__(s, classes=10):
        super().__init__()
        f = nn.Module(); f.init_block = nn.Module(); f.init_block.conv = Conv(3, 64, 7, 2)
        i = 64
        for n, o in enumerate((64, 128, 256, 512), 1):
            setattr(f, f"stage{n}", nn.Sequential())
            getattr(f, f"stage{n}").add_module("unit1", Unit(i, o, 1 if n == 1 else 2))
            getattr(f, f"stage{n}").add_module("unit2", Unit(o, o, 1))
            i = o
        s.features = f; s.output = nn.Linear(512, classes)
    def body(s, x):
        f = s.features
        x = F.max_pool2d(f.init_block.conv(x), 3, 2, 1)
        for n in range(1, 5): x = getattr(f, f"stage{n}")(x)
        return x.mean((2, 3))
    def forward(s, x): return s.output(s.body(x))

def weights():
    p = HERE / "cache/resnet18-0896-77a56f15.pth"
    if not p.exists():
        p.parent.mkdir(exist_ok=True); z = p.with_suffix(".zip")
        urllib.request.urlretrieve(URL, z); zipfile.ZipFile(z).extractall(p.parent); z.unlink()
    return torch.load(p, weights_only=True)

def pretrained(classes=10, keep_head=False):
    m = ResNet18(1000 if keep_head else classes)
    sd = {k: v for k, v in weights().items() if keep_head or not k.startswith("output.")}
    missing, extra = m.load_state_dict(sd, strict=False)
    assert not extra and all(k.startswith("output.") or k.endswith("num_batches_tracked") for k in missing), (missing, extra)
    return m

def files(part):
    """-> [(path, label)] for part "train" or "val" """
    if not PHOTOS.exists():
        PHOTOS.parent.parent.mkdir(exist_ok=True)
        tgz = HERE / "cache/hymenoptera.tar.gz"
        urllib.request.urlretrieve(DATA, tgz)
        with tarfile.open(tgz) as t: t.extractall(HERE / "cache", filter="data")
        tgz.unlink()
    return [(p, c) for c, n in enumerate(("ants", "bees")) for p in sorted((PHOTOS / part / n).glob("*.jp*g"))]

def load(part, side=256):
    """uint8 (n,3,side,side): shorter side resized to `side`, then the centre square"""
    items = files(part); out = np.empty((len(items), 3, side, side), np.uint8)
    for i, (p, _) in enumerate(items):
        im = Image.open(p).convert("RGB"); k = side / min(im.size)
        im = im.resize((max(side, round(im.width * k)), max(side, round(im.height * k))), Image.BILINEAR)
        x, y = (im.width - side) // 2, (im.height - side) // 2
        out[i] = np.asarray(im.crop((x, y, x + side, y + side))).transpose(2, 0, 1)
    return out, np.array([c for _, c in items])

def prep(u8):
    """uint8 (n,3,224,224) or larger (centre cut to 224) -> normalised float"""
    o = (u8.shape[-1] - 224) // 2
    x = torch.from_numpy(np.ascontiguousarray(u8[:, :, o:o + 224, o:o + 224])).float() / 255
    return (x - MEAN) / STD
