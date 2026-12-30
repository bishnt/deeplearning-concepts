"""CIFAR-10 as uint8 arrays. First run downloads a JPEG mirror of the dataset from GitHub
(github.com/YoongiKim/CIFAR-10-images, 50,000 train + 10,000 test) and caches cache/cifar10.npz."""
import io, tarfile, urllib.request
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache/cifar10.npz"
URL = "https://codeload.github.com/YoongiKim/CIFAR-10-images/tar.gz/refs/heads/master"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

def load():
    """-> xtr (50000,3,32,32), ytr, xte (10000,3,32,32), yte"""
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        tgz = CACHE.parent / "cifar.tar.gz"
        if not tgz.exists():
            urllib.request.urlretrieve(URL, tgz)
        X, Y = {"train": [], "test": []}, {"train": [], "test": []}
        with tarfile.open(tgz) as tar:
            for m in sorted((m for m in tar if m.name.endswith(".jpg")), key=lambda m: m.name):
                split, name = m.name.split("/")[-3:-1]
                img = Image.open(io.BytesIO(tar.extractfile(m).read())).convert("RGB")
                X[split].append(np.asarray(img, np.uint8).transpose(2, 0, 1))
                Y[split].append(CLASSES.index(name))
        np.savez(CACHE, xtr=np.stack(X["train"]), ytr=np.array(Y["train"]), xte=np.stack(X["test"]), yte=np.array(Y["test"]))
    d = np.load(CACHE)
    assert d["xtr"].shape == (50000, 3, 32, 32) and d["xte"].shape == (10000, 3, 32, 32)
    return d["xtr"], d["ytr"], d["xte"], d["yte"]
