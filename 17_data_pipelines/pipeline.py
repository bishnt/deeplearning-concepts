"""Day 17: Dataset, DataLoader, augmentation, and how augmenting before splitting leaks the test set."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def augment(img, pad=4):
    """random crop after zero padding, then a random left-right flip. img is (channels, h, w)."""
    _, h, w = img.shape
    padded = torch.nn.functional.pad(img, (pad,) * 4)
    top, left = torch.randint(0, 2 * pad + 1, (2,)).tolist()
    img = padded[:, top:top + h, left:left + w]
    return img.flip(-1) if torch.rand(1) < 0.5 else img


class Images(Dataset):
    def __init__(self, x, y, train):
        self.x, self.y, self.train = x, y, train
        # fit statistics on the training data only, then reuse them for validation and test

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = self.x[i]
        return (augment(img) if self.train else img), self.y[i]     # augment train only


def leak_demo(seed, split_first):
    """random labels, so an honest test score is about 50%"""
    r = np.random.default_rng(seed)
    x = r.random((100, 64))
    y = r.permutation([0, 1] * 50)

    def copies(ids):                                     # 10 noisy copies of each image
        ids = np.repeat(ids, 10)
        return x[ids] + r.normal(0, 0.05, (len(ids), 64)), y[ids]

    if split_first:
        p = r.permutation(100)
        (xtr, ytr), (xte, yte) = copies(p[:80]), copies(p[80:])
    else:
        a, b = copies(np.arange(100))
        p = r.permutation(1000)
        xtr, ytr, xte, yte = a[p[:800]], b[p[:800]], a[p[800:]], b[p[800:]]
    nearest = torch.cdist(torch.from_numpy(xte), torch.from_numpy(xtr)).argmin(1).numpy()   # a pure memoriser
    return (ytr[nearest] == yte).mean()


if __name__ == "__main__":
    torch.manual_seed(17)
    data = Images(torch.rand(1000, 3, 32, 32), torch.randint(0, 10, (1000,)), train=True)
    loader = DataLoader(data, batch_size=64, shuffle=True)
    xb, yb = next(iter(loader))
    print(f"{len(data)} images, {len(loader)} batches, first batch {tuple(xb.shape)}")
    print("MNIST: 60000 images in batches of 64 ->", -(-60000 // 64), "batches, last one", 60000 % 64)
    for name, first in (("augment, then split", False), ("split, then augment", True)):
        acc = np.mean([leak_demo(s, first) for s in range(20)])
        print(f"{name}: test accuracy {acc:.1%}")
