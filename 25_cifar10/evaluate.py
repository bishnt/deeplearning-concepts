"""Test the trained model (model/epoch36.pt) on the 10,000 test images and show where it goes wrong.

python evaluate.py"""
import json

import torch

from data import CLASSES, HERE, load
from model import CNN

if __name__ == "__main__":
    _, _, xte, yte = load()
    info = json.load(open(HERE / "model/history.json"))
    mean, std = (torch.tensor(info[k])[None, :, None, None] for k in ("mean", "std"))
    net = CNN()
    net.load_state_dict(torch.load(HERE / "model/epoch36.pt", weights_only=True))
    net.eval()
    x, y = torch.from_numpy(xte), torch.from_numpy(yte)
    with torch.no_grad():
        pred = torch.cat([net((b.float() / 255 - mean) / std).argmax(1) for b in x.split(500)])
    print(f"test accuracy: {(pred == y).float().mean():.2%}")
    confusion = torch.zeros(10, 10, dtype=torch.long)
    for t, p in zip(y.tolist(), pred.tolist()):
        confusion[t, p] += 1
    for i, name in enumerate(CLASSES):
        wrong = confusion[i].clone()
        wrong[i] = 0
        print(f"{name:10s} {confusion[i, i].item() / 1000:6.1%}   most often mistaken for {CLASSES[wrong.argmax()]}")
