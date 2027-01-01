"""Day 27: transfer learning on 244 photos of ants and bees, ResNet18, four ways.

    python3 train.py frozen     # ImageNet weights frozen, only a new 2-class head
    python3 train.py finetune   # start from `frozen`, train every layer with a small learning rate
    python3 train.py biglr      # the same, learning rate 100 times bigger
    python3 train.py scratch    # random weights, no transfer
Each run resumes from cache/<name>.pt (run again if it says PAUSED) and writes results/<name>.json.
The score is on the 153 photos in val/, which are never used for training."""
import json, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from model import HERE, ResNet18, pretrained, prep, load

torch.set_num_threads(1)
RES, CACHE = HERE / "results", HERE / "cache"
CFG = {"frozen": dict(epochs=25, lr=1e-3), "finetune": dict(epochs=5, lr=1e-5),
       "biglr": dict(epochs=5, lr=1e-3), "scratch": dict(epochs=30, lr=1e-3)}

def augment(x, rng):
    """random 224 crop out of 256, random left-right flip"""
    out = np.empty((len(x), 3, 224, 224), np.uint8)
    for i in range(len(x)):
        r, c = rng.integers(0, 33, 2)
        a = x[i, :, r:r + 224, c:c + 224]
        out[i] = a[:, :, ::-1] if rng.random() < .5 else a
    return out

@torch.no_grad()
def evaluate(m, x, y):
    m.eval()
    pred = torch.cat([m(prep(x[i:i + 40])).argmax(1) for i in range(0, len(x), 40)]).numpy()
    return float((pred == y).mean())

def main(name):
    cfg = CFG[name]; torch.manual_seed(27)
    (xtr, ytr), (xte, yte) = load("train"), load("val")
    n = len(xtr); CACHE.mkdir(exist_ok=True); ck = CACHE / f"{name}.pt"
    m = ResNet18(2) if name == "scratch" else pretrained(2)
    if name in ("finetune", "biglr"):
        m.load_state_dict(torch.load(CACHE / "frozen.pt", weights_only=False)["model"])
    trainable = list(m.output.parameters()) if name == "frozen" else list(m.parameters())
    opt = torch.optim.AdamW(trainable, cfg["lr"], weight_decay=.01)
    start, hist = 0, []
    if ck.exists():
        s = torch.load(ck, weights_only=False)
        m.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); start, hist = s["epoch"], s["hist"]
    t0 = time.time()
    if name == "frozen" and start < cfg["epochs"]:
        m.eval()
        with torch.no_grad():
            feats = torch.cat([m.body(prep(xtr[i:i + 40])) for i in range(0, n, 40)])
    elif not hist:
        hist = [{"epoch": 0, "acc": evaluate(m, xte, yte)}]
    for ep in range(start, cfg["epochs"]):
        rng = np.random.default_rng(100 + ep); order = rng.permutation(n); total = 0
        if name == "frozen":
            for i in range(0, n, 32):
                j = order[i:i + 32]
                loss = F.cross_entropy(m.output(feats[j]), torch.from_numpy(ytr[j]))
                opt.zero_grad(); loss.backward(); opt.step(); total += loss.item() * len(j) / n
        else:
            m.train()
            if name != "scratch":                 # batch-norm keeps its ImageNet statistics while fine-tuning
                for mod in m.modules():
                    if isinstance(mod, torch.nn.BatchNorm2d): mod.eval()
            for i in range(0, n, 16):
                j = order[i:i + 16]
                loss = F.cross_entropy(m(prep(augment(xtr[j], rng))), torch.from_numpy(ytr[j]))
                opt.zero_grad(); loss.backward(); opt.step(); total += loss.item() * len(j) / n
        row = {"epoch": ep + 1, "loss": round(total, 4)}
        if name in ("finetune", "biglr") or (name == "scratch" and (ep + 1) % 3 == 0):
            row["acc"] = evaluate(m, xte, yte)
        hist.append(row)
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "hist": hist}, ck)
        if name != "frozen":
            print(name, row, f"{time.time() - t0:.0f}s", flush=True)
        if time.time() - t0 > 170 and ep + 1 < cfg["epochs"]:
            print("PAUSED, run again"); return
    RES.mkdir(exist_ok=True)
    acc = evaluate(m, xte, yte)
    out = {"name": name, "train_images": n, "test_images": len(xte), "trainable_params": sum(p.numel() for p in trainable),
           "epochs": cfg["epochs"], "lr": cfg["lr"], "test_acc": acc, "hist": hist}
    (RES / f"{name}.json").write_text(json.dumps(out, indent=1))
    print(name, "test_acc:", round(acc, 4), "correct:", round(acc * len(xte)), "/", len(xte), "trainable:", out["trainable_params"])

if __name__ == "__main__":
    main(sys.argv[1])
