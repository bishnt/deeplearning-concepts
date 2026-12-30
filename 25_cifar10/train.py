"""Train one run. It saves after every epoch and resumes by itself.

    python3 train.py --run full   --epochs 36            # the final model
    python3 train.py --run noaug  --epochs 12 --no-aug   # ablations
    python3 train.py --run aug    --epochs 12
    python3 train.py --run mlp    --epochs 12 --model mlp --lr 0.05

--stop N pauses after N epochs of this call (handy on a machine with a time limit)."""
import argparse, json, random, time
import numpy as np
import torch
import torch.nn.functional as F
from data import load, HERE
from model import CNN, MLP

def augment(x):
    """random crop after 4 px of padding, and random left-right flip, per image"""
    n = len(x)
    p = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy, dx = torch.randint(0, 9, (n,)), torch.randint(0, 9, (n,))
    rows = (dy[:, None] + torch.arange(32))[:, None, :, None]
    cols = (dx[:, None] + torch.arange(32))[:, None, None, :]
    out = p[torch.arange(n)[:, None, None, None], torch.arange(3)[None, :, None, None], rows, cols]
    return torch.where(torch.rand(n)[:, None, None, None] < 0.5, out.flip(-1), out)

@torch.no_grad()
def evaluate(net, x, y):
    net.eval()
    out = torch.cat([net(b) for b in x.split(500)]).float()
    return F.cross_entropy(out, y).item(), (out.argmax(1) == y).float().mean().item()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--model", default="cnn")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--stop", type=int, default=10**9)
    a = ap.parse_args()
    random.seed(25); np.random.seed(25); torch.manual_seed(25)

    xtr, ytr, _, _ = load()
    x, y = torch.from_numpy(xtr).float() / 255, torch.from_numpy(ytr).long()
    order = torch.randperm(50000, generator=torch.Generator().manual_seed(25))
    tr, va = order[:45000], order[45000:]                       # 45k to learn from, 5k to check on
    mean, std = x[tr].mean((0, 2, 3), keepdim=True), x[tr].std((0, 2, 3), keepdim=True)
    norm = lambda b: (b - mean) / std

    net = CNN() if a.model == "cnn" else MLP()
    opt = torch.optim.SGD(net.parameters(), a.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = len(tr) // 128
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps * a.epochs)
    d = HERE / "runs" / a.run; d.mkdir(parents=True, exist_ok=True)
    start, hist, step_loss = 0, [], []
    if (d / "last.pt").exists():
        s = torch.load(d / "last.pt", weights_only=False)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"])
        start, hist, step_loss = s["epoch"], s["hist"], s["step_loss"]
    else:
        torch.save(net.state_dict(), d / "epoch00.pt")
    xva, yva = norm(x[va]), y[va]

    for ep in range(start, min(a.epochs, start + a.stop)):
        torch.manual_seed(1000 + ep)
        net.train(); t0 = time.time(); tot = hit = 0
        perm = tr[torch.randperm(len(tr))]
        for i in range(steps):
            idx = perm[i * 128:(i + 1) * 128]
            b = x[idx] if a.no_aug else augment(x[idx])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = net(norm(b))
            loss = F.cross_entropy(out.float(), y[idx])
            loss.backward(); opt.step(); sch.step()
            tot += loss.item(); hit += (out.argmax(1) == y[idx]).sum().item()
            step_loss.append(round(loss.item(), 4))
        vl, va_acc = evaluate(net, xva, yva)
        hist.append({"epoch": ep + 1, "train_loss": tot / steps, "train_acc": hit / (steps * 128), "val_loss": vl, "val_acc": va_acc, "lr": sch.get_last_lr()[0]})
        print(f"{a.run} {ep+1:2d}/{a.epochs}  train {tot/steps:.3f} / {hit/(steps*128):.3f}  val {vl:.3f} / {va_acc:.3f}  {time.time()-t0:.0f}s", flush=True)
        if ep + 1 in (1, 3, 8, a.epochs):
            torch.save(net.state_dict(), d / f"epoch{ep+1:02d}.pt")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "epoch": ep + 1, "hist": hist, "step_loss": step_loss}, d / "last.pt")
        json.dump({"hist": hist, "step_loss": step_loss, "mean": mean.flatten().tolist(), "std": std.flatten().tolist()}, open(d / "history.json", "w"))

if __name__ == "__main__":
    main()
