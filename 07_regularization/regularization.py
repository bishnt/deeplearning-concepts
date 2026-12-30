"""Day 7: weight decay and early stopping, on the same 10-point wave as Day 6."""
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.toy import wave  # noqa: E402


def features(x, degree=9):
    """Legendre polynomials on [-1, 1]: same curves as x, x^2, ... but easy for gradient descent."""
    t = 2 * x - 1
    p = [torch.ones_like(t), t]
    for n in range(1, degree):
        p.append(((2 * n + 1) * t * p[n] - n * p[n - 1]) / (n + 1))
    return torch.stack(p, dim=1)


def mse(model, x, y):
    with torch.no_grad():
        return ((model(features(x))[:, 0] - y) ** 2).mean().item()


def new_model():
    model = torch.nn.Linear(10, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    return model


def ridge(x, y, lam):
    """weight decay, solved exactly: minimise mean squared error + lam * sum(w^2) (bias not penalised)"""
    a = torch.stack([x ** d for d in range(10)], dim=1)
    penalty = torch.eye(10)
    penalty[0, 0] = 0
    m = torch.cat([a / len(x) ** 0.5, lam ** 0.5 * penalty])
    b = torch.cat([y / len(x) ** 0.5, torch.zeros(10)])
    return torch.linalg.lstsq(m, b[:, None], driver="gelsd").solution[:, 0]


def train(xtr, ytr, xva, yva, patience=None, epochs=20000):
    model = new_model()
    opt = torch.optim.SGD(model.parameters(), lr=0.5)   # add weight_decay=... to decay here
    best, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        ((model(features(xtr))[:, 0] - ytr) ** 2).mean().backward()
        opt.step()
        if patience is not None:
            val = mse(model, xva, yva)
            if val < best:
                best, best_epoch, best_state = val, epoch, copy.deepcopy(model.state_dict())
            elif epoch - best_epoch >= patience:
                model.load_state_dict(best_state)     # go back to the best checkpoint
                print(f"  stopped at epoch {epoch}, restored epoch {best_epoch}")
                break
    return model


if __name__ == "__main__":
    xtr, ytr, xnew, ynew = wave()

    print("weight decay (degree-9 curve)")
    for lam in (0.0, 1e-5, 1.0):
        w = ridge(xtr, ytr, lam)
        err = lambda x, y: ((torch.stack([x ** d for d in range(10)], 1) @ w - y) ** 2).mean()
        print(f"  lambda {lam:<6g} train {err(xtr, ytr):.4f}  new data {err(xnew, ynew):.4f}  largest weight {w.abs().max():.3g}")

    # 100 points decide when to stop, the other 100 are only used to report
    xva, yva, xte, yte = xnew[:100], ynew[:100], xnew[100:], ynew[100:]
    print("early stopping (same model trained by gradient descent)")
    for name, patience in (("train to the end", None), ("patience 100", 100)):
        m = train(xtr, ytr, xva, yva, patience)
        print(f"  {name}: train {mse(m, xtr, ytr):.4f}  test {mse(m, xte, yte):.4f}")
