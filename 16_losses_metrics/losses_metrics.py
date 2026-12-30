"""Day 16: loss functions and classification metrics, written by hand."""
import torch


def mse(e):
    return (e ** 2).mean()


def mae(e):
    return e.abs().mean()


def huber(e, delta=1.0):
    a = e.abs()
    return torch.where(a <= delta, 0.5 * e ** 2, delta * (a - 0.5 * delta)).mean()


def cross_entropy(p):
    """p = probability the model gave to the correct class"""
    return -torch.log(p)


def smooth_labels(true_class, k=10, eps=0.1):
    t = torch.full((k,), eps / k)
    t[true_class] += 1 - eps
    return t


def metrics(tp, fn, fp, tn):
    accuracy = (tp + tn) / (tp + fn + fp + tn)
    precision = tp / (tp + fp) if tp + fp else float("nan")      # undefined if nothing is predicted positive
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan")
    return accuracy, precision, recall, f1


if __name__ == "__main__":
    errors = torch.tensor([1.0, -1.0, 2.0, 10.0])
    print(f"errors {errors.tolist()}: MSE {mse(errors):.1f}  MAE {mae(errors):.1f}  Huber {huber(errors):.1f}")

    data = torch.tensor([2.0, 3.0, 3.0, 4.0, 30.0])
    grid = torch.linspace(0, 31, 3101)
    for name, loss in (("MSE", mse), ("MAE", mae), ("Huber", huber)):
        best = min(grid, key=lambda c: loss(data - c).item())
        print(f"best single guess under {name}: {best:.2f}")

    for p in (0.9, 0.5, 0.1, 0.01):
        print(f"cross entropy at p={p}: {cross_entropy(torch.tensor(p)):.3f}")

    z = torch.logit(torch.tensor(0.01)).requires_grad_()         # confidently wrong: true label is 1
    for name, loss in (("cross entropy", lambda z: -torch.log(torch.sigmoid(z))),
                       ("squared error", lambda z: (torch.sigmoid(z) - 1) ** 2)):
        g, = torch.autograd.grad(loss(z), z)
        print(f"gradient with {name}: {g:.4f}")

    print("smoothed target:", [round(v, 2) for v in smooth_labels(3).tolist()])

    print("\n1000 patients, 50 sick")
    for name, m in (("A: says everyone is healthy", (0, 50, 0, 950)), ("B", (40, 10, 30, 920))):
        a, p, r, f = metrics(*m)
        print(f"  {name}: accuracy {a:.1%}  precision {p:.1%}  recall {r:.1%}  F1 {f:.3f}")
