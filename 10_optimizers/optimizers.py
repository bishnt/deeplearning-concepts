"""Day 10: momentum, RMSProp and Adam from scratch, racing SGD down a narrow ravine.
loss = 0.5 * (w1^2 + 100 * w2^2), start (-8, 1), stop when loss < 0.01."""
import torch

torch.set_default_dtype(torch.float64)
CURVE = torch.tensor([1.0, 100.0])


def race(step, max_steps=2000):
    w, state = torch.tensor([-8.0, 1.0]), {}
    for t in range(1, max_steps + 1):
        g = CURVE * w                       # gradient
        w = w - step(g, state, t)
        if 0.5 * (CURVE * w * w).sum() < 0.01:
            return t
    return None


def sgd(lr):
    return lambda g, s, t: lr * g


def momentum(lr, beta=0.9):
    def step(g, s, t):
        s["v"] = beta * s.get("v", 0) + g
        return lr * s["v"]
    return step


def rmsprop(lr, rho=0.9, eps=1e-8):
    def step(g, s, t):
        s["s"] = rho * s.get("s", 0) + (1 - rho) * g * g
        return lr * g / (s["s"].sqrt() + eps)
    return step


def adam(lr, b1=0.9, b2=0.999, eps=1e-8):
    def step(g, s, t):
        s["m"] = b1 * s.get("m", 0) + (1 - b1) * g
        s["v"] = b2 * s.get("v", 0) + (1 - b2) * g * g
        m = s["m"] / (1 - b1 ** t)          # bias correction
        v = s["v"] / (1 - b2 ** t)
        return lr * m / (v.sqrt() + eps)
    return step


if __name__ == "__main__":
    for name, opt in [("SGD      lr 0.019", sgd(0.019)), ("momentum lr 0.015", momentum(0.015)),
                      ("RMSProp  lr 0.03", rmsprop(0.03)), ("Adam     lr 0.3", adam(0.3))]:
        n = race(opt)
        print(f"{name}: {n} steps" if n else f"{name}: did not reach the target")
    print("In PyTorch: torch.optim.SGD(momentum=0.9), RMSprop, Adam, AdamW")
