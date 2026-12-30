"""Day 5: PyTorch tensors, on a taxi fare table of 3 days x 12 time slots."""
import torch

# illustrative fares (made up for this demo), one row per day, one column per time slot
torch.manual_seed(5)
fares = (torch.rand(3, 12) * 40 + 10).round(decimals=1)

print("tensor:", fares, sep="\n")
print("shape:", tuple(fares.shape), "| dtype:", fares.dtype)
print("zeros / ones / rand:", torch.zeros(3), torch.ones(3), torch.rand(3))

# dim = the axis that gets collapsed
print("mean(dim=1), one average per day :", tuple(fares.mean(dim=1).shape), fares.mean(dim=1))
print("mean(dim=0), one average per slot:", tuple(fares.mean(dim=0).shape))

# indexing
print("first day:", fares[0])
print("day 0, slot 5:", fares[0, 5].item())
print("slot 0 on every day:", fares[:, 0])
print("fares above 30:", fares[fares > 30])

# reshaping: same numbers, different shape
print("flatten:", tuple(fares.flatten().shape), "| transpose:", tuple(fares.T.shape))

# broadcasting: the smaller thing is stretched to match
print("add 10 to every fare:", fares + 10, sep="\n")
slot_fee = torch.arange(12.0)          # shape (12,) is stretched over all 3 rows
print("add a fee per slot:", tuple((fares + slot_fee).shape))

# autograd: prediction = w * input, loss = (prediction - target) ** 2
w = torch.tensor(1.0, requires_grad=True)
prediction = w * 2.0
loss = (prediction - 5.0) ** 2
loss.backward()
print(f"prediction {prediction.item():.0f}, loss {loss.item():.0f}, w.grad {w.grad.item():.0f}")
assert w.grad.item() == -12
