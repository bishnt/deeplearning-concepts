"""Day 5: PyTorch tensors, on a taxi fare table of 3 days x 12 time slots."""
import torch

# one row per day, one column per time slot (the table from the video)
fares = torch.tensor([
    [12.5, 14.0, 15.2, 18.0, 22.1, 45.7, 11.4, 13.2, 16.5, 20.0, 25.4, 32.0],
    [10.0, 11.5, 12.0, 14.2, 18.5, 19.0, 14.3, 15.0, 17.2, 21.0, 28.0, 44.3],
    [15.0, 16.2, 33.8, 18.0, 20.5, 22.0, 16.2, 17.5, 19.0, 24.0, 31.0, 35.5],
])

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
