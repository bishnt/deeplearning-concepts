"""The CIFAR-10 network: three blocks of (conv, batch norm, ReLU) x 2 + max pool, then one linear layer."""
import torch.nn as nn

def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
        nn.MaxPool2d(2))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = block(3, 32)     # 3 x 32 x 32  -> 32 x 16 x 16
        self.block2 = block(32, 64)    #              -> 64 x 8 x 8
        self.block3 = block(64, 128)   #              -> 128 x 4 x 4
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 4 * 4, 10))

    def forward(self, x):
        return self.head(self.block3(self.block2(self.block1(x))))

class MLP(nn.Module):
    """Baseline that throws the image shape away (Day 19)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3072, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10))

    def forward(self, x):
        return self.net(x)
