# Day 26: efficient CNNs (CIFAR-10)

Depthwise separable convolution, MobileNet and EfficientNet compared with a standard CNN. Each network was trained for 36 epochs.

| Network | Input (pixels) | Parameters | MACs (M) | Test accuracy (%) | CPU time (ms) |
|---------|---------------:|-----------:|---------:|------------------:|--------------:|
| `standard` | 32 | 307,946 | 38.65 | 87.36 | 2.36 |
| `separable` | 32 | 57,514 | 5.73 | 83.25 | 3.41 |
| `mobilenet` | 32 | 224,074 | 35.92 | 87.30 | 5.75 |
| `efficientnet` | 32 | 261,170 | 35.95 | 87.37 | 6.76 |
| `efficientnet_phi1` | 37 | 589,684 | 91.67 | 88.38 | 13.66 |
| `efficientnet_phi2` | 42 | 775,418 | 163.95 | 88.94 | 24.22 |

For each network, `model/<name>.pt` is the saved model and `model/<name>.json` has the training curves and confusion matrix. `summary.txt` is the table above as plain text.

This folder holds the results only; the training code is not included.
