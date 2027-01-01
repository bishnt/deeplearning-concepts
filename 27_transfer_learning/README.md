# Day 27: transfer learning and fine-tuning

ResNet18 on a small data set: 244 training photos of ants and bees, scored on 153 others.

| Run | What is trained | Trainable parameters | Epochs | Learning rate | Test accuracy |
|-----|-----------------|---------------------:|-------:|--------------:|---------------|
| `scratch` | Random weights, no transfer | 11,177,538 | 30 | 0.001 | 68.6% (105/153) |
| `frozen` | ImageNet weights frozen, new 2-class head | 1,026 | 25 | 0.001 | 92.8% (142/153) |
| `finetune` | Every layer trained, small learning rate | 11,177,538 | 5 | 1e-05 | 91.5% (140/153) |
| `biglr` | Every layer trained, rate 100 times bigger | 11,177,538 | 5 | 0.001 | 45.8% (70/153) |

Run from the repo root, `frozen` first because `finetune` and `biglr` start from it:

```
python 27_transfer_learning/train.py frozen
python 27_transfer_learning/train.py finetune
python 27_transfer_learning/train.py biglr
python 27_transfer_learning/train.py scratch
```

The ImageNet weights and the photos are downloaded into `cache/` on the first run. A long run saves a checkpoint and prints `PAUSED`; run the same command again to continue. Results are in `results/`.
