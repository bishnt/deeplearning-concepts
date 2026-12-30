# Day 25: inside a CNN (CIFAR-10)

```
pip install -r ../requirements.txt
python evaluate.py                       # test the included model: 87.58% on 10,000 test images
python train.py --run full --epochs 36   # train it again (resumes by itself; slow without time to spare)
```

The data (50,000 train, 10,000 test) is downloaded on the first run. `model/history.json` has the curves and confusion matrix of the training run.
