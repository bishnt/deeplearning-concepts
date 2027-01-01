# Deep Learning Concepts

PyTorch implementations for the series *Explaining Deep Learning Concepts* (Days 1 to 27 of 100).

| Day | Concept | Code |
|-----|---------|------|
| 1 | Perceptron | [`01_perceptron/perceptron.py`](01_perceptron/perceptron.py) |
| 2 | MLP (solves XOR) | [`02_mlp/mlp.py`](02_mlp/mlp.py) |
| 3 | Neural network for MNIST digits | [`03_neural_network/digit_net.py`](03_neural_network/digit_net.py) |
| 4 | Training: backprop, optimizer, epochs, evaluation | [`04_training/mnist_classifier.ipynb`](04_training/mnist_classifier.ipynb) |
| 5 | Tensors, shapes and broadcasting | [`05_tensors/tensors.py`](05_tensors/tensors.py) |
| 6 | Overfitting vs underfitting | [`06_overfitting/overfitting.py`](06_overfitting/overfitting.py) |
| 7 | Weight decay and early stopping | [`07_regularization/regularization.py`](07_regularization/regularization.py) |
| 8 | Dropout and `model.eval()` | [`08_dropout/dropout.py`](08_dropout/dropout.py) |
| 9 | Learning rate and schedulers | [`09_lr_schedulers/schedulers.py`](09_lr_schedulers/schedulers.py) |
| 10 | Momentum, RMSProp, Adam | [`10_optimizers/optimizers.py`](10_optimizers/optimizers.py) |
| 11 | Weight initialization | [`11_weight_init/weight_init.py`](11_weight_init/weight_init.py) |
| 12 | Vanishing and exploding gradients | [`12_gradients/gradients.py`](12_gradients/gradients.py) |
| 13 | Batch normalization | [`13_batch_norm/batch_norm.py`](13_batch_norm/batch_norm.py) |
| 14 | Layer normalization | [`14_layer_norm/layer_norm.py`](14_layer_norm/layer_norm.py) |
| 15 | Activation functions | [`15_activations/activations.py`](15_activations/activations.py) |
| 16 | Loss functions and metrics | [`16_losses_metrics/losses_metrics.py`](16_losses_metrics/losses_metrics.py) |
| 17 | Data pipelines and augmentation | [`17_data_pipelines/pipeline.py`](17_data_pipelines/pipeline.py) |
| 18 | Debugging and reproducibility | [`18_debugging/debugging.py`](18_debugging/debugging.py) |
| 19 | Why MLPs struggle with images | [`19_mlp_images/mlp_images.py`](19_mlp_images/mlp_images.py) |
| 20 | Convolution | [`20_convolution/convolution.py`](20_convolution/convolution.py) |
| 21 | Pooling, receptive field, first CNN | [`21_pooling_first_cnn/first_cnn.py`](21_pooling_first_cnn/first_cnn.py) |
| 22 | Inside a CNN: feature maps, Grad-CAM | [`22_inside_cnn/inside_cnn.py`](22_inside_cnn/inside_cnn.py) |
| 23 | How CNNs got deeper | [`23_deeper_cnns/deeper_cnns.py`](23_deeper_cnns/deeper_cnns.py) |
| 24 | ResNet and skip connections | [`24_resnet/resnet.py`](24_resnet/resnet.py) |
| 25 | Project: CIFAR-10 end to end | [`25_cifar10/README.md`](25_cifar10/README.md) |
| 26 | Efficient CNNs: depthwise separable, MobileNet, EfficientNet | [`26_efficient_cnns/README.md`](26_efficient_cnns/README.md) |
| 27 | Transfer learning and fine-tuning | [`27_transfer_learning/README.md`](27_transfer_learning/README.md) |

## Run

```
pip install -r requirements.txt
python 01_perceptron/perceptron.py     # every .py file in the table runs the same way, from the repo root
```

- Day 4 is a notebook (`pip install notebook`).
- Days 8, 18 and 19 download MNIST; Days 21 and 25 download CIFAR-10.
- Day 22 needs a photo (`python 22_inside_cnn/inside_cnn.py photo.jpg`) and downloads VGG16 weights (about 528 MB).
- Day 27 downloads ResNet18 ImageNet weights and the ants and bees photos; see its README for the run order.
- `common/toy.py` holds the small data sets shared by several days.
