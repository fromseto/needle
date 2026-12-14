# needle

**needle** (**ne**cessary **e**lements of **d**eep **le**arning) is a mini-PyTorch implementation based on [CMU 10-714: Deep Learning Systems](https://dlsyscourse.org/).

> Note: This codebase is written by hand, not by AI.

## Features

- **Automatic Differentiation**: Computational graph construction, topological sorting, and reverse-mode autodiff with forward and backward passes.
- **Neural Network Modules**: `Linear`, `ReLU`, `Sequential`, `SoftmaxLoss`, `LogSumExp`, `LayerNorm1d`, `BatchNorm1d`, `Dropout`, `Residual`, and `Flatten`, along with parameter initializers.
- **Optimizers**: `SGD` (with momentum and weight decay) and `Adam` (with weight decay).
- **Data Utilities**: `Dataset`, `DataLoader`, image transforms, and dataset loaders (including MNIST).
- **Applications**: End-to-end MLP ResNet training and evaluation on MNIST built on top of `needle`.

## Project Structure

```text
python/needle/   # Core library (autograd, ops, nn, optim, init, data)
apps/            # Example models and training scripts (e.g., MLP ResNet)
tests/           # Unit tests for autograd, nn/optim, and data utilities
data/            # Datasets (MNIST, etc.)
```

## Running Tests

Install `numpy` and `pytest`, then run:

```sh
pytest
```
