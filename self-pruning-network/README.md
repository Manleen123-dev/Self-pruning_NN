# Self-Pruning Neural Network

Self-pruning multilayer perceptron for CIFAR-10 with learnable sigmoid gates, L1 sparsity regularization, CLI training, evaluation, and a full pytest suite.

## Overview

This repository implements a feed-forward neural network that learns which weights to suppress during training. Each linear layer owns a trainable gate matrix with the same shape as the weight matrix. The gate values are passed through a sigmoid and multiplied element-wise with the weights before every forward pass. A sparsity penalty on the gate values encourages many of them to move toward zero, producing a soft pruning effect during optimization.

## Architecture

```text
Input Image (3 x 32 x 32)
        |
     Flatten
        |
PrunableLinear(3072 -> 1024) -> BatchNorm -> ReLU -> Dropout
        |
PrunableLinear(1024 -> 512)  -> BatchNorm -> ReLU -> Dropout
        |
PrunableLinear(512 -> 256)   -> BatchNorm -> ReLU -> Dropout
        |
PrunableLinear(256 -> 10)
        |
   CIFAR-10 logits
```

For each prunable layer:

```text
gate_scores --sigmoid--> gates in [0, 1]
weight * gates ---------> pruned_weights
F.linear(x, pruned_weights, bias)
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision 0.15+
- NumPy 1.24+

## Setup

```bash
pip install -r requirements.txt
pip install -e .
```

## How To Train

Single run:

```bash
python scripts/train.py --lambda_sparse 1e-4 --epochs 50 --batch_size 128
```

Custom output directory:

```bash
python scripts/train.py --lambda_sparse 1e-3 --epochs 50 --output_dir results/lambda_1e-3
```

Run the full lambda sweep:

```bash
python scripts/train.py --run_all_lambdas --epochs 50
```

## How To Evaluate

Evaluate one checkpoint:

```bash
python scripts/evaluate.py --checkpoint results/best_model.pt
```

Compare multiple lambda runs:

```bash
python scripts/evaluate.py --checkpoint results/lambda_1e-4/best_model.pt --compare_all --results_dir results
```

## Tests

Run the complete suite:

```bash
pytest tests/ -v
```

Fast smoke test only:

```bash
pytest tests/test_smoke.py -v
```

## Reproducibility

The project sets seeds for Python, NumPy, and Torch at the start of each training run. Device selection is automatic by default and follows `CUDA > MPS > CPU`.

## Reproducing Results

1. Install dependencies with `pip install -r requirements.txt`.
2. Run `python scripts/train.py --run_all_lambdas --epochs 50`.
3. Evaluate and compare runs with `python scripts/evaluate.py --checkpoint results/lambda_1e-4/best_model.pt --compare_all --results_dir results`.
4. Use the generated `summary.json`, `training_history.json`, `sparsity_report.json`, and plots inside each lambda subdirectory to populate the final report table.

## Sample Results Table

These values should be filled from a full CIFAR-10 run:

| Lambda | Test Accuracy (%) | Sparsity Level (%) | Notes |
| --- | ---: | ---: | --- |
| 1e-5 | TBD after full run | TBD after full run | Minimal pruning |
| 1e-4 | TBD after full run | TBD after full run | Balanced tradeoff |
| 1e-3 | TBD after full run | TBD after full run | Aggressive pruning |

## Directory Guide

```text
self-pruning-network/
├── README.md
├── requirements.txt
├── setup.py
├── .gitignore
├── configs/
│   └── default_config.yaml
├── scripts/
│   ├── train.py
│   └── evaluate.py
├── src/self_pruning/
│   ├── __init__.py
│   ├── layers.py
│   ├── losses.py
│   ├── model.py
│   ├── trainer.py
│   └── utils.py
├── tests/
├── notebooks/
└── report/
    └── REPORT.md
```

## Key Artifacts

Each training run writes the following files to the chosen output directory:

- `best_model.pt`
- `training_history.json`
- `gate_distribution.png`
- `training_curves.png`
- `sparsity_report.json`
- `summary.json`
