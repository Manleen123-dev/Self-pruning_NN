# Self-Pruning Neural Network

A self-pruning multilayer perceptron trained on CIFAR-10 with learnable sigmoid gates and L1 sparsity regularization. This repository is built using PyTorch and explores the tradeoffs between model compression and predictive accuracy.

## 🎯 Assignment Deliverables Checklist

All project requirements are met and categorized below:

1. **Source Code (Single Script):** The file `self_pruning_standalone.py` in the root directory contains the complete `PrunableLinear` module, the model definition, and the entire train/evaluation loop in a single, well-commented script.
2. **Short Report:** Found in `report/REPORT.md`. Includes the requested explanation of why an L1 penalty on sigmoid gates encourages sparsity, the results table for different lambda values, and references the requested matplotlib distribution plot.
3. **Distribution Plot:** Plotted automatically during training and saved as `gate_distribution.png`, showcasing the network's bimodal gate distribution signature.

*Note: Aside from the requested standalone script, this repository also features a fully modular, production-ready version of the code inside the `src/` directory, complete with CLI arguments, checkpointing, and pytest coverage.*

## Overview

This repository implements a feed-forward neural network that learns which weights to suppress during training. Each linear layer owns a trainable gate matrix with the same shape as the weight matrix. The gate values are passed through a sigmoid and multiplied element-wise with the weights before every forward pass. A sparsity penalty on the gate values encourages many of them to move toward zero, producing a soft pruning effect during optimization.

## 🧠 Inferences & Tradeoff Analysis

Throughout experimentation with the sparsity coefficient ($\lambda$), the following key inferences were made regarding soft-pruning behavior:

* **Thresholding Behavior Over Smooth Pruning:** The model exhibits sharp thresholding properties rather than a linear sparsity tradeoff. At $\lambda \le 0.02$, the network resists pruning entirely (0% sparsity), as the classification loss dominates. Conversely, at $\lambda \ge 0.05$, the L1 penalty dominates and abruptly collapses the network to 100% sparsity.
* **L1 vs L2 Regularization Mechanisms:** Unlike L2 regularization which simply shrinks weights, the L1 penalty maintains a constant mathematical gradient, continually pushing small gate values exactly to zero.
* **Gate Modality:** A successful pruning run yields a highly bimodal histogram of gate values—a massive spike near $0.0$ (representing pruned connections) and a separate cluster near $1.0$ (representing robust connections critical to CIFAR-10 classification). 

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

## Experimental Results & Inferences

Based on the standalone training runs on CIFAR-10, the following table summarizes the **thresholding effect** discovered during hyperparameter tuning:

| Lambda (λ) | Test Accuracy | Sparsity Level (%) | Notes |
| :--- | :--- | :--- | :--- |
| **0.01** | ~55.76% | 0.0% | No pruning observed; penalty too weak to close gates. |
| **0.02** | ~55.00% | 0.0% | Approaching the transition boundary; gates remain open. |
| **0.05** | ~54.70% | 100.0% | **Model collapse;** L1 penalty overpowers CE loss. |
| **0.50** | ~52.88% | 100.0% | Completely over-pruned; behaves as a disconnected graph. |

### Gate Distribution Plot

Below is the logarithmic distribution of the gate values. In a highly sparse (or collapsed) network, the unnormalized L1 penalty drives the gates entirely to zero, resulting in a massive spike at the pruning threshold.

!Gate Distribution Plot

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
