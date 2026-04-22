"""Helper utilities for training and evaluation."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .layers import PrunableLinear


LOGGER = logging.getLogger(__name__)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
VAL_SPLIT = 5000
DEFAULT_PRUNING_THRESHOLD = 0.01


def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducible experiments.

    Args:
        seed: Random seed applied across Python, NumPy, and Torch.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_str: str = "auto") -> torch.device:
    """Return the best available device.

    Args:
        device_str: Specific device string or ``"auto"`` for automatic detection.

    Returns:
        Resolved torch device.
    """

    if device_str != "auto":
        device = torch.device(device_str)
        LOGGER.info("Using device: %s", device)
        return device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    LOGGER.info("Using device: %s", device)
    return device


def get_cifar10_loaders(
    batch_size: int,
    data_dir: str = "./data",
    num_workers: int = 4,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create CIFAR-10 train, validation, and test dataloaders.

    Args:
        batch_size: Batch size for all loaders.
        data_dir: Directory used to store or load CIFAR-10.
        num_workers: Number of dataloader worker processes.

    Returns:
        Tuple of ``(train_loader, val_loader, test_loader)``.
    """

    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    try:
        full_train = datasets.CIFAR10(
            root=data_dir, train=True, download=True, transform=train_transform
        )
        val_base = datasets.CIFAR10(
            root=data_dir, train=True, download=False, transform=test_transform
        )
        test_dataset = datasets.CIFAR10(
            root=data_dir, train=False, download=True, transform=test_transform
        )
    except Exception as exc:
        LOGGER.exception("Failed to load CIFAR-10 dataset from %s", data_dir)
        raise RuntimeError(f"Unable to load CIFAR-10 from {data_dir}") from exc

    train_size = len(full_train) - VAL_SPLIT
    generator = torch.Generator().manual_seed(42)
    permutation = torch.randperm(len(full_train), generator=generator).tolist()
    train_indices = permutation[:train_size]
    val_indices = permutation[train_size:]

    train_dataset = Subset(full_train, train_indices)
    val_dataset = Subset(val_base, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total, trainable, and gate parameter counts.

    Args:
        model: Model to inspect.

    Returns:
        Dictionary with parameter counts.
    """

    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    gate = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if "gate_scores" in name
    )
    return {
        "total": total,
        "trainable": trainable,
        "gate_score_params": gate,
    }


def plot_gate_distribution(
    model_or_gates: nn.Module | list[torch.Tensor],
    lambda_val: float,
    save_path: str | Path,
) -> None:
    """Plot the histogram of gate values from all prunable layers.

    Args:
        model_or_gates: Model with prunable layers or a list of gate tensors.
        lambda_val: Sparsity coefficient used during training.
        save_path: Destination path for the figure.
    """

    if isinstance(model_or_gates, nn.Module):
        gates_list: list[torch.Tensor] = []
        for module in model_or_gates.modules():
            if isinstance(module, PrunableLinear):
                gates_list.append(module.get_gates())
    else:
        gates_list = model_or_gates

    if not gates_list:
        LOGGER.warning("No PrunableLinear layers found for gate distribution plot.")
        return

    all_gates = np.concatenate(
        [gates.detach().cpu().flatten().numpy() for gates in gates_list]
    )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(all_gates, bins=50, range=(0.0, 1.0), color="steelblue", edgecolor="none", alpha=0.8, log=True)
    ax.set_title(f"Gate Value Distribution (lambda = {lambda_val:.1e})", fontsize=14)
    ax.set_xlabel("Gate Value (sigmoid output)", fontsize=12)
    ax.set_ylabel("Count (Log Scale)", fontsize=12)
    ax.axvline(
        x=DEFAULT_PRUNING_THRESHOLD,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label="Prune threshold (0.01)",
    )
    ax.legend()

    sparsity = float((all_gates < DEFAULT_PRUNING_THRESHOLD).mean() * 100.0)
    ax.text(
        0.05,
        0.95,
        f"Sparsity: {sparsity:.1f}%",
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.5},
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_curves(
    history: dict[str, list[float]],
    lambda_val: float,
    save_path: str | Path,
) -> None:
    """Plot training and validation curves.

    Args:
        history: Training history dictionary.
        lambda_val: Sparsity coefficient used during training.
        save_path: Destination path for the figure.
    """

    epochs = range(1, len(history["train_loss"]) + 1)
    train_accuracy = history.get("train_accuracy", history.get("train_acc", []))
    val_accuracy = history.get("val_accuracy", history.get("val_acc", []))
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(epochs, history["train_loss"], label="Train Loss", color="royalblue")
    ax1.plot(epochs, history["val_loss"], label="Val Loss", color="tomato")
    ax1.set_title(f"Loss Curves (lambda = {lambda_val:.1e})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_accuracy, label="Val Accuracy", color="seagreen")
    if history.get("sparsity"):
        ax2b = ax2.twinx()
        ax2b.plot(
            epochs,
            history["sparsity"],
            label="Sparsity %",
            color="darkorange",
            linestyle="--",
            alpha=0.7,
        )
        ax2b.set_ylabel("Sparsity (%)", color="darkorange")
    ax2.plot(epochs, train_accuracy, label="Train Accuracy", color="royalblue", alpha=0.65)
    ax2.set_title(f"Accuracy & Sparsity (lambda = {lambda_val:.1e})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def compute_metrics(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Compute loss, accuracy, and sparsity metrics.

    Args:
        model: Model to evaluate.
        dataloader: Evaluation dataloader.
        device: Device used for computation.

    Returns:
        Dictionary with aggregated metrics.
    """

    criterion = nn.CrossEntropyLoss()
    model = model.to(device)
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = criterion(logits, targets)
            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == targets).sum().item()
            total_examples += batch_size

    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": 100.0 * total_correct / max(total_examples, 1),
        "sparsity": (
            model.get_overall_sparsity(DEFAULT_PRUNING_THRESHOLD)
            if hasattr(model, "get_overall_sparsity")
            else 0.0
        ),
    }


def save_results(data: dict[str, Any] | list[dict[str, Any]], save_path: str | Path) -> None:
    """Save JSON results, handling NumPy types.

    Args:
        data: Serializable payload.
        save_path: Destination path.
    """

    def convert(obj: Any) -> Any:
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(data, indent=2, default=convert), encoding="utf-8")


def save_json(data: dict[str, Any] | list[dict[str, Any]], path: str | Path) -> None:
    """Backward-compatible alias for JSON serialization."""

    save_results(data, path)
