"""Full pipeline smoke test."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from self_pruning.losses import TotalLoss
from self_pruning.model import SelfPruningNet
from self_pruning.trainer import Trainer
from self_pruning.utils import plot_gate_distribution, plot_training_curves, save_json, set_seed


def make_smoke_loader(num_samples: int = 100, batch_size: int = 20) -> DataLoader:
    """Create a tiny synthetic CIFAR-10-shaped dataloader for smoke testing."""

    inputs = torch.randn(num_samples, 3, 32, 32)
    targets = torch.arange(num_samples) % 10
    dataset = TensorDataset(inputs, targets)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def test_full_pipeline_smoke(tmp_path: Path) -> None:
    """End-to-end smoke test with tiny synthetic data."""

    set_seed(123)
    train_loader = make_smoke_loader()
    val_loader = make_smoke_loader()
    model = SelfPruningNet(hidden_sizes=[32, 16])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=TotalLoss(lambda_sparse=1e-4),
        device=torch.device("cpu"),
        config={"output_dir": str(tmp_path), "pruning_threshold": 1e-2},
    )

    history = trainer.train(train_loader, val_loader, num_epochs=3)
    final_metrics = trainer.evaluate(val_loader)
    sparsity_report = trainer.get_sparsity_report()

    plot_gate_distribution(model.get_all_gates(), 1e-4, tmp_path / "gate_distribution.png")
    plot_training_curves(history, 1e-4, tmp_path / "training_curves.png")
    save_json(sparsity_report, tmp_path / "sparsity_report.json")

    assert math.isfinite(final_metrics["loss"])
    assert 0.0 <= final_metrics["accuracy"] <= 100.0
    assert 0.0 <= sparsity_report["overall_sparsity_percent"] <= 100.0
    assert (tmp_path / "best_model.pt").exists()
    assert (tmp_path / "gate_distribution.png").exists()
