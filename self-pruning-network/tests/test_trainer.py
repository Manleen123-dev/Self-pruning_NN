"""Integration tests for the trainer."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from self_pruning.losses import TotalLoss
from self_pruning.model import SelfPruningNet
from self_pruning.trainer import Trainer
from self_pruning.utils import set_seed


def make_easy_loader(num_samples: int = 64, batch_size: int = 16) -> DataLoader:
    """Create a tiny deterministic dataset that is easy to learn."""

    set_seed(42)
    inputs = torch.randn(num_samples, 3, 32, 32)
    flattened = inputs.view(num_samples, -1)
    targets = (flattened[:, :10].argmax(dim=1) % 10).long()
    dataset = TensorDataset(inputs, targets)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def make_trainer(tmp_path: Path, lambda_sparse: float) -> tuple[Trainer, DataLoader]:
    """Construct a trainer and small dataloader for tests."""

    loader = make_easy_loader()
    model = SelfPruningNet(hidden_sizes=[32])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = TotalLoss(lambda_sparse=lambda_sparse)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=torch.device("cpu"),
        config={"output_dir": str(tmp_path), "pruning_threshold": 1e-2},
    )
    return trainer, loader


def test_single_training_step(tmp_path: Path) -> None:
    """Loss decreases after at least one optimizer step on easy synthetic data."""

    set_seed(7)
    trainer, loader = make_trainer(tmp_path, lambda_sparse=0.0)
    before = trainer.evaluate(loader)["loss"]
    trainer.train_epoch(loader)
    after = trainer.evaluate(loader)["loss"]
    assert after <= before


def test_evaluate_returns_correct_keys(tmp_path: Path) -> None:
    """Evaluate should return loss and accuracy keys."""

    trainer, loader = make_trainer(tmp_path, lambda_sparse=0.0)
    metrics = trainer.evaluate(loader)
    assert set(metrics.keys()) == {"loss", "accuracy"}


def test_sparsity_increases_with_higher_lambda(tmp_path: Path) -> None:
    """Higher sparsity regularization should produce a sparser model."""

    set_seed(11)
    low_trainer, loader = make_trainer(tmp_path / "low", lambda_sparse=0.0)
    low_trainer.train(loader, loader, num_epochs=2)
    low_sparsity = low_trainer.model.get_overall_sparsity()

    set_seed(11)
    high_trainer, loader = make_trainer(tmp_path / "high", lambda_sparse=0.1)
    high_trainer.train(loader, loader, num_epochs=2)
    high_sparsity = high_trainer.model.get_overall_sparsity()

    assert high_sparsity >= low_sparsity
