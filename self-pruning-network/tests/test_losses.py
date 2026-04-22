"""Unit tests for loss functions."""

from __future__ import annotations

import pytest
import torch

from self_pruning.losses import SparsityLoss, TotalLoss
from self_pruning.model import SelfPruningNet


def test_sparsity_loss_is_positive() -> None:
    """Sparsity loss should be positive because sigmoid gates are non-negative."""

    model = SelfPruningNet(hidden_sizes=[8])
    loss = SparsityLoss()(model)
    assert loss.item() > 0.0


def test_sparsity_loss_decreases_when_gates_shrink() -> None:
    """Sparsity loss should shrink when gate scores become more negative."""

    model = SelfPruningNet(hidden_sizes=[8])
    loss_fn = SparsityLoss()
    initial = loss_fn(model).item()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "gate_scores" in name:
                parameter.fill_(-5.0)
    reduced = loss_fn(model).item()
    assert reduced < initial


def test_total_loss_combines_correctly() -> None:
    """Total loss should equal CE plus lambda times sparsity."""

    model = SelfPruningNet(hidden_sizes=[8])
    logits = torch.randn(4, 10, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 3])
    loss_fn = TotalLoss(lambda_sparse=1e-3)
    total, ce, sparse = loss_fn(logits, targets, model)
    assert total.item() == pytest.approx(ce + 1e-3 * sparse, rel=1e-6)


def test_lambda_zero_total_equals_ce_loss() -> None:
    """When lambda is zero, total loss should equal cross-entropy."""

    model = SelfPruningNet(hidden_sizes=[8])
    logits = torch.randn(4, 10, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 3])
    loss_fn = TotalLoss(lambda_sparse=0.0)
    total, ce, _ = loss_fn(logits, targets, model)
    assert total.item() == pytest.approx(ce, rel=1e-6)


def test_sparsity_loss_gradient_flows() -> None:
    """Sparsity regularization must backpropagate into gate scores."""

    model = SelfPruningNet(hidden_sizes=[8])
    loss = SparsityLoss()(model)
    loss.backward()
    gate_grads = [parameter.grad for name, parameter in model.named_parameters() if "gate_scores" in name]
    assert all(grad is not None for grad in gate_grads)
