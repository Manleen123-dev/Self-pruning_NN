"""Unit tests for the self-pruning network model."""

from __future__ import annotations

import torch
from torch import nn

from self_pruning.layers import PrunableLinear
from self_pruning.model import SelfPruningNet


def test_model_forward_cifar10_shape() -> None:
    """Output shape is (batch_size, 10) for CIFAR-10."""

    model = SelfPruningNet(hidden_sizes=[16, 8])
    inputs = torch.randn(4, 3, 32, 32)
    outputs = model(inputs)
    assert outputs.shape == (4, 10)


def test_model_all_layers_are_prunable() -> None:
    """Every linear layer in model is PrunableLinear, none are nn.Linear."""

    model = SelfPruningNet(hidden_sizes=[16, 8])
    linear_modules = [module for module in model.modules() if isinstance(module, nn.Linear)]
    prunable_modules = [module for module in model.modules() if isinstance(module, PrunableLinear)]
    assert not linear_modules
    assert prunable_modules


def test_get_overall_sparsity_returns_float() -> None:
    """get_overall_sparsity should return a Python float."""

    model = SelfPruningNet(hidden_sizes=[16, 8])
    sparsity = model.get_overall_sparsity()
    assert isinstance(sparsity, float)


def test_model_parameters_include_gate_scores() -> None:
    """Named parameters must include gate_scores entries."""

    model = SelfPruningNet(hidden_sizes=[16, 8])
    parameter_names = [name for name, _ in model.named_parameters()]
    assert any("gate_scores" in name for name in parameter_names)
