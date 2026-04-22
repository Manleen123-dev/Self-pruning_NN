"""Unit tests for prunable layers."""

from __future__ import annotations

import torch
from torch import nn

from self_pruning.layers import PrunableLinear


def test_prunable_linear_output_shape() -> None:
    """Forward pass returns correct shape."""

    layer = PrunableLinear(4, 3)
    inputs = torch.randn(5, 4)
    outputs = layer(inputs)
    assert outputs.shape == (5, 3)


def test_gate_scores_is_parameter() -> None:
    """gate_scores must be registered as nn.Parameter."""

    layer = PrunableLinear(4, 3)
    assert isinstance(layer.gate_scores, nn.Parameter)


def test_gates_in_zero_one_range() -> None:
    """Sigmoid output must be in [0, 1]."""

    layer = PrunableLinear(4, 3)
    gates = layer.get_gates()
    assert torch.all(gates >= 0.0)
    assert torch.all(gates <= 1.0)


def test_gradients_flow_through_weight() -> None:
    """Gradient w.r.t. weight must be non-None after backward."""

    layer = PrunableLinear(4, 3)
    outputs = layer(torch.randn(6, 4)).sum()
    outputs.backward()
    assert layer.weight.grad is not None


def test_gradients_flow_through_gate_scores() -> None:
    """Gradient w.r.t. gate_scores must be non-None after backward."""

    layer = PrunableLinear(4, 3)
    outputs = layer(torch.randn(6, 4)).sum()
    outputs.backward()
    assert layer.gate_scores.grad is not None


def test_zero_gate_zeros_output() -> None:
    """When gate_scores -> -inf, gates -> 0, output should be near zero."""

    layer = PrunableLinear(4, 3, bias=False)
    with torch.no_grad():
        layer.gate_scores.fill_(-100.0)
    outputs = layer(torch.randn(5, 4))
    assert torch.allclose(outputs, torch.zeros_like(outputs), atol=1e-5)


def test_high_gate_passes_weight() -> None:
    """When gate_scores -> +inf, gates -> 1, pruned_weights approx weight."""

    layer = PrunableLinear(4, 3, bias=False)
    inputs = torch.randn(5, 4)
    with torch.no_grad():
        layer.gate_scores.fill_(100.0)
    outputs = layer(inputs)
    expected = nn.functional.linear(inputs, layer.weight, None)
    assert torch.allclose(outputs, expected, atol=1e-5)


def test_layer_matches_standard_linear_when_gates_are_one() -> None:
    """PrunableLinear with all-ones gates == nn.Linear with same weights."""

    prunable = PrunableLinear(4, 3)
    linear = nn.Linear(4, 3)
    with torch.no_grad():
        prunable.gate_scores.fill_(100.0)
        linear.weight.copy_(prunable.weight)
        linear.bias.copy_(prunable.bias)
    inputs = torch.randn(2, 4)
    assert torch.allclose(prunable(inputs), linear(inputs), atol=1e-5)


def test_extra_repr() -> None:
    """extra_repr returns expected string."""

    layer = PrunableLinear(4, 3)
    assert layer.extra_repr() == "in_features=4, out_features=3"


def test_get_sparsity() -> None:
    """get_sparsity() returns value in [0, 1]."""

    layer = PrunableLinear(4, 3)
    sparsity = layer.get_sparsity()
    assert 0.0 <= sparsity <= 1.0
