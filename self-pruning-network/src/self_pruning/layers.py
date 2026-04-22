"""Prunable neural network layers."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class PrunableLinear(nn.Module):
    """Linear layer with learnable sigmoid gates for soft pruning.

    Args:
        in_features: Number of input features.
        out_features: Number of output features.
        bias: Whether to include a learnable bias term.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.gate_scores)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply a fresh sigmoid gate mask at every forward pass.

        Args:
            x: Input tensor of shape ``(..., in_features)``.

        Returns:
            Output tensor of shape ``(..., out_features)``.
        """

        # Gates are computed on the fly so gradients flow through gate_scores.
        gates = torch.sigmoid(self.gate_scores)
        # Soft-pruned weights keep the operation differentiable during training.
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return detached gate probabilities for analysis."""

        return torch.sigmoid(self.gate_scores).detach()

    def get_sparsity(self, threshold: float = 1e-2) -> float:
        """Return the fraction of gates below the pruning threshold.

        Args:
            threshold: Gate values below this threshold count as pruned.

        Returns:
            Fraction of pruned gates in ``[0, 1]``.
        """

        gates = self.get_gates()
        return (gates < threshold).float().mean().item()

    def extra_repr(self) -> str:
        """Return a concise representation used by ``nn.Module``."""

        return (
            f"in_features={self.weight.shape[1]}, "
            f"out_features={self.weight.shape[0]}"
        )
