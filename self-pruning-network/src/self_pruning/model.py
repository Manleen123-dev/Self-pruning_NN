"""Model definitions for the self-pruning network."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .layers import PrunableLinear


DEFAULT_HIDDEN_SIZES = [1024, 512, 256]
INPUT_SIZE = 3 * 32 * 32
NUM_CLASSES = 10


class SelfPruningNet(nn.Module):
    """Fully connected CIFAR-10 classifier composed only of prunable layers.

    Args:
        hidden_sizes: Width of each hidden layer.
    """

    def __init__(self, hidden_sizes: Optional[list[int]] = None):
        super().__init__()
        hidden_sizes = hidden_sizes or DEFAULT_HIDDEN_SIZES

        layers: list[nn.Module] = []
        prev_size = INPUT_SIZE
        for hidden_size in hidden_sizes:
            layers.append(PrunableLinear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(0.3))
            prev_size = hidden_size

        layers.append(PrunableLinear(prev_size, NUM_CLASSES))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass on a batch of CIFAR-10 images."""

        x = x.view(x.size(0), -1)
        return self.network(x)

    def get_all_gates(self) -> list[torch.Tensor]:
        """Return flattened gate tensors from every prunable layer."""

        gates: list[torch.Tensor] = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates.append(module.get_gates().flatten())
        return gates

    def get_overall_sparsity(self, threshold: float = 1e-2) -> float:
        """Return the percentage of gates below the pruning threshold.

        Args:
            threshold: Gate values below this threshold count as pruned.

        Returns:
            Overall sparsity percentage in ``[0, 100]``.
        """

        total = 0
        pruned = 0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = module.get_gates()
                total += gates.numel()
                pruned += (gates < threshold).sum().item()
        return (pruned / total * 100.0) if total > 0 else 0.0

    def count_prunable_params(self) -> dict[str, int]:
        """Count the number of prunable weight parameters in the model."""

        total_weights = sum(
            module.weight.numel()
            for module in self.modules()
            if isinstance(module, PrunableLinear)
        )
        return {"total_prunable_weights": total_weights}
