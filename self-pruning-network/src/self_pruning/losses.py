"""Loss functions for self-pruning networks."""

from __future__ import annotations

import torch
from torch import nn

from .layers import PrunableLinear


class SparsityLoss(nn.Module):
    """L1 penalty applied to sigmoid gate values of all prunable layers.

    The constant-magnitude subgradient of L1 regularization keeps pressure on
    small gate values so they continue moving toward zero during optimization.
    """

    def forward(self, model: nn.Module) -> torch.Tensor:
        """Compute the summed L1 penalty over all gate values.

        Args:
            model: Model containing ``PrunableLinear`` layers.

        Returns:
            Scalar tensor with the total gate penalty.
        """

        # Start from a tensor on the model's device so the reduction is stable.
        total_gate_l1 = torch.tensor(0.0, device=next(model.parameters()).device)
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                # Applying sigmoid here keeps gate optimization differentiable.
                gates = torch.sigmoid(module.gate_scores)
                total_gate_l1 = total_gate_l1 + gates.sum()
        return total_gate_l1


class TotalLoss(nn.Module):
    """Combination of task cross-entropy and gate sparsity regularization.

    Args:
        lambda_sparse: Weight applied to the sparsity penalty.
    """

    def __init__(self, lambda_sparse: float = 1e-4):
        super().__init__()
        self.lambda_sparse = lambda_sparse
        self.ce_loss = nn.CrossEntropyLoss()
        self.sparsity_loss = SparsityLoss()

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor, model: nn.Module
    ) -> tuple[torch.Tensor, float, float]:
        """Compute the total loss and return scalar diagnostics.

        Args:
            logits: Raw model predictions of shape ``(batch_size, num_classes)``.
            targets: Integer class labels.
            model: Model containing the prunable layers.

        Returns:
            Tuple of total loss tensor, CE loss value, and sparsity loss value.
        """

        ce = self.ce_loss(logits, targets)
        sparse = self.sparsity_loss(model)
        total = ce + self.lambda_sparse * sparse
        return total, ce.item(), sparse.item()
