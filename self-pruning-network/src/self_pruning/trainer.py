"""Training utilities for the self-pruning network."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn
from tqdm.auto import tqdm

from .layers import PrunableLinear


LOGGER = logging.getLogger(__name__)
DEFAULT_PRUNING_THRESHOLD = 1e-2


class Trainer:
    """Encapsulate training, evaluation, and checkpoint management.

    Args:
        model: Model to optimize.
        optimizer: Torch optimizer instance.
        loss_fn: Callable loss module returning total, CE, and sparse terms.
        device: Device used for computation.
        config: Training configuration dictionary.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: torch.device,
        config: dict[str, Any],
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.config = config
        self.best_val_acc = 0.0
        self.output_dir = Path(config.get("output_dir", "./results"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.best_checkpoint_path = self.output_dir / "best_model.pt"
        self.last_checkpoint_path = self.output_dir / "last_checkpoint.pt"
        self.history_path = self.output_dir / "training_history.json"

    def train_epoch(self, dataloader: torch.utils.data.DataLoader) -> dict[str, float]:
        """Run one training epoch.

        Args:
            dataloader: Iterable of training batches.

        Returns:
            Dictionary with loss, CE loss, sparse loss, and accuracy.
        """

        self.model.train()
        total_loss = 0.0
        total_ce = 0.0
        total_sparse = 0.0
        correct = 0
        total = 0

        progress = tqdm(dataloader, desc="Train", leave=False)
        for inputs, targets in progress:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(inputs)
            loss, ce, sparse = self.loss_fn(logits, targets, self.model)
            loss.backward()
            self.optimizer.step()

            batch_size = targets.size(0)
            total += batch_size
            total_loss += loss.item() * batch_size
            total_ce += ce * batch_size
            total_sparse += sparse * batch_size
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            progress.set_postfix(
                loss=f"{total_loss / max(total, 1):.4f}",
                acc=f"{correct / max(total, 1) * 100:.1f}%",
            )

        return {
            "loss": total_loss / max(total, 1),
            "ce_loss": total_ce / max(total, 1),
            "sparse_loss": total_sparse / max(total, 1),
            "accuracy": correct / max(total, 1) * 100.0,
        }

    def evaluate(self, dataloader: torch.utils.data.DataLoader) -> dict[str, float]:
        """Evaluate on a dataloader without gradient updates.

        Args:
            dataloader: Iterable of evaluation batches.

        Returns:
            Dictionary with average loss and accuracy.
        """

        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            progress = tqdm(dataloader, desc="Eval", leave=False)
            for inputs, targets in progress:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                logits = self.model(inputs)
                loss, _, _ = self.loss_fn(logits, targets, self.model)

                batch_size = targets.size(0)
                total += batch_size
                total_loss += loss.item() * batch_size
                preds = logits.argmax(dim=1)
                correct += (preds == targets).sum().item()
                progress.set_postfix(
                    loss=f"{total_loss / max(total, 1):.4f}",
                    acc=f"{correct / max(total, 1) * 100:.1f}%",
                )

        return {
            "loss": total_loss / max(total, 1),
            "accuracy": correct / max(total, 1) * 100.0,
        }

    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        num_epochs: int,
        start_epoch: int = 0,
        history: dict[str, list[float]] | None = None,
    ) -> dict[str, list[float]]:
        """Run the full training loop and save the best checkpoint.

        Args:
            train_loader: Training dataloader.
            val_loader: Validation dataloader.
            num_epochs: Number of epochs to train.

        Returns:
            History dictionary containing per-epoch metrics.
        """

        if history is None:
            history = {
                "train_loss": [],
                "train_ce_loss": [],
                "train_sparse_loss": [],
                "train_accuracy": [],
                "train_acc": [],
                "val_loss": [],
                "val_accuracy": [],
                "val_acc": [],
                "sparsity": [],
            }

        for epoch in range(start_epoch + 1, num_epochs + 1):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            sparsity = self.model.get_overall_sparsity(
                self.config.get("pruning_threshold", DEFAULT_PRUNING_THRESHOLD)
            )

            history["train_loss"].append(train_metrics["loss"])
            history["train_ce_loss"].append(train_metrics["ce_loss"])
            history["train_sparse_loss"].append(train_metrics["sparse_loss"])
            history["train_accuracy"].append(train_metrics["accuracy"])
            history["train_acc"].append(train_metrics["accuracy"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_accuracy"].append(val_metrics["accuracy"])
            history["val_acc"].append(val_metrics["accuracy"])
            history["sparsity"].append(sparsity)

            LOGGER.info(
                "Epoch [%s/%s] Train Loss: %.4f | Val Loss: %.4f | Val Acc: %.2f%% | Sparsity: %.1f%%",
                epoch,
                num_epochs,
                train_metrics["loss"],
                val_metrics["loss"],
                val_metrics["accuracy"],
                sparsity,
            )

            self._save_last_checkpoint(epoch, val_metrics["accuracy"], sparsity)
            self._save_history(history)

            if val_metrics["accuracy"] > self.best_val_acc:
                self.best_val_acc = val_metrics["accuracy"]
                self._save_checkpoint(epoch, val_metrics["accuracy"], sparsity)

        return history

    def get_sparsity_report(self, threshold: float = DEFAULT_PRUNING_THRESHOLD) -> dict[str, Any]:
        """Return per-layer and overall sparsity statistics.

        Args:
            threshold: Gate values below this threshold count as pruned.

        Returns:
            Dictionary with aggregate and per-layer sparsity metrics.
        """

        layers: list[dict[str, Any]] = []
        total_prunable = 0
        total_pruned = 0

        layer_index = 0
        for module in self.model.modules():
            if isinstance(module, PrunableLinear):
                gates = module.get_gates()
                pruned = int((gates < threshold).sum().item())
                total = gates.numel()
                layer_index += 1
                sparsity_pct = pruned / max(total, 1) * 100.0
                layers.append(
                    {
                        "layer": f"prunable_linear_{layer_index}",
                        "name": f"prunable_linear_{layer_index}",
                        "num_params": total,
                        "num_pruned": pruned,
                        "total_weights": total,
                        "pruned_weights": pruned,
                        "sparsity_percent": sparsity_pct,
                        "sparsity_pct": sparsity_pct,
                        "mean_gate": float(gates.mean().item()),
                    }
                )
                total_prunable += total
                total_pruned += pruned

        overall_sparsity = total_pruned / max(total_prunable, 1) * 100.0
        return {
            "threshold": threshold,
            "overall_sparsity": overall_sparsity,
            "overall_sparsity_percent": overall_sparsity,
            "layers": layers,
            "total_prunable_params": total_prunable,
            "total_pruned_params": total_pruned,
        }

    def _build_checkpoint(self, epoch: int, val_acc: float, sparsity: float) -> dict[str, Any]:
        """Build a serializable training checkpoint payload."""

        return {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_acc": val_acc,
            "best_val_accuracy": self.best_val_acc,
            "sparsity": sparsity,
            "config": self.config,
            "sparsity_report": self.get_sparsity_report(
                self.config.get("pruning_threshold", DEFAULT_PRUNING_THRESHOLD)
            ),
        }

    def _save_checkpoint(self, epoch: int, val_acc: float, sparsity: float) -> None:
        """Persist the best-performing checkpoint.

        Args:
            epoch: Epoch index associated with the checkpoint.
            val_acc: Validation accuracy at save time.
            sparsity: Overall sparsity percentage at save time.
        """
        checkpoint = self._build_checkpoint(epoch, val_acc, sparsity)
        try:
            torch.save(checkpoint, self.best_checkpoint_path)
        except OSError as exc:
            LOGGER.exception("Failed to save checkpoint to %s", self.best_checkpoint_path)
            raise RuntimeError(
                f"Unable to save checkpoint to {self.best_checkpoint_path}"
            ) from exc

    def _save_last_checkpoint(self, epoch: int, val_acc: float, sparsity: float) -> None:
        """Persist the latest checkpoint so interrupted runs can resume."""

        checkpoint = self._build_checkpoint(epoch, val_acc, sparsity)
        try:
            torch.save(checkpoint, self.last_checkpoint_path)
        except OSError as exc:
            LOGGER.exception("Failed to save checkpoint to %s", self.last_checkpoint_path)
            raise RuntimeError(
                f"Unable to save checkpoint to {self.last_checkpoint_path}"
            ) from exc

    def _save_history(self, history: dict[str, list[float]]) -> None:
        """Persist training history after each epoch for recovery."""

        try:
            self.history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        except OSError as exc:
            LOGGER.exception("Failed to save history to %s", self.history_path)
            raise RuntimeError(f"Unable to save history to {self.history_path}") from exc
