#!/usr/bin/env python3
"""CLI training entrypoint for the self-pruning neural network."""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path
from typing import Any

import torch
import torch.optim as optim
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.self_pruning.losses import TotalLoss
from src.self_pruning.model import SelfPruningNet
from src.self_pruning.trainer import Trainer
from src.self_pruning.utils import (
    compute_metrics,
    count_parameters,
    get_cifar10_loaders,
    get_device,
    plot_gate_distribution,
    plot_training_curves,
    save_results,
    set_seed,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default_config.yaml"
RUN_ALL_LAMBDAS = [1e-5, 1e-4, 1e-3]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for training."""

    parser = argparse.ArgumentParser(description="Train Self-Pruning Neural Network on CIFAR-10")
    parser.add_argument("--lambda_sparse", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_sizes", type=int, nargs="+", default=[1024, 512, 256])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--run_all_lambdas", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--resume_checkpoint", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    return parser.parse_args()


def load_config(path: str | None) -> dict[str, Any]:
    """Load YAML configuration from disk."""

    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_history(history_path: Path) -> dict[str, list[float]] | None:
    """Load a saved training history file when resuming."""

    if not history_path.exists():
        return None
    with open(history_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def trim_history(history: dict[str, list[float]] | None, max_epochs: int) -> dict[str, list[float]] | None:
    """Trim saved history to the epoch count represented by the checkpoint."""

    if history is None:
        return None
    return {
        key: values[:max_epochs] if isinstance(values, list) else values
        for key, values in history.items()
    }


def resolve_num_workers(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Choose a dataloader worker count with a safe Windows default."""

    if args.num_workers is not None:
        return args.num_workers
    if platform.system() == "Windows":
        return 0
    return int(cfg.get("data", {}).get("num_workers", 4))


def run_single(lambda_sparse: float, args: argparse.Namespace, device: torch.device, cfg: dict[str, Any]) -> dict[str, Any]:
    """Train one model with a given lambda value."""

    run_dir = Path(args.output_dir)
    if args.run_all_lambdas:
        run_dir = run_dir / f"lambda_{lambda_sparse:.0e}"
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)

    print(f"\n{'=' * 60}")
    print(f"Training with lambda = {lambda_sparse}")
    print(f"Output dir: {run_dir}")
    print(f"{'=' * 60}")

    num_workers = resolve_num_workers(args, cfg)
    train_loader, val_loader, test_loader = get_cifar10_loaders(
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        num_workers=num_workers,
    )

    model = SelfPruningNet(hidden_sizes=args.hidden_sizes).to(device)
    print(f"Model parameters: {count_parameters(model)}")

    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=float(cfg.get("training", {}).get("weight_decay", 1e-4)),
    )
    loss_fn = TotalLoss(lambda_sparse=lambda_sparse)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        config={
            "output_dir": str(run_dir),
            "hidden_sizes": args.hidden_sizes,
            "lambda_sparse": lambda_sparse,
            "pruning_threshold": float(cfg.get("pruning", {}).get("threshold", 0.01)),
            "num_workers": num_workers,
        },
    )

    start_epoch = 0
    history = None
    resume_checkpoint = None
    if args.resume_checkpoint:
        resume_checkpoint = Path(args.resume_checkpoint)
    else:
        candidate_checkpoint = run_dir / "last_checkpoint.pt"
        if candidate_checkpoint.exists():
            resume_checkpoint = candidate_checkpoint
        elif (run_dir / "best_model.pt").exists():
            resume_checkpoint = run_dir / "best_model.pt"

    if resume_checkpoint and resume_checkpoint.exists():
        checkpoint = torch.load(resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint.get("epoch", 0))
        trainer.best_val_acc = float(checkpoint.get("best_val_accuracy", checkpoint.get("val_acc", 0.0)))
        history = trim_history(load_history(run_dir / "training_history.json"), start_epoch)
        print(f"Resuming from checkpoint: {resume_checkpoint}")
        print(f"Starting at epoch {start_epoch + 1} of {args.epochs}")

    if start_epoch >= args.epochs:
        print(
            f"Checkpoint already reached epoch {start_epoch}, which meets or exceeds --epochs {args.epochs}. "
            "Skipping training."
        )
        if history is None:
            history = load_history(run_dir / "training_history.json") or {}
    else:
        history = trainer.train(
            train_loader,
            val_loader,
            num_epochs=args.epochs,
            start_epoch=start_epoch,
            history=history,
        )

    checkpoint = torch.load(run_dir / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = compute_metrics(model, test_loader, device)
    sparsity_report = trainer.get_sparsity_report(threshold=0.01)

    save_results(history, run_dir / "training_history.json")
    save_results(sparsity_report, run_dir / "sparsity_report.json")
    plot_gate_distribution(model, lambda_sparse, run_dir / "gate_distribution.png")
    plot_training_curves(history, lambda_sparse, run_dir / "training_curves.png")

    results = {
        "lambda_sparse": lambda_sparse,
        "best_val_accuracy": max(history["val_acc"]),
        "test_accuracy": test_metrics["accuracy"],
        "test_loss": test_metrics["loss"],
        "final_sparsity_pct": sparsity_report["overall_sparsity"],
        "overall_sparsity": sparsity_report["overall_sparsity"],
        "epochs_trained": args.epochs,
        "hidden_sizes": args.hidden_sizes,
        "output_dir": str(run_dir),
    }
    save_results(results, run_dir / "summary.json")

    print(
        f"\n[done] lambda={lambda_sparse:.0e}  |  Best Acc: {results['best_val_accuracy']:.2f}%"
        f"  |  Sparsity: {results['final_sparsity_pct']:.1f}%"
    )
    return results


def main() -> None:
    """Run the CLI training workflow."""

    args = parse_args()
    cfg = load_config(args.config)
    device = get_device(args.device)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.run_all_lambdas:
        all_results = [run_single(lam, args, device, cfg) for lam in RUN_ALL_LAMBDAS]
        print(f"\n{'=' * 60}")
        print("FINAL COMPARISON TABLE")
        print(f"{'=' * 60}")
        print(f"{'Lambda':<12} {'Test Acc (%)':<16} {'Sparsity (%)':<15}")
        print("-" * 45)
        for result in all_results:
            print(
                f"{result['lambda_sparse']:<12.0e} "
                f"{result['test_accuracy']:<16.2f} "
                f"{result['final_sparsity_pct']:<15.1f}"
            )
        print(f"{'=' * 60}\n")
        save_results(all_results, Path(args.output_dir) / "all_results.json")
    else:
        run_single(args.lambda_sparse, args, device, cfg)


if __name__ == "__main__":
    main()
