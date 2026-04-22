#!/usr/bin/env python3
"""Evaluation entrypoint for the self-pruning neural network."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.self_pruning.model import SelfPruningNet
from src.self_pruning.trainer import Trainer
from src.self_pruning.utils import (
    compute_metrics,
    get_cifar10_loaders,
    get_device,
    plot_gate_distribution,
    save_results,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for evaluation."""

    parser = argparse.ArgumentParser(description="Evaluate Self-Pruning Neural Network checkpoints")
    parser.add_argument("--checkpoint", type=str, default="./results/best_model.pt")
    parser.add_argument("--lambda_sparse", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./results/eval")
    parser.add_argument("--compare_all", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--hidden_sizes", type=int, nargs="+", default=[1024, 512, 256])
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def print_sparsity_table(report: dict[str, Any]) -> None:
    """Print a per-layer sparsity table to stdout."""

    print(f"{'Layer':<24} {'Total Weights':<14} {'Pruned':<10} {'Sparsity%':<10} {'Mean Gate':<10}")
    for layer in report["layers"]:
        print(
            f"{layer['name']:<24} {layer['total_weights']:<14} {layer['pruned_weights']:<10} "
            f"{layer['sparsity_pct']:<10.1f} {layer['mean_gate']:<10.3f}"
        )
    print(
        f"{'OVERALL':<24} {report['total_prunable_params']:<14} "
        f"{report['total_pruned_params']:<10} {report['overall_sparsity']:<10.1f}"
    )


def evaluate_single_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate a single checkpoint and save the results."""

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    hidden_sizes = checkpoint.get("config", {}).get("hidden_sizes", args.hidden_sizes)
    model = SelfPruningNet(hidden_sizes=hidden_sizes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    _, _, test_loader = get_cifar10_loaders(
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        num_workers=int(checkpoint.get("config", {}).get("num_workers", 4)),
    )
    metrics = compute_metrics(model, test_loader, device)
    trainer = Trainer(
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        loss_fn=torch.nn.CrossEntropyLoss(),
        device=device,
        config={"output_dir": str(output_dir), "pruning_threshold": args.threshold},
    )
    report = trainer.get_sparsity_report(threshold=args.threshold)

    print(f"Final test accuracy: {metrics['accuracy']:.2f}%")
    print_sparsity_table(report)

    plot_gate_distribution(model, args.lambda_sparse, output_dir / "gate_distribution.png")
    results = {
        "checkpoint": args.checkpoint,
        "test_accuracy": metrics["accuracy"],
        "test_loss": metrics["loss"],
        "overall_sparsity": report["overall_sparsity"],
        "threshold": args.threshold,
    }
    save_results(results, output_dir / "eval_results.json")
    return results


def compare_all_runs(results_root: str) -> list[dict[str, Any]]:
    """Collect summaries from multiple lambda runs and print a markdown table."""

    rows: list[dict[str, Any]] = []
    for summary_path in sorted(Path(results_root).glob("**/summary.json")):
        rows.append(json.loads(summary_path.read_text(encoding="utf-8")))

    print("| Lambda | Test Accuracy (%) | Sparsity (%) |")
    print("|--------|-------------------|--------------|")
    for row in rows:
        print(
            f"| {row['lambda_sparse']:.0e} | {row.get('test_accuracy', row.get('best_val_accuracy', 0.0)):.1f} "
            f"| {row.get('overall_sparsity', row.get('final_sparsity_pct', 0.0)):.1f} |"
        )
    return rows


def main() -> None:
    """Run the CLI evaluation workflow."""

    args = parse_args()
    results = evaluate_single_checkpoint(args)
    print(json.dumps(results, indent=2))
    if args.compare_all:
        compare_all_runs(args.compare_all)


if __name__ == "__main__":
    main()
