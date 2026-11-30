"""Run both PhoBERT segmentation experiments (segmented vs raw) and summarize results."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .train import SRC_DIR, TrainingConfig, train_and_evaluate

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate import summarize  # noqa: E402


def run_all(
    modes: list[str],
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 2e-5,
    max_length: int = 256,
    patience: int = 2,
    class_weight_mode: str = "none",
    seed: int = 42,
    results_dir: str = "results",
    predictions_dir: str = "results/phobert",
    device: str = "auto",
) -> list[dict]:
    """Run PhoBERT across requested modes and write a comparison CSV."""
    summaries = []
    for mode in modes:
        cfg = TrainingConfig(
            mode=mode,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=lr,
            max_length=max_length,
            patience=patience,
            class_weight_mode=class_weight_mode,
            seed=seed,
            results_dir=results_dir,
            predictions_dir=predictions_dir,
            device=device,
        )
        summaries.append(train_and_evaluate(cfg))

    comparison_path = Path(predictions_dir) / "phobert_segmentation_comparison.csv"
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    with open(comparison_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "run_name",
            "mode",
            "text_column",
            "best_epoch",
            "dev_macro_f1",
            "test_accuracy",
            "test_macro_f1",
            "test_f1_negative",
            "test_f1_neutral",
            "test_f1_positive",
            "elapsed_seconds",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in summaries:
            writer.writerow(
                {
                    "run_name": s["run_name"],
                    "mode": s["config"]["mode"],
                    "text_column": s["text_column"],
                    "best_epoch": s["best_epoch"],
                    "dev_macro_f1": s["dev_metrics"]["macro_f1"],
                    "test_accuracy": s["test_metrics"]["accuracy"],
                    "test_macro_f1": s["test_metrics"]["macro_f1"],
                    "test_f1_negative": s["test_metrics"]["f1_negative"],
                    "test_f1_neutral": s["test_metrics"]["f1_neutral"],
                    "test_f1_positive": s["test_metrics"]["f1_positive"],
                    "elapsed_seconds": s["elapsed_seconds"],
                }
            )

    print("\n===== Overall Model Summary =====")
    summarize(results_dir)
    print(f"\nSaved PhoBERT comparison table to {comparison_path}")
    return summaries


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run PhoBERT segmented vs raw experiments.")
    parser.add_argument("--modes", nargs="+", default=["segmented", "raw"], choices=["segmented", "raw"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--class-weight-mode", choices=["none", "inverse", "sqrt_inv"], default="none")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--predictions-dir", default="results/phobert")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    run_all(
        modes=args.modes,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        patience=args.patience,
        class_weight_mode=args.class_weight_mode,
        seed=args.seed,
        results_dir=args.results_dir,
        predictions_dir=args.predictions_dir,
        device=args.device,
    )


if __name__ == "__main__":
    main()
