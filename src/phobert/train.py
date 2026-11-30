"""Fine-tuning and evaluation pipeline for PhoBERT sentiment classification."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .dataset import (
    LABEL_NAMES,
    NUM_LABELS,
    PhoBERTSentimentDataset,
    build_collate_fn,
    load_split_dataframe,
    resolve_text_column,
)
from .model import (
    DEFAULT_PRETRAINED_NAME,
    forward_batch,
    load_phobert_model,
    load_phobert_tokenizer,
    resolve_device,
)

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate import compute_metrics, evaluate  # noqa: E402


@dataclass
class TrainingConfig:
    """Configuration for a PhoBERT fine-tuning run."""

    mode: str = "segmented"
    text_column: str | None = None
    run_name: str | None = None
    pretrained_name: str = DEFAULT_PRETRAINED_NAME
    train_path: str = "data/train_segmented.csv"
    dev_path: str = "data/dev_segmented.csv"
    test_path: str = "data/test_segmented.csv"
    results_dir: str = "results"
    predictions_dir: str = "results/phobert"
    models_dir: str = "models"
    logs_dir: str = "logs"
    max_length: int = 256
    batch_size: int = 32
    eval_batch_size: int = 64
    epochs: int = 5
    patience: int = 2
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    classifier_dropout: float | None = None
    class_weight_mode: str = "none"
    seed: int = 42
    num_workers: int = 0
    use_amp: bool = True
    device: str = "auto"

    def resolved_run_name(self) -> str:
        if self.run_name:
            return self.run_name
        suffix = f"_cw_{self.class_weight_mode}" if self.class_weight_mode != "none" else ""
        return f"phobert_{self.mode}{suffix}"


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(labels: list[int], mode: str) -> torch.Tensor | None:
    """Compute per-class loss weights to mitigate label imbalance when requested."""
    if mode == "none":
        return None
    counts = np.bincount(labels, minlength=NUM_LABELS).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Cannot compute class weights with zero-count classes: {counts.tolist()}")
    total = counts.sum()
    if mode == "inverse":
        weights = total / (NUM_LABELS * counts)
    elif mode == "sqrt_inv":
        weights = np.sqrt(total / (NUM_LABELS * counts))
    else:
        raise ValueError(f"Unsupported class_weight_mode '{mode}'. Choose from none, inverse, sqrt_inv.")
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def build_optimizer_and_scheduler(
    model: nn.Module,
    total_steps: int,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float,
) -> tuple[AdamW, Any]:
    """Create AdamW (excluding biases/LayerNorm from weight decay) and linear warmup scheduler."""
    from transformers import get_linear_schedule_with_warmup

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grouped_params = [
        {
            "params": [
                p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(grouped_params, lr=learning_rate)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(1, total_steps),
    )
    return optimizer, scheduler


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> dict[str, Any]:
    """Run inference over a DataLoader and return loss, metrics, predictions, and probabilities."""
    was_training = model.training
    model.eval()

    ids_all: list[str] = []
    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    probs_all: list[list[float]] = []
    loss_sum = 0.0
    total_examples = 0

    try:
        for batch in data_loader:
            logits, labels, _ = forward_batch(model, batch, device)
            loss = criterion(logits, labels)
            batch_size = labels.size(0)
            loss_sum += float(loss.item()) * batch_size
            total_examples += batch_size

            probs = torch.softmax(logits, dim=-1).cpu()
            preds = probs.argmax(dim=-1).tolist()

            ids_all.extend(batch["ids"])
            y_true_all.extend(labels.cpu().tolist())
            y_pred_all.extend(preds)
            probs_all.extend(probs.tolist())
    finally:
        model.train(was_training)

    if total_examples == 0:
        raise ValueError("Evaluation DataLoader yielded 0 samples")

    metrics = compute_metrics(y_true_all, y_pred_all)
    metrics["loss"] = loss_sum / total_examples
    return {
        "ids": ids_all,
        "y_true": y_true_all,
        "y_pred": y_pred_all,
        "probs": probs_all,
        "metrics": metrics,
    }


def save_predictions_csv(
    source_df: pd.DataFrame,
    inference_output: dict[str, Any],
    output_path: Path,
) -> Path:
    """Save per-example predictions and class probabilities joined safely by sample order/ID."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    probs = np.asarray(inference_output["probs"], dtype=np.float64)

    pred_df = pd.DataFrame(
        {
            "id": inference_output["ids"],
            "y_true": inference_output["y_true"],
            "y_pred": inference_output["y_pred"],
            "prob_negative": probs[:, 0],
            "prob_neutral": probs[:, 1],
            "prob_positive": probs[:, 2],
            "confidence": probs.max(axis=1),
        }
    )

    meta_cols = [c for c in ("id", "sentence", "clean_sentence", "segmented_sentence", "topic") if c in source_df.columns]
    merged = source_df[meta_cols].merge(pred_df, on="id", how="inner", validate="one_to_one")
    if len(merged) != len(source_df):
        raise RuntimeError(
            f"Prediction merge mismatch: expected {len(source_df)} rows, got {len(merged)}"
        )
    merged.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def _create_tb_writer(log_dir: Path) -> Any | None:
    """Create a TensorBoard SummaryWriter when tensorboard is installed."""
    try:
        from torch.utils.tensorboard import SummaryWriter

        tb_dir = log_dir / "tb"
        tb_dir.mkdir(parents=True, exist_ok=True)
        return SummaryWriter(log_dir=str(tb_dir))
    except Exception:
        return None


def _save_checkpoint(model: nn.Module, tokenizer: Any, checkpoint_dir: Path) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)


def train_and_evaluate(
    config: TrainingConfig,
    model: nn.Module | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Train PhoBERT with early stopping on dev macro-F1 and evaluate best checkpoint on test."""
    set_seed(config.seed)
    device = resolve_device(config.device)
    amp_enabled = bool(config.use_amp and device.type == "cuda")
    run_name = config.resolved_run_name()
    text_col = resolve_text_column(config.mode, config.text_column)

    train_df = load_split_dataframe(config.train_path, mode=config.mode, text_column=config.text_column)
    dev_df = load_split_dataframe(config.dev_path, mode=config.mode, text_column=config.text_column)
    test_df = load_split_dataframe(config.test_path, mode=config.mode, text_column=config.text_column)

    if tokenizer is None:
        tokenizer = load_phobert_tokenizer(config.pretrained_name)
    if model is None:
        model = load_phobert_model(
            config.pretrained_name,
            num_labels=NUM_LABELS,
            classifier_dropout=config.classifier_dropout,
        )
    model.to(device)

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1
    collate_fn = build_collate_fn(pad_token_id)

    train_ds = PhoBERTSentimentDataset(
        train_df["id"].tolist(),
        train_df[text_col].tolist(),
        train_df["sentiment"].tolist(),
        tokenizer=tokenizer,
        max_length=config.max_length,
    )
    dev_ds = PhoBERTSentimentDataset(
        dev_df["id"].tolist(),
        dev_df[text_col].tolist(),
        dev_df["sentiment"].tolist(),
        tokenizer=tokenizer,
        max_length=config.max_length,
    )
    test_ds = PhoBERTSentimentDataset(
        test_df["id"].tolist(),
        test_df[text_col].tolist(),
        test_df["sentiment"].tolist(),
        tokenizer=tokenizer,
        max_length=config.max_length,
    )

    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=config.num_workers,
        generator=generator,
        pin_memory=(device.type == "cuda"),
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    class_weights = compute_class_weights(train_df["sentiment"].tolist(), config.class_weight_mode)
    train_criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None
    )
    eval_criterion = nn.CrossEntropyLoss()

    total_steps = len(train_loader) * config.epochs
    optimizer, scheduler = build_optimizer_and_scheduler(
        model=model,
        total_steps=total_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    checkpoint_dir = Path(config.models_dir) / run_name
    log_dir = Path(config.logs_dir) / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    tb_writer = _create_tb_writer(log_dir)

    history: list[dict[str, Any]] = []
    best_dev_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    global_step = 0
    start_time = time.perf_counter()

    print(
        f"[{run_name}] device={device} amp={amp_enabled} text_col={text_col} "
        f"train={len(train_ds)} dev={len(dev_ds)} test={len(test_ds)}"
    )

    try:
        for epoch in range(1, config.epochs + 1):
            model.train()
            epoch_loss_sum = 0.0
            epoch_examples = 0

            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    logits, labels, _ = forward_batch(model, batch, device)
                    loss = train_criterion(logits, labels)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                batch_size = labels.size(0)
                epoch_loss_sum += float(loss.item()) * batch_size
                epoch_examples += batch_size
                global_step += 1

                if tb_writer is not None:
                    tb_writer.add_scalar("train/step_loss", float(loss.item()), global_step)
                    tb_writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

            train_loss = epoch_loss_sum / max(1, epoch_examples)
            dev_out = predict_loader(model, dev_loader, device, eval_criterion)
            dev_metrics = dev_out["metrics"]

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "dev_loss": dev_metrics["loss"],
                "dev_accuracy": dev_metrics["accuracy"],
                "dev_macro_f1": dev_metrics["macro_f1"],
                "dev_f1_negative": dev_metrics["f1_negative"],
                "dev_f1_neutral": dev_metrics["f1_neutral"],
                "dev_f1_positive": dev_metrics["f1_positive"],
                "lr": scheduler.get_last_lr()[0],
            }
            history.append(row)

            if tb_writer is not None:
                tb_writer.add_scalar("epoch/train_loss", train_loss, epoch)
                tb_writer.add_scalar("epoch/dev_loss", dev_metrics["loss"], epoch)
                tb_writer.add_scalar("epoch/dev_accuracy", dev_metrics["accuracy"], epoch)
                tb_writer.add_scalar("epoch/dev_macro_f1", dev_metrics["macro_f1"], epoch)
                tb_writer.add_scalar("epoch/dev_f1_neutral", dev_metrics["f1_neutral"], epoch)

            improved = dev_metrics["macro_f1"] > best_dev_macro_f1
            if improved:
                best_dev_macro_f1 = dev_metrics["macro_f1"]
                best_epoch = epoch
                epochs_without_improvement = 0
                _save_checkpoint(model, tokenizer, checkpoint_dir)
                marker = " *best*"
            else:
                epochs_without_improvement += 1
                marker = ""

            print(
                f"Epoch {epoch}/{config.epochs} | train_loss={train_loss:.4f} | "
                f"dev_loss={dev_metrics['loss']:.4f} | dev_acc={dev_metrics['accuracy']:.4f} | "
                f"dev_macro_f1={dev_metrics['macro_f1']:.4f} | "
                f"dev_f1_neutral={dev_metrics['f1_neutral']:.4f}{marker}"
            )

            if epochs_without_improvement >= config.patience:
                print(f"Early stopping at epoch {epoch} (patience={config.patience}, best_epoch={best_epoch}).")
                break
    finally:
        if tb_writer is not None:
            tb_writer.flush()
            tb_writer.close()

    elapsed_sec = time.perf_counter() - start_time

    curves_path = log_dir / "training_curves.csv"
    with open(curves_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    # Reload locked best dev checkpoint before running final dev/test evaluation.
    best_model = type(model).from_pretrained(checkpoint_dir)
    best_model.to(device)

    best_dev_out = predict_loader(best_model, dev_loader, device, eval_criterion)
    test_out = predict_loader(best_model, test_loader, device, eval_criterion)

    test_metrics = evaluate(
        test_df["sentiment"].tolist(),
        test_out["y_pred"],
        model_name=run_name,
        save_dir=config.results_dir,
        show_plot=False,
    )

    preds_dir = Path(config.predictions_dir)
    dev_pred_path = save_predictions_csv(
        dev_df, best_dev_out, preds_dir / f"{run_name}_dev_predictions.csv"
    )
    test_pred_path = save_predictions_csv(
        test_df, test_out, preds_dir / f"{run_name}_test_predictions.csv"
    )

    summary_payload = {
        "run_name": run_name,
        "text_column": text_col,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "elapsed_seconds": round(elapsed_sec, 2),
        "best_epoch": best_epoch,
        "config": asdict(config),
        "dev_metrics": best_dev_out["metrics"],
        "test_metrics": test_metrics,
        "artifacts": {
            "checkpoint_dir": str(checkpoint_dir),
            "curves_csv": str(curves_path),
            "dev_predictions_csv": str(dev_pred_path),
            "test_predictions_csv": str(test_pred_path),
            "metrics_json": str(Path(config.results_dir) / f"{run_name}_metrics.json"),
            "confusion_matrix_png": str(Path(config.results_dir) / f"{run_name}_cm.png"),
        },
    }
    summary_path = preds_dir / f"{run_name}_run_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    return summary_payload


def parse_args(argv: list[str] | None = None) -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Fine-tune PhoBERT on UIT-VSFC sentiment data.")
    parser.add_argument("--mode", choices=["segmented", "raw"], default="segmented")
    parser.add_argument("--text-column", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--pretrained-name", default=DEFAULT_PRETRAINED_NAME)
    parser.add_argument("--train-path", default="data/train_segmented.csv")
    parser.add_argument("--dev-path", default="data/dev_segmented.csv")
    parser.add_argument("--test-path", default="data/test_segmented.csv")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--predictions-dir", default="results/phobert")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--logs-dir", default="logs")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--class-weight-mode", choices=["none", "inverse", "sqrt_inv"], default="none")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    return TrainingConfig(
        mode=args.mode,
        text_column=args.text_column,
        run_name=args.run_name,
        pretrained_name=args.pretrained_name,
        train_path=args.train_path,
        dev_path=args.dev_path,
        test_path=args.test_path,
        results_dir=args.results_dir,
        predictions_dir=args.predictions_dir,
        models_dir=args.models_dir,
        logs_dir=args.logs_dir,
        max_length=args.max_length,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        epochs=args.epochs,
        patience=args.patience,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        classifier_dropout=args.dropout,
        class_weight_mode=args.class_weight_mode,
        seed=args.seed,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
        device=args.device,
    )


def main(argv: list[str] | None = None) -> None:
    config = parse_args(argv)
    summary = train_and_evaluate(config)
    print(f"Saved PhoBERT summary to {summary['artifacts']['metrics_json']}")


if __name__ == "__main__":
    main()
