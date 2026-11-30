"""Fine-tuning PhoBERT dùng HuggingFace Trainer (thay thế vòng lặp PyTorch thủ công)."""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import (
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from .dataset import (
    LABEL_NAMES,
    NUM_LABELS,
    PhoBERTSentimentDataset,
    build_collate_fn,
    load_split_dataframe,
    resolve_text_column,
)
from .metrics import hf_compute_metrics
from .model import (
    DEFAULT_PRETRAINED_NAME,
    load_phobert_model,
    load_phobert_tokenizer,
    resolve_device,
)

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate import evaluate as shared_evaluate  # noqa: E402  # shortcut: assumes 'evaluate' pkg not installed


@dataclass
class TrainingConfig:
    """Toàn bộ siêu tham số cho một lần fine-tune PhoBERT."""

    # Chế độ văn bản
    mode: str = "segmented"            # "segmented" hoặc "raw"
    text_column: str | None = None     # Ghi đè tên cột nếu cần

    # Tên và checkpoint
    run_name: str | None = None
    pretrained_name: str = DEFAULT_PRETRAINED_NAME

    # Đường dẫn dữ liệu
    train_path: str = "data/train_segmented.csv"
    dev_path:   str = "data/dev_segmented.csv"
    test_path:  str = "data/test_segmented.csv"

    # Thư mục đầu ra
    results_dir:     str = "results"
    predictions_dir: str = "results/phobert"
    models_dir:      str = "models"
    logs_dir:        str = "logs"

    # Siêu tham số huấn luyện
    max_length: int   = 256
    batch_size: int   = 32
    eval_batch_size: int = 64
    epochs:     int   = 5
    patience:   int   = 2
    learning_rate: float = 2e-5
    weight_decay:  float = 0.01
    warmup_ratio:  float = 0.1
    max_grad_norm: float = 1.0
    classifier_dropout: float | None = None
    seed: int = 42
    use_amp: bool = True          # fp16 khi có GPU
    device: str = "auto"
    class_weight_mode: str = "none"  # "none" | "inverse" | "sqrt_inv"

    def resolved_run_name(self) -> str:
        return self.run_name or f"phobert_{self.mode}"


# ---------------------------------------------------------------------------
# Hàm hỗ trợ
# ---------------------------------------------------------------------------

def _save_predictions_csv(
    source_df: pd.DataFrame,
    ids: list[str],
    y_true: list[int],
    y_pred: list[int],
    probs: np.ndarray,
    output_path: Path,
) -> Path:
    """Lưu kết quả dự đoán kèm xác suất từng lớp ra CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame({
        "id":            ids,
        "y_true":        y_true,
        "y_pred":        y_pred,
        "prob_negative": probs[:, 0],
        "prob_neutral":  probs[:, 1],
        "prob_positive": probs[:, 2],
        "confidence":    probs.max(axis=1),
    })
    meta_cols = [c for c in ("id", "sentence", "clean_sentence", "segmented_sentence", "topic")
                 if c in source_df.columns]
    merged = source_df[meta_cols].merge(pred_df, on="id", how="inner", validate="one_to_one")
    if len(merged) != len(source_df):
        raise RuntimeError(
            f"Prediction merge mismatch: expected {len(source_df)}, got {len(merged)}"
        )
    merged.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


# ---------------------------------------------------------------------------
# Weighted loss trainer (dùng khi class_weight_mode != "none")
# ---------------------------------------------------------------------------

def _compute_class_weights(labels: list[int], mode: str, num_classes: int, device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts = np.where(counts == 0, 1, counts)       # tránh chia 0
    if mode == "inverse":
        w = 1.0 / counts
    else:  # sqrt_inv
        w = 1.0 / np.sqrt(counts)
    w = w / w.sum() * num_classes                   # normalize để tổng = num_classes
    return torch.tensor(w, dtype=torch.float32, device=device)


class WeightedTrainer(Trainer):
    """HF Trainer dùng CrossEntropyLoss với class weights tính từ tập train."""

    def __init__(self, *args, class_weights: torch.Tensor, **kwargs):
        super().__init__(*args, **kwargs)
        self._class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss = torch.nn.functional.cross_entropy(
            logits, labels, weight=self._class_weights.to(logits.device)
        )
        return (loss, outputs) if return_outputs else loss


# ---------------------------------------------------------------------------
# Hàm chính
# ---------------------------------------------------------------------------

def train_and_evaluate(
    config: TrainingConfig,
    model=None,
    tokenizer=None,
) -> dict[str, Any]:
    """Fine-tune PhoBERT với HF Trainer và đánh giá checkpoint tốt nhất trên test."""

    run_name = config.resolved_run_name()
    text_col = resolve_text_column(config.mode, config.text_column)
    device   = resolve_device(config.device)

    # ── 1. Nạp dữ liệu ─────────────────────────────────────────────────────
    train_df = load_split_dataframe(config.train_path, mode=config.mode, text_column=config.text_column)
    dev_df   = load_split_dataframe(config.dev_path,   mode=config.mode, text_column=config.text_column)
    test_df  = load_split_dataframe(config.test_path,  mode=config.mode, text_column=config.text_column)

    # ── 2. Tokenizer & Model ─────────────────────────────────────────────────
    if tokenizer is None:
        tokenizer = load_phobert_tokenizer(config.pretrained_name)
    if model is None:
        model = load_phobert_model(
            config.pretrained_name,
            num_labels=NUM_LABELS,
            classifier_dropout=config.classifier_dropout,
        )

    # ── 3. Dataset (tokenize 1 lần duy nhất, không pad sớm) ─────────────────
    def make_ds(df: pd.DataFrame) -> PhoBERTSentimentDataset:
        return PhoBERTSentimentDataset(
            ids=df["id"].tolist(),
            texts=df[text_col].tolist(),
            labels=df["sentiment"].tolist(),
            tokenizer=tokenizer,
            max_length=config.max_length,
        )

    train_ds = make_ds(train_df)
    dev_ds   = make_ds(dev_df)
    test_ds  = make_ds(test_df)

    # build_collate_fn pads động từng batch và tương thích TokenizedSample.__getitem__.
    # Wrapper loại bỏ key 'ids' (string list) trước khi Trainer truyền batch vào model.
    _base_collate = build_collate_fn(tokenizer.pad_token_id)

    def data_collator(batch):
        out = _base_collate(batch)
        out.pop("ids", None)
        return out

    # ── 4. TrainingArguments ─────────────────────────────────────────────────
    output_dir = Path(config.models_dir) / run_name
    log_dir    = Path(config.logs_dir) / run_name
    fp16_on    = bool(config.use_amp and device.type == "cuda")

    # Tương thích cả transformers 4.x và 5.x (5.x bỏ overwrite_output_dir, logging_dir, warmup_ratio)
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(log_dir)
    steps_per_epoch = max(1, math.ceil(len(train_ds) / config.batch_size))
    warmup_steps = max(0, int(steps_per_epoch * config.epochs * config.warmup_ratio))

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": config.epochs,
        "per_device_train_batch_size": config.batch_size,
        "per_device_eval_batch_size": config.eval_batch_size,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "warmup_steps": warmup_steps,
        "max_grad_norm": config.max_grad_norm,
        "fp16": fp16_on,
        "use_cpu": device.type == "cpu",
        "seed": config.seed,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "save_total_limit": 1,
        "logging_steps": 50,
        "report_to": "tensorboard",
    }
    if "overwrite_output_dir" in ta_params:
        ta_kwargs["overwrite_output_dir"] = True
    if "logging_dir" in ta_params:
        ta_kwargs["logging_dir"] = str(log_dir)

    training_args = TrainingArguments(**ta_kwargs)

    # ── 5. Trainer ───────────────────────────────────────────────────────────
    trainer_cls = Trainer
    trainer_kwargs: dict[str, Any] = {}
    if config.class_weight_mode != "none":
        cw = _compute_class_weights(
            train_df["sentiment"].tolist(), config.class_weight_mode, NUM_LABELS, device
        )
        trainer_cls = WeightedTrainer
        trainer_kwargs["class_weights"] = cw

    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=data_collator,
        compute_metrics=hf_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=config.patience)],
        **trainer_kwargs,
    )

    # ── 6. Huấn luyện ───────────────────────────────────────────────────────
    print(f"[{run_name}] device={device} fp16={fp16_on} text_col={text_col}")
    trainer.train()

    # Lưu checkpoint hoàn chỉnh kèm tokenizer ra thư mục output_dir gốc
    if hasattr(trainer, "save_model"):
        trainer.save_model(str(output_dir))
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(output_dir))

    # ── 7. Lưu training curves ra CSV ────────────────────────────────────────
    history = trainer.state.log_history
    epoch_rows = [
        {
            "epoch":          r.get("epoch"),
            "train_loss":     r.get("loss"),
            "dev_loss":       r.get("eval_loss"),
            "dev_accuracy":   r.get("eval_accuracy"),
            "dev_macro_f1":   r.get("eval_macro_f1"),
            "dev_f1_neutral": r.get("eval_f1_neutral"),
            "lr":             r.get("learning_rate"),
        }
        for r in history
        if "eval_loss" in r
    ]
    curves_path = log_dir / "training_curves.csv"
    log_dir.mkdir(parents=True, exist_ok=True)
    if epoch_rows:
        with open(curves_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(epoch_rows[0].keys()))
            writer.writeheader()
            writer.writerows(epoch_rows)

    # ── 8. Đánh giá trên tập test bằng evaluate.py chung ────────────────────
    test_pred_output  = trainer.predict(test_ds)
    test_logits       = test_pred_output.predictions        # (N, 3)
    test_labels_true  = test_pred_output.label_ids.tolist()
    with torch.no_grad():
        test_probs    = torch.softmax(torch.tensor(test_logits, dtype=torch.float32), dim=-1).numpy()
    test_preds        = test_probs.argmax(axis=1).tolist()

    test_metrics = shared_evaluate(
        test_labels_true,
        test_preds,
        model_name=run_name,
        save_dir=config.results_dir,
        show_plot=False,
    )

    # ── 9. Lưu dự đoán chi tiết (kèm xác suất) ─────────────────────────────
    dev_pred_output = trainer.predict(dev_ds)
    with torch.no_grad():
        dev_probs = torch.softmax(
            torch.tensor(dev_pred_output.predictions, dtype=torch.float32), dim=-1
        ).numpy()
    dev_preds = dev_probs.argmax(axis=1).tolist()

    preds_dir = Path(config.predictions_dir)
    dev_pred_path = _save_predictions_csv(
        dev_df,
        ids=[s.sample_id for s in dev_ds.samples],
        y_true=dev_pred_output.label_ids.tolist(),
        y_pred=dev_preds,
        probs=dev_probs,
        output_path=preds_dir / f"{run_name}_dev_predictions.csv",
    )
    test_pred_path = _save_predictions_csv(
        test_df,
        ids=[s.sample_id for s in test_ds.samples],
        y_true=test_labels_true,
        y_pred=test_preds,
        probs=test_probs,
        output_path=preds_dir / f"{run_name}_test_predictions.csv",
    )

    # ── 10. Tóm tắt run ──────────────────────────────────────────────────────
    best_checkpoint = getattr(trainer.state, "best_model_checkpoint", None)
    # trainer.state.best_metric là giá trị macro_f1 tốt nhất (float)
    # trainer.state.epoch là epoch cuối; best_epoch lấy từ log_history
    best_log = next(
        (r for r in reversed(trainer.state.log_history)
         if r.get("eval_macro_f1") == trainer.state.best_metric),
        None,
    )
    best_epoch = best_log.get("epoch") if best_log else trainer.state.epoch
    summary = {
        "run_name":        run_name,
        "text_column":     text_col,
        "device":          str(device),
        "best_epoch":      best_epoch,
        "best_checkpoint": str(best_checkpoint),
        "config":          asdict(config),
        "dev_metrics":     trainer.state.best_metric,
        "test_metrics":    test_metrics,
        "artifacts": {
            "checkpoint_dir":       str(output_dir),
            "curves_csv":           str(curves_path),
            "dev_predictions_csv":  str(dev_pred_path),
            "test_predictions_csv": str(test_pred_path),
            "metrics_json":         str(Path(config.results_dir) / f"{run_name}_metrics.json"),
            "confusion_matrix_png": str(Path(config.results_dir) / f"{run_name}_cm.png"),
        },
    }
    summary_path = preds_dir / f"{run_name}_run_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> TrainingConfig:
    p = argparse.ArgumentParser(description="Fine-tune PhoBERT với HF Trainer.")
    p.add_argument("--mode",          choices=["segmented", "raw"], default="segmented")
    p.add_argument("--text-column",   default=None)
    p.add_argument("--run-name",      default=None)
    p.add_argument("--pretrained",    default=DEFAULT_PRETRAINED_NAME)
    p.add_argument("--train-path",    default="data/train_segmented.csv")
    p.add_argument("--dev-path",      default="data/dev_segmented.csv")
    p.add_argument("--test-path",     default="data/test_segmented.csv")
    p.add_argument("--results-dir",   default="results")
    p.add_argument("--predictions-dir", default="results/phobert")
    p.add_argument("--models-dir",    default="models")
    p.add_argument("--logs-dir",      default="logs")
    p.add_argument("--max-length",    type=int, default=256)
    p.add_argument("--batch-size",    type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--epochs",        type=int, default=5)
    p.add_argument("--patience",      type=int, default=2)
    p.add_argument("--lr",            type=float, default=2e-5)
    p.add_argument("--weight-decay",  type=float, default=0.01)
    p.add_argument("--warmup-ratio",  type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--dropout",       type=float, default=None)
    p.add_argument("--class-weight-mode", choices=["none", "inverse", "sqrt_inv"], default="none")
    p.add_argument("--seed",          type=int, default=42)
    p.add_argument("--no-amp",        action="store_true")
    p.add_argument("--device",        default="auto")
    a = p.parse_args(argv)
    return TrainingConfig(
        mode=a.mode, text_column=a.text_column, run_name=a.run_name,
        pretrained_name=a.pretrained,
        train_path=a.train_path, dev_path=a.dev_path, test_path=a.test_path,
        results_dir=a.results_dir, predictions_dir=a.predictions_dir,
        models_dir=a.models_dir, logs_dir=a.logs_dir,
        max_length=a.max_length, batch_size=a.batch_size,
        eval_batch_size=a.eval_batch_size, epochs=a.epochs, patience=a.patience,
        learning_rate=a.lr, weight_decay=a.weight_decay, warmup_ratio=a.warmup_ratio,
        max_grad_norm=a.max_grad_norm, classifier_dropout=a.dropout,
        class_weight_mode=a.class_weight_mode,
        seed=a.seed, use_amp=not a.no_amp, device=a.device,
    )


def main(argv: list[str] | None = None) -> None:
    config = parse_args(argv)
    summary = train_and_evaluate(config)
    print(f"\nDone! Kết quả lưu tại: {summary['artifacts']['metrics_json']}")


if __name__ == "__main__":
    main()
