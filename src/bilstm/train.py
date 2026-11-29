"""Training primitives; importing this module never starts training."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer


def validate_labels(labels: torch.Tensor, num_classes: int = 3) -> None:
    if labels.ndim != 1 or labels.dtype != torch.long:
        raise ValueError("labels must be a LongTensor with shape [batch]")
    if labels.numel() and ((labels < 0).any() or (labels >= num_classes).any()):
        raise ValueError(f"labels must be class IDs in [0, {num_classes - 1}]")


def _forward_batch(model: nn.Module, batch: dict[str, Any], device: torch.device):
    input_ids = batch["input_ids"].to(device)
    lengths = batch["lengths"]
    oov_vectors = batch["oov_vectors"].to(device)
    oov_mask = batch["oov_mask"].to(device)
    labels = batch["labels"].to(device)
    validate_labels(labels)
    logits = model(input_ids, lengths, oov_vectors=oov_vectors, oov_mask=oov_mask)
    if logits.ndim != 2 or logits.shape != (labels.shape[0], 3):
        raise ValueError("model must return [batch, 3] sentiment logits")
    return logits, labels


def train_one_epoch(
    model: nn.Module,
    data_loader,
    optimizer: Optimizer,
    device: torch.device | str = "cpu",
    gradient_clip_norm: float | None = 1.0,
) -> float:
    """Run one explicitly requested epoch and return example-weighted CE loss."""
    device = torch.device(device)
    criterion = nn.CrossEntropyLoss()
    model.train()
    loss_sum = 0.0
    example_count = 0
    for batch in data_loader:
        optimizer.zero_grad(set_to_none=True)
        logits, labels = _forward_batch(model, batch, device)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        if gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)
        optimizer.step()
        count = labels.shape[0]
        loss_sum += float(loss.detach()) * count
        example_count += count
    if example_count == 0:
        raise ValueError("training loader produced no examples")
    return loss_sum / example_count


@dataclass
class BestCheckpointSelector:
    """Select model state only by an explicitly supplied dev Macro-F1 value."""

    best_macro_f1: float = -math.inf
    best_epoch: int | None = None
    best_state_dict: dict[str, torch.Tensor] | None = None

    def update(self, dev_macro_f1: float, epoch: int, model: nn.Module) -> bool:
        score = float(dev_macro_f1)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("dev_macro_f1 must be finite and in [0, 1]")
        if epoch < 1:
            raise ValueError("epoch numbering starts at 1")
        if score <= self.best_macro_f1:
            return False
        self.best_macro_f1 = score
        self.best_epoch = epoch
        self.best_state_dict = copy.deepcopy(model.state_dict())
        return True


@dataclass(frozen=True)
class TrainingConfig:
    max_epochs: int = 30
    patience: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    gradient_clip_norm: float | None = 1.0

    def __post_init__(self) -> None:
        if self.max_epochs < 1 or self.patience < 1:
            raise ValueError("max_epochs and patience must be >= 1")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid optimizer parameters")
        if self.gradient_clip_norm is not None and self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive or None")


def fit(
    model: nn.Module,
    train_loader,
    dev_loader,
    config: TrainingConfig = TrainingConfig(),
    device: torch.device | str = "cpu",
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train with AdamW; early stop and restore the best dev Macro-F1 state.

    This function is intentionally not called at import time. A checkpoint, if
    requested, is written to the caller-provided path.
    """
    from .evaluate import evaluate_model

    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    selector = BestCheckpointSelector()
    history: list[dict[str, float]] = []
    epochs_without_improvement = 0

    for epoch in range(1, config.max_epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device, config.gradient_clip_norm
        )
        dev_metrics = evaluate_model(model, dev_loader, device=device)
        dev_macro_f1 = float(dev_metrics["macro_f1"])
        improved = selector.update(dev_macro_f1, epoch, model)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "dev_loss": float(dev_metrics["loss"]),
                "dev_macro_f1": dev_macro_f1,
            }
        )
        if improved:
            epochs_without_improvement = 0
            if checkpoint_path is not None:
                path = Path(checkpoint_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": selector.best_state_dict,
                        "best_epoch": epoch,
                        "selection_metric": "dev_macro_f1",
                        "best_dev_macro_f1": dev_macro_f1,
                        "weight_decay": config.weight_decay,
                        "gradient_clip_norm": config.gradient_clip_norm,
                    },
                    path,
                )
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= config.patience:
            break

    if selector.best_state_dict is None:
        raise RuntimeError("no valid dev Macro-F1 checkpoint was selected")
    model.load_state_dict(selector.best_state_dict)
    return {
        "best_epoch": selector.best_epoch,
        "best_dev_macro_f1": selector.best_macro_f1,
        "selection_metric": "dev_macro_f1",
        "training_config": {
            "max_epochs": config.max_epochs,
            "patience": config.patience,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "gradient_clip_norm": config.gradient_clip_norm,
        },
        "history": history,
    }
