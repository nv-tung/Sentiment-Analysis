"""Evaluation metrics for a locked checkpoint; no model selection on test."""

from __future__ import annotations

from typing import Any

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn

from .train import _forward_batch


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    data_loader,
    device: torch.device | str = "cpu",
    include_examples: bool = False,
) -> dict[str, Any]:
    device = torch.device(device)
    model.to(device)
    was_training = model.training
    model.eval()
    labels_all: list[int] = []
    predictions: list[int] = []
    examples: list[dict[str, Any]] = []
    loss_sum = 0.0
    count = 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    try:
        for batch in data_loader:
            logits, labels = _forward_batch(model, batch, device)
            loss_sum += float(criterion(logits, labels))
            batch_predictions = logits.argmax(dim=1).cpu().tolist()
            predictions.extend(batch_predictions)
            labels_all.extend(labels.cpu().tolist())
            if include_examples:
                probabilities = torch.softmax(logits, dim=1).cpu().tolist()
                for index, (truth, prediction, probs) in enumerate(
                    zip(labels.cpu().tolist(), batch_predictions, probabilities, strict=True)
                ):
                    examples.append({
                        "row_index": batch["row_indices"][index],
                        "text": " ".join(batch["tokens"][index]),
                        "label": int(truth),
                        "prediction": int(prediction),
                        "confidence": float(probs[prediction]),
                    })
            count += labels.shape[0]
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("evaluation loader produced no examples")
    fixed_labels = [0, 1, 2]
    result = {
        "loss": loss_sum / count,
        "accuracy": float(accuracy_score(labels_all, predictions)),
        "macro_f1": float(f1_score(labels_all, predictions, labels=fixed_labels, average="macro", zero_division=0)),
        "per_class": classification_report(
            labels_all,
            predictions,
            labels=fixed_labels,
            target_names=["negative", "neutral", "positive"],
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            labels_all, predictions, labels=fixed_labels
        ).tolist(),
        "support": {str(label): labels_all.count(label) for label in fixed_labels},
    }
    if include_examples:
        result["examples"] = examples
    return result
