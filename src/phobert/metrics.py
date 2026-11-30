"""compute_metrics wrapper cho HuggingFace Trainer.

Trainer truyền vào một EvalPrediction(predictions, label_ids).
predictions: numpy array shape (N, 3) — logits hoặc probabilities.
label_ids  : numpy array shape (N,)   — nhãn thật.
"""

from __future__ import annotations

import numpy as np
from transformers import EvalPrediction


def hf_compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
    """Tính accuracy, macro-F1 và F1 từng lớp cho HF Trainer."""
    from sklearn.metrics import accuracy_score, f1_score

    logits, labels = eval_pred.predictions, eval_pred.label_ids
    preds = np.argmax(logits, axis=-1)

    label_list = [0, 1, 2]
    f1_each = f1_score(labels, preds, labels=label_list, average=None, zero_division=0)
    return {
        "accuracy":    float(accuracy_score(labels, preds)),
        "macro_f1":    float(f1_score(labels, preds, labels=label_list, average="macro", zero_division=0)),
        "f1_negative": float(f1_each[0]),
        "f1_neutral":  float(f1_each[1]),
        "f1_positive": float(f1_each[2]),
    }
