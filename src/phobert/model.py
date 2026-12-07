"""PhoBERT model/tokenizer loading and batch forward utilities."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .dataset import LABEL_NAMES, NUM_LABELS

DEFAULT_PRETRAINED_NAME = "vinai/phobert-base"


def resolve_device(device_arg: str = "auto") -> torch.device:
    """Resolve runtime device from string ('auto', 'cuda', or 'cpu')."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_phobert_tokenizer(model_name_or_path: str = DEFAULT_PRETRAINED_NAME) -> Any:
    """Load the Hugging Face tokenizer for PhoBERT or a saved checkpoint."""
    from transformers import AutoTokenizer

    try:
        # Thử load fast tokenizer trước (nếu môi trường có sentencepiece / tokenizer.json)
        return AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    except Exception:
        # Fallback về slow tokenizer ổn định của PhoBERT
        return AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)


def load_phobert_model(
    model_name_or_path: str = DEFAULT_PRETRAINED_NAME,
    num_labels: int = NUM_LABELS,
    classifier_dropout: float | None = None,
) -> nn.Module:
    """Load PhoBERT sequence classification model with explicit label mapping."""
    from transformers import AutoConfig, AutoModelForSequenceClassification

    id2label = {idx: name for idx, name in enumerate(LABEL_NAMES[:num_labels])}
    label2id = {name: idx for idx, name in id2label.items()}

    config = AutoConfig.from_pretrained(
        model_name_or_path,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    if classifier_dropout is not None:
        config.classifier_dropout = classifier_dropout

    return AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        config=config,
    )


def forward_batch(
    model: nn.Module,
    batch: dict[str, Any],
    device: torch.device,
    output_attentions: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...] | None]:
    """Move a collated batch to device and run a forward pass returning logits and labels."""
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        output_attentions=output_attentions,
    )
    attentions = getattr(outputs, "attentions", None) if output_attentions else None
    return outputs.logits, labels, attentions
