"""Dataset and dynamic-padding collation utilities for PhoBERT sentiment analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import torch
from torch.utils.data import Dataset

LABEL_NAMES: list[str] = ["negative", "neutral", "positive"]
NUM_LABELS: int = len(LABEL_NAMES)
VALID_LABELS: set[int] = {0, 1, 2}

MODE_TO_COLUMN: dict[str, str] = {
    "segmented": "segmented_sentence",
    "raw": "clean_sentence",
}


def resolve_text_column(mode: str, text_column: str | None = None) -> str:
    """Resolve CSV column name from segmentation mode or explicit override."""
    if text_column:
        return text_column
    if mode not in MODE_TO_COLUMN:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from {sorted(MODE_TO_COLUMN)}.")
    return MODE_TO_COLUMN[mode]


def load_split_dataframe(
    csv_path: str | Path,
    mode: str = "segmented",
    text_column: str | None = None,
) -> pd.DataFrame:
    """Load a dataset split CSV, validating required columns while keeping row order and IDs."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    col = resolve_text_column(mode, text_column)
    df = pd.read_csv(path)
    required = {"id", "sentiment", col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns {sorted(missing)} in {path}")

    labels = pd.to_numeric(df["sentiment"], errors="coerce")
    if labels.isna().any() or not set(labels.astype(int).unique()).issubset(VALID_LABELS):
        raise ValueError(f"Invalid sentiment labels found in {path}; expected subset of {sorted(VALID_LABELS)}")

    df = df.copy()
    df["sentiment"] = labels.astype(int)
    df[col] = df[col].fillna("").astype(str).str.strip()
    if (df[col] == "").any():
        empty_count = int((df[col] == "").sum())
        raise ValueError(f"Found {empty_count} empty texts in column '{col}' of {path}")

    return df


@dataclass(frozen=True)
class TokenizedSample:
    """Single tokenized sentence record with metadata for error analysis."""

    sample_id: str
    input_ids: list[int]
    attention_mask: list[int]
    label: int


class PhoBERTSentimentDataset(Dataset[TokenizedSample]):
    """PyTorch Dataset that tokenizes text once without premature batch padding."""

    def __init__(
        self,
        ids: list[str],
        texts: list[str],
        labels: list[int],
        tokenizer: Any,
        max_length: int = 256,
    ) -> None:
        if not (len(ids) == len(texts) == len(labels)):
            raise ValueError("ids, texts, and labels must have the same length")
        if max_length < 4:
            raise ValueError(f"max_length must be >= 4, got {max_length}")

        encoded = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.samples: list[TokenizedSample] = [
            TokenizedSample(
                sample_id=str(sample_id),
                input_ids=list(input_ids),
                attention_mask=list(attention_mask),
                label=int(label),
            )
            for sample_id, input_ids, attention_mask, label in zip(
                ids,
                encoded["input_ids"],
                encoded["attention_mask"],
                labels,
                strict=True,
            )
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> TokenizedSample:
        return self.samples[index]


def build_collate_fn(pad_token_id: int) -> Callable[[list[TokenizedSample]], dict[str, Any]]:
    """Create a collate_fn that dynamically pads each batch to its longest sequence."""

    def collate_batch(batch: list[TokenizedSample]) -> dict[str, Any]:
        if not batch:
            raise ValueError("Cannot collate an empty batch")

        max_len = max(len(item.input_ids) for item in batch)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[int] = []
        batch_ids: list[str] = []

        for item in batch:
            pad_len = max_len - len(item.input_ids)
            batch_input_ids.append(item.input_ids + [pad_token_id] * pad_len)
            # Padding tokens receive 0 in attention_mask so self-attention ignores them.
            batch_attention_mask.append(item.attention_mask + [0] * pad_len)
            batch_labels.append(item.label)
            batch_ids.append(item.sample_id)

        return {
            "ids": batch_ids,
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

    return collate_batch
