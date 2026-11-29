"""CSV datasets, E1/E2 row-alignment checks, and dynamic batch collation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .vocabulary import Vocabulary, tokenize


LABEL_IDS = frozenset({0, 1, 2})
TEXT_COLUMNS = {"E1": "clean_sentence", "E2": "segmented_sentence"}


@dataclass(frozen=True)
class Example:
    text: str
    tokens: tuple[str, ...]
    label: int
    row_index: int


class SentimentDataset(Dataset[dict[str, Any]]):
    """One view (E1 or E2) of a split; the source frame is never modified."""

    def __init__(
        self,
        frame: pd.DataFrame,
        text_column: str,
        split: str,
        max_length: int = 128,
    ) -> None:
        if text_column not in {"clean_sentence", "segmented_sentence"}:
            raise ValueError(f"unsupported text column: {text_column}")
        if max_length < 1:
            raise ValueError("max_length must be >= 1")
        required = {text_column, "sentiment"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"missing required columns: {sorted(missing)}")

        examples: list[Example] = []
        texts = frame[text_column].tolist()
        labels = frame["sentiment"].tolist()
        for row_index, (text, label) in enumerate(zip(texts, labels, strict=True)):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"empty or non-string text at row {row_index} in {split}")
            if pd.isna(label) or int(label) != label or int(label) not in LABEL_IDS:
                raise ValueError(f"invalid sentiment label at row {row_index}: {label!r}")
            tokens = tokenize(text)[:max_length]
            if not tokens:
                raise ValueError(f"empty token sequence at row {row_index} in {split}")
            examples.append(Example(text, tuple(tokens), int(label), row_index))

        self.text_column = text_column
        self.split = split
        self.max_length = max_length
        self.examples = tuple(examples)

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        text_column: str,
        split: str,
        max_length: int = 128,
    ) -> "SentimentDataset":
        return cls(pd.read_csv(csv_path), text_column, split, max_length)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        return {
            "text": example.text,
            "tokens": list(example.tokens),
            "label": example.label,
            "row_index": example.row_index,
            "split": self.split,
        }


def assert_ablation_alignment(e1: SentimentDataset, e2: SentimentDataset) -> None:
    """Require E1/E2 to preserve row order and sentiment labels exactly."""
    if e1.split != e2.split or len(e1) != len(e2):
        raise ValueError("E1/E2 split names and row counts must match")
    for left, right in zip(e1.examples, e2.examples, strict=True):
        if left.row_index != right.row_index or left.label != right.label:
            raise ValueError(f"E1/E2 row or label mismatch at row {left.row_index}")


def load_ablation_splits(
    csv_paths: Mapping[str, str | Path], max_length: int = 128
) -> dict[str, dict[str, SentimentDataset]]:
    """Load paired E1/E2 views for train/dev/test from the same CSV rows."""
    expected_splits = {"train", "dev", "test"}
    if set(csv_paths) != expected_splits:
        raise ValueError(f"csv_paths keys must be {sorted(expected_splits)}")
    paired: dict[str, dict[str, SentimentDataset]] = {}
    for split in ("train", "dev", "test"):
        frame = pd.read_csv(csv_paths[split])
        paired[split] = {
            "E1": SentimentDataset(frame, TEXT_COLUMNS["E1"], split, max_length),
            "E2": SentimentDataset(frame, TEXT_COLUMNS["E2"], split, max_length),
        }
        assert_ablation_alignment(paired[split]["E1"], paired[split]["E2"])
    return paired


def find_cross_split_overlaps(
    paired_splits: Mapping[str, Mapping[str, SentimentDataset]],
) -> dict[str, dict[str, int]]:
    """Report exact processed-text overlap; does not remove or alter examples."""
    result: dict[str, dict[str, int]] = {}
    split_pairs = (("train", "dev"), ("train", "test"), ("dev", "test"))
    for view in ("E1", "E2"):
        result[view] = {}
        for left_name, right_name in split_pairs:
            left = {row.text for row in paired_splits[left_name][view].examples}
            right = {row.text for row in paired_splits[right_name][view].examples}
            result[view][f"{left_name}/{right_name}"] = len(left & right)
    return result


def collate_examples(
    batch: Sequence[Mapping[str, Any]],
    vocabulary: Vocabulary,
    vector_provider: Any | None = None,
    embedding_dim: int = 300,
) -> dict[str, Any]:
    """Right-pad a batch and preserve a distinct pretrained vector per OOV token.

    The vocabulary is not updated here. OOV words retain the shared UNK ID for
    bookkeeping, while ``oov_vectors`` carries their token-specific fastText
    subword vectors directly into the model.
    """
    if not batch:
        raise ValueError("cannot collate an empty batch")
    if not vocabulary.is_fitted:
        raise RuntimeError("vocabulary must be fitted on train text before collation")
    if embedding_dim < 1:
        raise ValueError("embedding_dim must be >= 1")

    lengths = [len(item["tokens"]) for item in batch]
    if any(length < 1 for length in lengths):
        raise ValueError("all sequences must contain at least one token")
    width = max(lengths)
    ids = torch.full((len(batch), width), vocabulary.pad_idx, dtype=torch.long)
    oov_vectors = torch.zeros((len(batch), width, embedding_dim), dtype=torch.float32)
    oov_mask = torch.zeros((len(batch), width), dtype=torch.bool)

    for row, item in enumerate(batch):
        for col, token in enumerate(item["tokens"]):
            token_id = vocabulary.token_to_id.get(token)
            if token_id is None:
                if vector_provider is None:
                    raise RuntimeError(
                        f"OOV token {token!r} requires a fastText vector provider"
                    )
                vector = np.asarray(vector_provider.get_word_vector(token), dtype=np.float32)
                if vector.shape != (embedding_dim,):
                    raise ValueError(
                        f"fastText vector for {token!r} has shape {vector.shape}, "
                        f"expected {(embedding_dim,)}"
                    )
                if not np.isfinite(vector).all():
                    raise ValueError(f"fastText vector for {token!r} is not finite")
                token_id = vocabulary.unk_idx
                oov_vectors[row, col] = torch.from_numpy(vector.copy())
                oov_mask[row, col] = True
            ids[row, col] = token_id

    labels = torch.tensor([int(item["label"]) for item in batch], dtype=torch.long)
    if not torch.isin(labels, torch.tensor(sorted(LABEL_IDS), dtype=torch.long)).all():
        raise ValueError("sentiment labels must be original class IDs 0, 1, or 2")

    return {
        "input_ids": ids,
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "labels": labels,
        "oov_vectors": oov_vectors,
        "oov_mask": oov_mask,
        "row_indices": [int(item["row_index"]) for item in batch],
        "tokens": [list(item["tokens"]) for item in batch],
    }
