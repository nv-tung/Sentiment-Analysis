"""PhoBERT sentiment classification package for Vietnamese student feedback."""

from .dataset import (
    LABEL_NAMES,
    MODE_TO_COLUMN,
    NUM_LABELS,
    PhoBERTSentimentDataset,
    build_collate_fn,
    load_split_dataframe,
)
from .metrics import hf_compute_metrics
from .model import (
    forward_batch,
    load_phobert_model,
    load_phobert_tokenizer,
    resolve_device,
)

__all__ = [
    "LABEL_NAMES",
    "MODE_TO_COLUMN",
    "NUM_LABELS",
    "PhoBERTSentimentDataset",
    "TrainingConfig",
    "build_collate_fn",
    "forward_batch",
    "hf_compute_metrics",
    "load_phobert_model",
    "load_phobert_tokenizer",
    "load_split_dataframe",
    "resolve_device",
    "train_and_evaluate",
]


def __getattr__(name: str):
    """Lazy-import train symbols so `python -m src.phobert.train` avoids RuntimeWarning."""
    if name in ("TrainingConfig", "train_and_evaluate"):
        from .train import TrainingConfig, train_and_evaluate
        return TrainingConfig if name == "TrainingConfig" else train_and_evaluate
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
