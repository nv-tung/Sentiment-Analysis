"""Load and normalize test-set predictions from TF-IDF+LR, BiLSTM, and PhoBERT (sqrt_inv)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate import compute_metrics  # noqa: E402

LABEL_NAMES = ["negative", "neutral", "positive"]
LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}
TOPIC_MAP = {0: "lecturer", 1: "training_program", 2: "facility", 3: "others"}


def load_merged_predictions(
    test_path: str | Path = "data/test_segmented.csv",
    tfidf_path: str | Path = "results/tfidf_lr_test_predictions.csv",
    bilstm_path: str | Path = "results/bilstm/bilstm_segmented_test_predictions.csv",
    phobert_path: str | Path = (
        "results/kaggle_class_weight_sqrt_inv/phobert/phobert_segmented_test_predictions.csv"
    ),
    tfidf_col: str = "pred_raw_uni",
) -> pd.DataFrame:
    """Merge ground-truth test data and 3-model predictions by sample `id`.

    Parameters
    ----------
    tfidf_col:
        Prediction column in ``tfidf_lr_test_predictions.csv`` to use as ``pred_tfidf``.
        Defaults to ``"pred_raw_uni"`` (highest macro-F1 among TF-IDF+LR variants).
    """
    base = pd.read_csv(test_path)
    base = base.rename(columns={"sentiment": "y_true"})
    base["y_true_label"] = base["y_true"].map(LABEL_MAP)
    base["topic_name"] = base["topic"].map(TOPIC_MAP)

    # 1. TF-IDF + LR (Người A)
    tfidf_df = pd.read_csv(tfidf_path)
    if tfidf_col not in tfidf_df.columns:
        raise ValueError(f"Column '{tfidf_col}' not found in {tfidf_path}")
    if not (base["id"].values == tfidf_df["id"].values).all():
        tfidf_df = base[["id"]].merge(tfidf_df, on="id", how="inner", validate="one_to_one")
    if not (base["y_true"].values == tfidf_df["y_true"].values).all():
        raise ValueError("y_true mismatch between test_segmented.csv and TF-IDF predictions")
    base["pred_tfidf"] = tfidf_df[tfidf_col].astype(int).values

    # 2. BiLSTM (Người B)
    bilstm_df = pd.read_csv(bilstm_path)
    bilstm_renamed = bilstm_df[
        ["id", "y_true", "y_pred", "prob_negative", "prob_neutral", "prob_positive", "confidence"]
    ].rename(
        columns={
            "y_true": "y_true_bilstm",
            "y_pred": "pred_bilstm",
            "prob_negative": "bilstm_prob_negative",
            "prob_neutral": "bilstm_prob_neutral",
            "prob_positive": "bilstm_prob_positive",
            "confidence": "bilstm_confidence",
        }
    )
    merged = base.merge(bilstm_renamed, on="id", how="inner", validate="one_to_one")
    if len(merged) != len(base) or not (merged["y_true"] == merged["y_true_bilstm"]).all():
        raise ValueError("Mismatch merging BiLSTM predictions by id")
    merged = merged.drop(columns=["y_true_bilstm"])

    # 3. PhoBERT (sqrt_inv, Người C)
    pho_df = pd.read_csv(phobert_path)
    pho_renamed = pho_df[
        ["id", "y_true", "y_pred", "prob_negative", "prob_neutral", "prob_positive", "confidence"]
    ].rename(
        columns={
            "y_true": "y_true_phobert",
            "y_pred": "pred_phobert",
            "prob_negative": "phobert_prob_negative",
            "prob_neutral": "phobert_prob_neutral",
            "prob_positive": "phobert_prob_positive",
            "confidence": "phobert_confidence",
        }
    )
    merged = merged.merge(pho_renamed, on="id", how="inner", validate="one_to_one")
    if len(merged) != len(base) or not (merged["y_true"] == merged["y_true_phobert"]).all():
        raise ValueError("Mismatch merging PhoBERT predictions by id")
    merged = merged.drop(columns=["y_true_phobert"])

    return merged


def compute_model_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Accuracy, Macro-F1, Weighted-F1, and per-class F1 for the 3 models."""
    model_cols = [
        ("TF-IDF + LR", "pred_tfidf"),
        ("BiLSTM", "pred_bilstm"),
        ("PhoBERT", "pred_phobert"),
    ]
    rows = []
    for name, col in model_cols:
        m = compute_metrics(df["y_true"], df[col])
        rows.append({"model": name, **m})
    return pd.DataFrame(rows)
