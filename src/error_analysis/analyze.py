"""Error analysis: 3-model error intersections, neutral-class deep dive, and sarcasm candidates."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from .loader import LABEL_MAP, compute_model_metrics

POS_CUES = (
    "tuyệt vời", "tuyệt", "hay quá", "xuất sắc", "hoàn hảo", "cảm ơn", "cám ơn",
    "rất tốt", "tốt quá", "quá tốt", "nhiệt tình", "vui tính", "dễ thương",
    "giỏi quá", "đỉnh", "hài lòng", "thích", "dễ hiểu", "ổn", "được",
)
NEG_CUES = (
    "chán", "tệ", "dở", "khó tính", "khắt khe", "nghiêm khắc", "áp lực",
    "mệt", "sợ", "ghét", "la", "mắng", "ngủ gật", "buồn ngủ", "trừ điểm",
    "gắt", "thiếu", "chưa", "hơi", "ít", "chậm", "ồn", "nóng", "mờ", "cũ",
    "học lại", "rớt", "trượt", "cần", "nên", "thêm",
)
STRONG_POS_FOR_SARCASM = (
    "tuyệt vời", "tuyệt", "hay quá", "xuất sắc", "hoàn hảo", "cảm ơn", "cám ơn",
    "rất tốt", "tốt quá", "quá tốt", "nhiệt tình", "vui tính", "dễ thương",
    "giỏi quá", "đỉnh", "hài lòng", "chúc mừng",
)
STRONG_NEG_FOR_SARCASM = (
    "khó tính", "khắt khe", "nghiêm khắc", "áp lực", "la", "mắng", "sợ",
    "mệt", "trừ điểm", "gắt", "chán", "tệ",
)


def _contains_any(text: str, cues: tuple[str, ...]) -> list[str]:
    low = str(text).lower()
    found = []
    for cue in cues:
        if re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", low):
            found.append(cue)
    return found


def _with_readable_preds(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["pred_tfidf_label"] = out["pred_tfidf"].map(LABEL_MAP)
    out["pred_bilstm_label"] = out["pred_bilstm"].map(LABEL_MAP)
    out["pred_phobert_label"] = out["pred_phobert"].map(LABEL_MAP)
    return out


def analyze_error_intersections(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compute error/correctness intersections across TF-IDF+LR, BiLSTM, and PhoBERT (sqrt_inv)."""
    ok_a = df["pred_tfidf"] == df["y_true"]
    ok_b = df["pred_bilstm"] == df["y_true"]
    ok_c = df["pred_phobert"] == df["y_true"]

    masks = {
        "all_correct": ok_a & ok_b & ok_c,
        "phobert_only_correct": ok_c & (~ok_a) & (~ok_b),
        "phobert_plus_one_correct": ok_c & (ok_a ^ ok_b),
        "phobert_wrong_ab_correct": (~ok_c) & (ok_a | ok_b),
        "all_wrong": (~ok_a) & (~ok_b) & (~ok_c),
    }

    descriptions = {
        "all_correct": "Cả 3 mô hình đều đúng",
        "phobert_only_correct": "PhoBERT đúng, TF-IDF & BiLSTM đều sai",
        "phobert_plus_one_correct": "PhoBERT đúng + 1 trong 2 mô hình kia đúng",
        "phobert_wrong_ab_correct": "PhoBERT sai, TF-IDF hoặc BiLSTM đúng",
        "all_wrong": "Cả 3 mô hình đều sai",
    }

    n = len(df)
    summary_rows = []
    subsets: dict[str, pd.DataFrame] = {}
    for key, mask in masks.items():
        cnt = int(mask.sum())
        summary_rows.append(
            {
                "group": key,
                "description": descriptions[key],
                "count": cnt,
                "percentage": round(cnt / n * 100, 2),
            }
        )
        sub = _with_readable_preds(df[mask]).sort_values(
            by="phobert_confidence", ascending=False
        )
        subsets[key] = sub

    return pd.DataFrame(summary_rows), subsets


def analyze_neutral_errors(df: pd.DataFrame) -> dict[str, Any]:
    """Deep-dive analysis on the neutral class (y_true == 1, 167 test samples)."""
    neu = _with_readable_preds(df[df["y_true"] == 1]).copy()
    n_neu = len(neu)

    model_cols = [
        ("TF-IDF + LR", "pred_tfidf"),
        ("BiLSTM", "pred_bilstm"),
        ("PhoBERT", "pred_phobert"),
    ]

    breakdown_rows = []
    for name, col in model_cols:
        to_neg = int((neu[col] == 0).sum())
        to_neu = int((neu[col] == 1).sum())
        to_pos = int((neu[col] == 2).sum())
        breakdown_rows.append(
            {
                "model": name,
                "total_neutral": n_neu,
                "pred_negative": to_neg,
                "pred_neutral_correct": to_neu,
                "pred_positive": to_pos,
                "pct_to_negative": round(to_neg / n_neu * 100, 2),
                "pct_correct_recall": round(to_neu / n_neu * 100, 2),
                "pct_to_positive": round(to_pos / n_neu * 100, 2),
            }
        )
    breakdown_df = pd.DataFrame(breakdown_rows)

    neu["word_count"] = neu["clean_sentence"].fillna("").astype(str).str.split().str.len()
    neu["is_short_le6"] = neu["word_count"] <= 6
    neu["pos_cues_found"] = neu["clean_sentence"].apply(
        lambda t: ", ".join(_contains_any(t, POS_CUES))
    )
    neu["neg_cues_found"] = neu["clean_sentence"].apply(
        lambda t: ", ".join(_contains_any(t, NEG_CUES))
    )

    phobert_missed = neu[neu["pred_phobert"] != 1].copy()

    return {
        "neutral_df": neu,
        "breakdown": breakdown_df,
        "phobert_missed": phobert_missed,
    }


def analyze_sarcasm_candidates(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter candidate ironic/sarcastic/mixed-polarity sentences and score 3 models."""
    work = _with_readable_preds(df).copy()

    def _detect_type(row: pd.Series) -> tuple[str, str]:
        txt = str(row["clean_sentence"])
        if row["y_true"] == 0:
            cues = _contains_any(txt, STRONG_POS_FOR_SARCASM)
            if cues:
                return "neg_with_pos_cue", ", ".join(cues)
        elif row["y_true"] == 2:
            cues = _contains_any(txt, STRONG_NEG_FOR_SARCASM)
            if cues:
                return "pos_with_neg_cue", ", ".join(cues)
        return "", ""

    detected = work.apply(_detect_type, axis=1, result_type="expand")
    work["candidate_type"] = detected[0]
    work["matched_cues"] = detected[1]

    candidates = work[work["candidate_type"] != ""].copy()
    candidates["phobert_correct"] = candidates["pred_phobert"] == candidates["y_true"]
    candidates["bilstm_correct"] = candidates["pred_bilstm"] == candidates["y_true"]
    candidates["tfidf_correct"] = candidates["pred_tfidf"] == candidates["y_true"]
    candidates = candidates.sort_values(
        by=["candidate_type", "phobert_correct", "phobert_confidence"],
        ascending=[True, True, False],
    )

    model_cols = [
        ("TF-IDF + LR", "pred_tfidf"),
        ("BiLSTM", "pred_bilstm"),
        ("PhoBERT", "pred_phobert"),
    ]

    perf_rows = []
    for ctype, grp in [
        ("all_candidates", candidates),
        ("neg_with_pos_cue", candidates[candidates["candidate_type"] == "neg_with_pos_cue"]),
        ("pos_with_neg_cue", candidates[candidates["candidate_type"] == "pos_with_neg_cue"]),
    ]:
        n_grp = len(grp)
        if n_grp == 0:
            continue
        for name, col in model_cols:
            correct = int((grp[col] == grp["y_true"]).sum())
            perf_rows.append(
                {
                    "candidate_group": ctype,
                    "n_samples": n_grp,
                    "model": name,
                    "correct": correct,
                    "errors": n_grp - correct,
                    "accuracy": round(correct / n_grp * 100, 2),
                }
            )

    return candidates, pd.DataFrame(perf_rows)


def run_full_analysis(
    df: pd.DataFrame,
    out_dir: str | Path = "results/error_analysis",
) -> dict[str, Any]:
    """Run all error-analysis steps and export summary/detail CSVs to `out_dir`."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    metrics_df = compute_model_metrics(df)
    metrics_df.to_csv(out_path / "model_comparison_metrics.csv", index=False, encoding="utf-8")

    inter_summary, subsets = analyze_error_intersections(df)
    inter_summary.to_csv(out_path / "error_intersection_summary.csv", index=False, encoding="utf-8")

    export_cols = [
        "id", "sentence", "segmented_sentence", "topic_name", "y_true", "y_true_label",
        "pred_tfidf", "pred_tfidf_label",
        "pred_bilstm", "pred_bilstm_label", "bilstm_confidence",
        "pred_phobert", "pred_phobert_label", "phobert_confidence",
        "phobert_prob_negative", "phobert_prob_neutral", "phobert_prob_positive",
    ]

    for key, fname in [
        ("phobert_only_correct", "err_phobert_only_correct.csv"),
        ("all_wrong", "err_all_models_wrong.csv"),
        ("phobert_wrong_ab_correct", "err_phobert_wrong_ab_correct.csv"),
    ]:
        cols = [c for c in export_cols if c in subsets[key].columns]
        subsets[key][cols].to_csv(out_path / fname, index=False, encoding="utf-8")

    neutral_res = analyze_neutral_errors(df)
    neutral_res["breakdown"].to_csv(
        out_path / "neutral_error_breakdown.csv", index=False, encoding="utf-8"
    )
    neutral_res["phobert_missed"].to_csv(
        out_path / "neutral_phobert_missed.csv", index=False, encoding="utf-8"
    )

    sarcasm_df, sarcasm_perf = analyze_sarcasm_candidates(df)
    sarcasm_df.to_csv(out_path / "sarcasm_candidates.csv", index=False, encoding="utf-8")
    sarcasm_perf.to_csv(out_path / "sarcasm_model_performance.csv", index=False, encoding="utf-8")

    return {
        "metrics": metrics_df,
        "intersection_summary": inter_summary,
        "subsets": subsets,
        "neutral": neutral_res,
        "sarcasm_candidates": sarcasm_df,
        "sarcasm_performance": sarcasm_perf,
    }
