"""Publication-ready visualizations for 3-model error analysis & PhoBERT attention."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .loader import LABEL_MAP

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False


def plot_confusion_matrices_3models(
    df: pd.DataFrame,
    out_path: str | Path = "results/error_analysis/figures/confusion_matrices_3models.png",
) -> Path:
    """Plot side-by-side confusion matrices for TF-IDF+LR, BiLSTM, and PhoBERT (sqrt_inv)."""
    models = [
        ("TF-IDF + LR", "pred_tfidf"),
        ("BiLSTM", "pred_bilstm"),
        ("PhoBERT", "pred_phobert"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    for ax, (title, col) in zip(axes, models):
        cm = confusion_matrix(df["y_true"], df[col], labels=[0, 1, 2])
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)

        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=10, color="#0F172A")
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(["Neg", "Neu", "Pos"], fontsize=10)
        ax.set_yticklabels(["Neg", "Neu", "Pos"], fontsize=10)
        ax.set_xlabel("Nhãn dự đoán", fontsize=10.5, labelpad=6)
        if ax is axes[0]:
            ax.set_ylabel("Nhãn thực tế", fontsize=10.5, labelpad=6)

        for i in range(3):
            for j in range(3):
                val = cm[i, j]
                pct = cm_norm[i, j]
                txt_color = "white" if pct > 55 else "#0F172A"
                ax.text(
                    j, i, f"{val}\n({pct:.1f}%)",
                    ha="center", va="center", fontsize=9.5,
                    fontweight="bold" if i == j else "normal",
                    color=txt_color,
                )

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, pad=0.02)
    cbar.set_label("Tỷ lệ chuẩn hóa theo hàng (%)", fontsize=10)

    fig.suptitle(
        "Ma trận nhầm lẫn (Confusion Matrix) trên tập Test UIT-VSFC (N = 3.166)",
        fontsize=14, fontweight="bold", y=1.02, color="#0F172A",
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_f1_per_class(
    metrics_df: pd.DataFrame,
    out_path: str | Path = "results/error_analysis/figures/f1_per_class_comparison.png",
) -> Path:
    """Plot grouped bar chart of per-class F1 and Macro-F1 across the 3 models."""
    metric_cols = ["f1_negative", "f1_neutral", "f1_positive", "macro_f1"]
    metric_labels = ["F1 Negative", "F1 Neutral", "F1 Positive", "Macro-F1"]
    colors = ["#64748B", "#3B82F6", "#10B981"]

    models = metrics_df["model"].tolist()
    x = np.arange(len(metric_cols))
    n_models = len(models)
    width = 0.72 / n_models

    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    for idx, model_name in enumerate(models):
        vals = [float(metrics_df.loc[idx, c]) * 100.0 for c in metric_cols]
        offset = (idx - (n_models - 1) / 2) * width
        bars = ax.bar(
            x + offset, vals, width,
            label=model_name, color=colors[idx % len(colors)], zorder=3,
        )
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2, h + 0.9,
                f"{h:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
                color="#1E293B",
            )

    ax.set_title(
        "So sánh F1 từng lớp và Macro-F1 giữa 3 mô hình (Tập Test UIT-VSFC)",
        fontsize=13, fontweight="bold", pad=32, color="#0F172A",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11, fontweight="bold")
    ax.set_ylabel("Điểm (%)", fontsize=10.5)
    ax.set_ylim(0, 106)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=3, fontsize=10,
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_neutral_confusion_comparison(
    breakdown_df: pd.DataFrame,
    out_path: str | Path = "results/error_analysis/figures/neutral_confusion_breakdown.png",
) -> Path:
    """Stacked horizontal bar chart showing predictions on the 167 neutral test samples."""
    fig, ax = plt.subplots(figsize=(9.5, 3.9), dpi=300)
    fig.patch.set_facecolor("white")

    models = breakdown_df["model"].tolist()
    y = np.arange(len(models))
    neg = breakdown_df["pct_to_negative"].to_numpy()
    neu = breakdown_df["pct_correct_recall"].to_numpy()
    pos = breakdown_df["pct_to_positive"].to_numpy()

    ax.barh(y, neg, color="#EF4444", label="Dự đoán Negative (Sai)", height=0.52, zorder=3)
    ax.barh(y, neu, left=neg, color="#10B981", label="Dự đoán Neutral (Đúng)", height=0.52, zorder=3)
    ax.barh(y, pos, left=neg + neu, color="#3B82F6", label="Dự đoán Positive (Sai)", height=0.52, zorder=3)

    for i in range(len(models)):
        if neg[i] >= 6:
            ax.text(neg[i] / 2, y[i], f"{neg[i]:.1f}%", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
        if neu[i] >= 6:
            ax.text(neg[i] + neu[i] / 2, y[i], f"{neu[i]:.1f}%", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
        if pos[i] >= 6:
            ax.text(neg[i] + neu[i] + pos[i] / 2, y[i], f"{pos[i]:.1f}%", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(models, fontsize=10.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Tỷ lệ mẫu Neutral (%)", fontsize=10.5)
    ax.set_title(
        "Phân rã dự đoán trên lớp Neutral (y_true = neutral, N = 167)",
        fontsize=12.5, fontweight="bold", pad=12, color="#0F172A",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=9.5)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def _merge_bpe_attention(tokens: list[str], weights: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Merge PhoBERT BPE subwords (ending with '@@') into whole words, summing attention."""
    words: list[str] = []
    word_weights: list[float] = []
    buf_tok = ""
    buf_w = 0.0

    for tok, w in zip(tokens, weights):
        if tok in ("<s>", "</s>", "<pad>"):
            continue
        if tok.endswith("@@"):
            buf_tok += tok[:-2]
            buf_w += float(w)
        else:
            full = buf_tok + tok
            words.append(full.replace("_", " "))
            word_weights.append(buf_w + float(w))
            buf_tok = ""
            buf_w = 0.0

    if buf_tok:
        words.append(buf_tok.replace("_", " "))
        word_weights.append(buf_w)

    arr = np.asarray(word_weights, dtype=float)
    if arr.sum() > 0:
        arr = arr / arr.sum()
    return words, arr


def plot_phobert_attention(
    samples: list[dict[str, Any]],
    model_dir: str | Path = "models/phobert_segmented/checkpoint-1429",
    tokenizer_name: str = "vinai/phobert-base",
    out_path: str | Path = "results/error_analysis/figures/phobert_attention_cases.png",
) -> Path:
    """Visualize last-layer [CLS] attention weights from PhoBERT on representative sentences.

    Note: Repo chỉ lưu checkpoint local của PhoBERT bản chuẩn tại
    ``models/phobert_segmented/checkpoint-1429`` (chưa có checkpoint riêng của
    bản ``sqrt_inv`` trong ``models/``), nên attention map được trích xuất từ
    checkpoint này để minh họa cơ chế tập trung từ khóa của PhoBERT.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), output_attentions=True
    )
    model.eval()

    n = len(samples)
    ncols = 2
    nrows = (n + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.8 * nrows), dpi=300)
    fig.patch.set_facecolor("white")
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, sample in enumerate(samples):
        ax = axes_flat[idx]
        text = str(sample["segmented_sentence"])
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            outputs = model(**enc)
            probs = torch.softmax(outputs.logits[0], dim=-1).numpy()
            last_attn = outputs.attentions[-1][0].mean(dim=0)
            cls_attn = last_attn[0].numpy()

        tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())
        words, weights = _merge_bpe_attention(tokens, cls_attn)

        if len(words) > 12:
            top_idx = set(np.argsort(weights)[-12:].tolist())
            words = [w for i, w in enumerate(words) if i in top_idx]
            weights = np.asarray([weights[i] for i in range(len(weights)) if i in top_idx])

        y_pos = np.arange(len(words))
        bar_colors = plt.cm.YlOrRd(0.25 + 0.7 * (weights / max(weights.max(), 1e-9)))
        ax.barh(y_pos, weights * 100.0, color=bar_colors, height=0.68, zorder=3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(words, fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlabel("Tỷ lệ Attention [CLS] (%)", fontsize=9.5)
        ax.grid(axis="x", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        pred_id = int(probs.argmax())
        pred_lbl = LABEL_MAP[pred_id]
        conf = probs[pred_id] * 100.0
        true_lbl = sample.get("y_true_label", "?")
        subtitle = (
            f"{sample['title']}\n"
            f"Nhãn thật: {true_lbl} | Dự đoán (ckpt): {pred_lbl} ({conf:.1f}%)"
        )
        ax.set_title(subtitle, fontsize=10.5, fontweight="bold", pad=8, color="#0F172A")

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(
        "Trọng số Attention lớp cuối [CLS] của PhoBERT trên các câu tiêu biểu",
        fontsize=13.5, fontweight="bold", y=1.01, color="#0F172A",
    )
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def select_representative_attention_samples(analysis_res: dict[str, Any]) -> list[dict[str, Any]]:
    """Pick 6 representative sentences covering sarcasm, neutral errors, and PhoBERT wins."""
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add(df: pd.DataFrame, title: str, limit: int) -> None:
        count = 0
        for _, row in df.iterrows():
            sid = str(row["id"])
            if sid in seen_ids:
                continue
            seen_ids.add(sid)
            selected.append(
                {
                    "id": sid,
                    "title": f"{title} ({sid})",
                    "segmented_sentence": row["segmented_sentence"],
                    "y_true_label": row["y_true_label"],
                }
            )
            count += 1
            if count >= limit:
                break

    sarc = analysis_res["sarcasm_candidates"]
    sarc_wrong = sarc[sarc["pred_phobert"] != sarc["y_true"]]
    _add(sarc_wrong if not sarc_wrong.empty else sarc, "Câu mỉa mai / trái chiều", 2)

    neu_missed = analysis_res["neutral"]["phobert_missed"]
    _add(neu_missed, "Câu Neutral bị dự đoán nhầm", 2)

    pho_only = analysis_res["subsets"]["phobert_only_correct"]
    _add(pho_only, "PhoBERT đúng (TF-IDF & BiLSTM sai)", 2)

    return selected


def generate_all_figures(
    df: pd.DataFrame,
    analysis_res: dict[str, Any],
    figures_dir: str | Path = "results/error_analysis/figures",
    model_dir: str | Path = "models/phobert_segmented/checkpoint-1429",
    tokenizer_name: str = "vinai/phobert-base",
) -> dict[str, Path]:
    """Generate and save all error-analysis figures."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    paths["confusion_matrices"] = plot_confusion_matrices_3models(
        df, fig_dir / "confusion_matrices_3models.png"
    )
    paths["f1_per_class"] = plot_f1_per_class(
        analysis_res["metrics"], fig_dir / "f1_per_class_comparison.png"
    )
    paths["neutral_breakdown"] = plot_neutral_confusion_comparison(
        analysis_res["neutral"]["breakdown"], fig_dir / "neutral_confusion_breakdown.png"
    )

    if Path(model_dir).exists():
        samples = select_representative_attention_samples(analysis_res)
        if samples:
            paths["phobert_attention"] = plot_phobert_attention(
                samples,
                model_dir=model_dir,
                tokenizer_name=tokenizer_name,
                out_path=fig_dir / "phobert_attention_cases.png",
            )

    return paths
