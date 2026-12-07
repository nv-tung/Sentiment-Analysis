import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False

models = ["TF-IDF + LR", "BiLSTM", "PhoBERT"]

# Exact values from results/tong_hop_ket_qua.txt (converted to %)
acc_raw = [86.61, 89.75, 92.39]
acc_seg = [89.10, 89.38, 93.97]

f1_raw = [72.42, 75.56, 80.56]
f1_seg = [72.58, 73.65, 83.92]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=300)
fig.patch.set_facecolor("white")

x = np.arange(len(models))
width = 0.34

color_raw = "#64748B"   # slate gray
color_seg = "#2563EB"   # vivid blue

panels = [
    (axes[0], "Accuracy (%)", acc_raw, acc_seg, (65, 101)),
    (axes[1], "macro-F1 (%)", f1_raw, f1_seg, (65, 101)),
]

for ax, title, raw_vals, seg_vals, ylim in panels:
    bars_raw = ax.bar(
        x - width / 2, raw_vals, width,
        label="Không tách từ (Raw)", color=color_raw, edgecolor="none", zorder=3
    )
    bars_seg = ax.bar(
        x + width / 2, seg_vals, width,
        label="Có tách từ (Segmented)", color=color_seg, edgecolor="none", zorder=3
    )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12, color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11, fontweight="semibold", color="#1E293B")
    ax.set_ylim(*ylim)
    ax.set_ylabel("Điểm (%)", fontsize=10.5, color="#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    for bar in bars_raw:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + 0.6,
            f"{h:.2f}%", ha="center", va="bottom", fontsize=9.2, color="#334155", fontweight="medium"
        )
    for bar in bars_seg:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + 0.6,
            f"{h:.2f}%", ha="center", va="bottom", fontsize=9.2, color="#1D4ED8", fontweight="bold"
        )

    # Delta annotations above each pair
    for i, (r, s) in enumerate(zip(raw_vals, seg_vals)):
        delta = s - r
        sign = "+" if delta >= 0 else ""
        d_color = "#15803D" if delta >= 0 else "#DC2626"
        top_y = max(r, s) + 3.2
        ax.text(
            x[i], top_y, f"Δ {sign}{delta:.2f}%",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=d_color,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor=d_color, linewidth=0.9, alpha=0.95)
        )

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94),
    ncol=2, frameon=False, fontsize=11
)

fig.suptitle(
    "So sánh hiệu năng Không tách từ vs. Có tách từ trên UIT-VSFC (Tập Test)",
    fontsize=14.5, fontweight="bold", y=0.99, color="#0F172A"
)

plt.tight_layout(rect=[0, 0, 1, 0.88])
out_path = "results/ablation_segmentation_comparison.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print("Saved:", out_path)
