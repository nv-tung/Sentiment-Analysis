"""Error analysis & visualization package for UIT-VSFC (TF-IDF + LR, BiLSTM, PhoBERT)."""

from .analyze import (
    analyze_error_intersections,
    analyze_neutral_errors,
    analyze_sarcasm_candidates,
    run_full_analysis,
)
from .loader import (
    LABEL_MAP,
    LABEL_NAMES,
    compute_model_metrics,
    load_merged_predictions,
)
from .visualize import (
    generate_all_figures,
    plot_confusion_matrices_3models,
    plot_f1_per_class,
    plot_neutral_confusion_comparison,
    plot_phobert_attention,
)

__all__ = [
    "LABEL_MAP",
    "LABEL_NAMES",
    "load_merged_predictions",
    "compute_model_metrics",
    "analyze_error_intersections",
    "analyze_neutral_errors",
    "analyze_sarcasm_candidates",
    "run_full_analysis",
    "plot_confusion_matrices_3models",
    "plot_f1_per_class",
    "plot_neutral_confusion_comparison",
    "plot_phobert_attention",
    "generate_all_figures",
]
