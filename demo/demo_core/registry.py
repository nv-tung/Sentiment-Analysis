"""Danh sách mô hình, cấu hình và nạp tất cả khi trang web khởi động.

Điểm trên tập test (chỉ để hiển thị): TF-IDF và BiLSTM lấy từ thư mục results/ của nhóm.
PhoBERT trên web là lần huấn luyện lại của người C (lần trong báo cáo không còn lưu checkpoint),
nên hiện điểm test của chính các checkpoint này (C cung cấp), kèm điểm trong báo cáo để đối chiếu.
Mô hình nào thiếu file thì được đánh dấu "chưa có" và trang web vẫn chạy.
"""

import glob
import os
import time

import pandas as pd

from .preprocess import preprocess_text, strip_accents
from .segmenter import Segmenter
from .tfidf_model import TfidfLR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # thư mục demo/
REPO = os.path.dirname(ROOT)                                           # thư mục gốc của repo

# Dữ liệu: dùng thẳng data/ của repo (do người A tạo). Có thể đổi bằng biến môi trường.
DATA_DIR = os.environ.get("DEMO_DATA_DIR") or (
    os.path.join(REPO, "data") if os.path.isdir(os.path.join(REPO, "data")) else os.path.join(ROOT, "data"))
# File mô hình của B và C: mặc định demo/models, trên Colab trỏ sang Google Drive.
MODELS_DIR = os.environ.get("DEMO_MODELS_DIR") or os.path.join(ROOT, "models")
LABELS = ["negative", "neutral", "positive"]

MODELS = [
    {
        "id": "tfidf",
        "name": "TF-IDF + Logistic Regression",
        "owner": "Người A",
        "idea": "Đếm từ: mỗi từ có một trọng số, không quan tâm thứ tự từ.",
        "configs": [
            {"id": "raw_uni", "label": "Không tách từ, unigram", "column": "clean",
             "ngram": (1, 1), "C": 1000, "acc": 0.8661, "macro_f1": 0.7242},
            {"id": "raw_bi", "label": "Không tách từ, unigram + bigram", "column": "clean",
             "ngram": (1, 2), "C": 100, "acc": 0.8784, "macro_f1": 0.7174},
            {"id": "segmented_uni", "label": "Có tách từ, unigram", "column": "segmented",
             "ngram": (1, 1), "C": 100, "acc": 0.8654, "macro_f1": 0.7111},
            {"id": "segmented_bi", "label": "Có tách từ, unigram + bigram", "column": "segmented",
             "ngram": (1, 2), "C": 100, "acc": 0.8790, "macro_f1": 0.7145},
        ],
    },
    {
        "id": "bilstm",
        "name": "BiLSTM + fastText",
        "owner": "Người B",
        "idea": "Đọc câu theo thứ tự, cả hai chiều, nên hiểu được cụm như “không hay”.",
        "configs": [
            {"id": "E1", "label": "E1: không tách từ (seed 42)", "column": "clean",
             "file": "bilstm/e1_best.pt", "acc": 0.8926, "macro_f1": 0.7539},
            {"id": "E2", "label": "E2: có tách từ (seed 42)", "column": "segmented",
             "file": "bilstm/e2_best.pt", "acc": 0.8913, "macro_f1": 0.7384},
        ],
    },
    {
        "id": "phobert",
        "name": "PhoBERT (vinai/phobert-base)",
        "owner": "Người C",
        "idea": "Mô hình đã học sẵn khoảng 20GB tiếng Việt, được tinh chỉnh thêm cho bài toán này.",
        "configs": [
            {"id": "segmented_sqrt_inv", "label": "Có tách từ + trọng số lớp sqrt_inv", "column": "segmented",
             "dir": "phobert/segmented_sqrt_inv", "acc": None, "macro_f1": 0.8262, "report_macro_f1": 0.8392},
            {"id": "segmented", "label": "Có tách từ", "column": "segmented",
             "dir": "phobert/segmented", "acc": 0.9390, "macro_f1": 0.8237},
            {"id": "raw", "label": "Không tách từ", "column": "clean",
             "dir": "phobert/raw", "acc": None, "macro_f1": 0.8143, "report_macro_f1": 0.8056},
        ],
    },
]


def _phobert_checkpoint(path):
    """Trả về thư mục chứa trọng số; chấp nhận cả thư mục cha có checkpoint-*."""
    if not os.path.isdir(path):
        return None
    has_weights = lambda d: any(os.path.exists(os.path.join(d, f))
                                for f in ("model.safetensors", "pytorch_model.bin"))
    if has_weights(path):
        return path
    subs = sorted(glob.glob(os.path.join(path, "checkpoint-*")),
                  key=lambda p: int(p.rsplit("-", 1)[-1]) if p.rsplit("-", 1)[-1].isdigit() else -1)
    subs = [s for s in subs if has_weights(s)]
    return subs[-1] if subs else None


class Registry:
    def __init__(self):
        t0 = time.time()
        train = pd.read_csv(os.path.join(DATA_DIR, "train_segmented.csv"), keep_default_na=False)
        self.test = pd.read_csv(os.path.join(DATA_DIR, "test_segmented.csv"), keep_default_na=False)
        cols = {"clean": train["clean_sentence"].tolist(), "segmented": train["segmented_sentence"].tolist()}
        labels = train["sentiment"].astype(int).tolist()

        self.segmenter = Segmenter(os.environ.get("DEMO_VNCORENLP_DIR") or os.path.join(ROOT, "vncorenlp"))
        self.predictors = {}   # (model_id, config_id) -> predictor
        self.status = {}       # (model_id, config_id) -> {"ready": bool, "reason": str}

        for model in MODELS:
            for cfg in model["configs"]:
                key = (model["id"], cfg["id"])
                try:
                    if model["id"] == "tfidf":
                        pred = TfidfLR(cols[cfg["column"]], labels, cfg["ngram"], cfg["C"])
                    elif model["id"] == "bilstm":
                        path = os.path.join(MODELS_DIR, cfg["file"])
                        if not os.path.exists(path):
                            raise FileNotFoundError(f"Chưa có file {cfg['file']}")
                        from .bilstm_model import BiLSTMPredictor
                        pred = BiLSTMPredictor(path, cols[cfg["column"]])
                    else:
                        ckpt = _phobert_checkpoint(os.path.join(MODELS_DIR, cfg["dir"]))
                        if ckpt is None:
                            raise FileNotFoundError(f"Chưa có checkpoint trong {cfg['dir']}")
                        from .phobert_model import PhoBERTPredictor
                        pred = PhoBERTPredictor(ckpt)
                    self.predictors[key] = pred
                    self.status[key] = {"ready": True, "reason": ""}
                except Exception as exc:
                    self.status[key] = {"ready": False, "reason": f"{type(exc).__name__}: {exc}"}
        self.load_seconds = round(time.time() - t0, 1)

    def describe(self):
        models = []
        for model in MODELS:
            configs = []
            for cfg in model["configs"]:
                st = self.status[(model["id"], cfg["id"])]
                configs.append({
                    "id": cfg["id"], "label": cfg["label"], "column": cfg["column"],
                    "acc": cfg["acc"], "macro_f1": cfg["macro_f1"],
                    "ready": st["ready"], "reason": st["reason"],
                })
            models.append({"id": model["id"], "name": model["name"], "owner": model["owner"],
                           "idea": model["idea"], "configs": configs})
        return {
            "models": models,
            "segmenter": {"ready": self.segmenter.available, "reason": self.segmenter.error or ""},
            "models_dir": MODELS_DIR,
            "load_seconds": self.load_seconds,
        }

    def pipeline(self, text, remove_accents):
        source = strip_accents(text) if remove_accents else text
        clean = preprocess_text(source)
        segmented = self.segmenter.segment(clean)
        return {"original": text, "input": source, "clean": clean, "segmented": segmented,
                "accents_removed": bool(remove_accents)}

    def predict(self, text, selections, remove_accents=False):
        steps = self.pipeline(text, remove_accents)
        results = []
        for sel in selections:
            model = next((m for m in MODELS if m["id"] == sel.get("model")), None)
            if model is None:
                continue
            cfg = next((c for c in model["configs"] if c["id"] == sel.get("config")), None)
            if cfg is None:
                continue
            key = (model["id"], cfg["id"])
            item = {"model": model["id"], "model_name": model["name"], "owner": model["owner"],
                    "config": cfg["id"], "config_label": cfg["label"], "column": cfg["column"],
                    "test_macro_f1": cfg["macro_f1"], "test_acc": cfg["acc"],
                    "report_macro_f1": cfg.get("report_macro_f1")}
            if key not in self.predictors:
                item.update({"ready": False, "reason": self.status[key]["reason"]})
                results.append(item)
                continue
            model_input = steps["segmented"] if cfg["column"] == "segmented" else steps["clean"]
            t0 = time.perf_counter()
            if not model_input:
                probs = [0.0, 1.0, 0.0]
            else:
                probs = self.predictors[key].predict_proba(model_input)
            ms = (time.perf_counter() - t0) * 1000
            best = max(range(3), key=lambda i: probs[i])
            item.update({"ready": True, "input_text": model_input, "probs": probs,
                         "label": LABELS[best], "label_id": best, "ms": round(ms, 1)})
            if model["id"] == "bilstm":
                item["unknown_tokens"] = self.predictors[key].unknown_tokens(model_input)
            results.append(item)
        return {"pipeline": steps, "results": results,
                "segmenter_ready": self.segmenter.available}

    def random_test_example(self, rng):
        row = self.test.iloc[int(rng.integers(0, len(self.test)))]
        return {"id": row["id"], "sentence": row["sentence"], "label": LABELS[int(row["sentiment"])]}
