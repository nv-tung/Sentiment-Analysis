"""Offline tests cho PhoBERT pipeline dùng HF Trainer (không cần network, GPU, matplotlib)."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.phobert.dataset import (
    PhoBERTSentimentDataset,
    build_collate_fn,
    load_split_dataframe,
)
from src.phobert.metrics import hf_compute_metrics


# ─── Stubs dùng chung ────────────────────────────────────────────────────────

class _DummyTokenizer:
    pad_token_id = 1
    model_max_length = 512

    def __call__(self, texts, truncation=True, max_length=256, padding=False, return_tensors=None):
        input_ids, attention_mask = [], []
        for text in texts:
            tokens = text.split()[: max_length - 2]
            ids  = [0] + [2 + (abs(hash(tok)) % 48) for tok in tokens] + [2]
            mask = [1] * len(ids)
            input_ids.append(ids)
            attention_mask.append(mask)

        if padding:
            max_len = max(len(seq) for seq in input_ids)
            input_ids      = [s + [self.pad_token_id] * (max_len - len(s)) for s in input_ids]
            attention_mask = [m + [0] * (max_len - len(m)) for m in attention_mask]

        out = {"input_ids": input_ids, "attention_mask": attention_mask}
        if return_tensors == "pt":
            return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}
        return out

    def save_pretrained(self, directory):
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / "tokenizer_dummy.json").write_text("{}")

    def pad(self, features, padding=True, return_tensors="pt", **kwargs):
        input_ids      = [f["input_ids"]      for f in features]
        attention_mask = [f["attention_mask"]  for f in features]
        max_len = max(len(x) for x in input_ids)
        input_ids      = [x + [self.pad_token_id] * (max_len - len(x)) for x in input_ids]
        attention_mask = [x + [0]                 * (max_len - len(x)) for x in attention_mask]
        result = {
            "input_ids":      torch.tensor(input_ids,      dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
        if "labels" in features[0]:
            result["labels"] = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        return result


class _DummyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding  = nn.Embedding(64, 16, padding_idx=1)
        self.classifier = nn.Linear(16, 3)
        self.config     = SimpleNamespace(problem_type="single_label_classification")

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        emb    = self.embedding(input_ids)
        mask   = (attention_mask if attention_mask is not None else torch.ones_like(input_ids)).unsqueeze(-1).float()
        pooled = (emb * mask).sum(1) / mask.sum(1).clamp(min=1)
        logits = self.classifier(pooled)
        loss   = nn.CrossEntropyLoss()(logits, labels) if labels is not None else None
        return SimpleNamespace(logits=logits, loss=loss)

    def save_pretrained(self, directory):
        Path(directory).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(directory) / "model.pt")

    @classmethod
    def from_pretrained(cls, directory):
        m = cls()
        m.load_state_dict(torch.load(Path(directory) / "model.pt", map_location="cpu"))
        return m


# ─── Tests ───────────────────────────────────────────────────────────────────

class TestDataset(unittest.TestCase):
    def test_load_real_dev_both_modes(self):
        p = Path("data/dev_segmented.csv")
        if not p.is_file():
            self.skipTest("data/dev_segmented.csv không có")
        df_seg = load_split_dataframe(p, mode="segmented")
        df_raw = load_split_dataframe(p, mode="raw")
        self.assertEqual(len(df_seg), 1583)
        self.assertEqual(df_seg["id"].tolist(), df_raw["id"].tolist())

    def test_dynamic_padding_and_attention_mask(self):
        tok = _DummyTokenizer()
        ds  = PhoBERTSentimentDataset(["a", "b"], ["một", "một hai ba bốn"], [0, 2], tok, max_length=16)
        col = build_collate_fn(pad_token_id=1)
        batch = col([ds[0], ds[1]])

        self.assertEqual(batch["input_ids"].shape, (2, 6))
        self.assertEqual(batch["attention_mask"][0].tolist(), [1, 1, 1, 0, 0, 0])
        self.assertEqual(batch["attention_mask"][1].tolist(), [1, 1, 1, 1, 1, 1])
        self.assertEqual(batch["input_ids"][0, 3:].tolist(), [1, 1, 1])


class TestHFComputeMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        from transformers import EvalPrediction
        logits = np.eye(3)[[0, 1, 2]]           # 3 mẫu, dự đoán đúng hoàn toàn
        labels = np.array([0, 1, 2])
        m = hf_compute_metrics(EvalPrediction(predictions=logits, label_ids=labels))
        self.assertAlmostEqual(m["accuracy"],  1.0)
        self.assertAlmostEqual(m["macro_f1"], 1.0)

    def test_all_wrong(self):
        from transformers import EvalPrediction
        logits = np.eye(3)[[1, 2, 0]]           # sai hết
        labels = np.array([0, 1, 2])
        m = hf_compute_metrics(EvalPrediction(predictions=logits, label_ids=labels))
        self.assertAlmostEqual(m["accuracy"],  0.0)
        self.assertAlmostEqual(m["macro_f1"], 0.0)

    def test_keys_present(self):
        from transformers import EvalPrediction
        m = hf_compute_metrics(EvalPrediction(
            predictions=np.eye(3)[[0, 1, 2]],
            label_ids=np.array([0, 1, 2]),
        ))
        self.assertSetEqual(
            set(m.keys()),
            {"accuracy", "macro_f1", "f1_negative", "f1_neutral", "f1_positive"},
        )


class TestEndToEndTrainer(unittest.TestCase):
    """Kiểm tra luồng train_and_evaluate với Trainer được mock hoàn toàn."""

    def _make_csv(self, path: Path) -> pd.DataFrame:
        rows = [
            ("id_0", "rat hay",    "rất hay",     "rất hay",      2, 0),
            ("id_1", "rat te",     "rất tệ",      "rất tệ",       0, 0),
            ("id_2", "binh thuong","bình thường", "bình_thường",  1, 3),
            ("id_3", "thay tot",   "thầy tốt",    "thầy tốt",     2, 0),
            ("id_4", "mon chan",   "môn chán",    "môn_học chán", 0, 1),
            ("id_5", "se hoc lai", "sẽ học lại",  "sẽ học lại",  1, 3),
        ]
        cols = ["id","sentence","clean_sentence","segmented_sentence","sentiment","topic"]
        df   = pd.DataFrame(rows, columns=cols)
        df.to_csv(path, index=False)
        return df

    def test_full_pipeline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp  = Path(tmpdir)
            df   = self._make_csv(tmp / "train.csv")
            self._make_csv(tmp / "dev.csv")
            self._make_csv(tmp / "test.csv")

            tok   = _DummyTokenizer()
            model = _DummyClassifier()

            # Giả lập TrainingArguments / Trainer không cần matplotlib
            fake_xfm = types.ModuleType("transformers")

            class FakeTrainingArguments:
                def __init__(self, **kwargs): self.__dict__.update(kwargs)

            class FakeTrainer:
                def __init__(self, **kwargs): self._ds = kwargs.get("eval_dataset")
                def train(self): pass
                @property
                def state(self):
                    return SimpleNamespace(
                        log_history=[{"eval_loss": 1.1, "eval_macro_f1": 0.42, "epoch": 1.0}],
                        epoch=1.0,
                        best_metric=0.42,
                        best_model_checkpoint="ckpt/ep1",
                    )
                def predict(self, ds):
                    n = len(ds)
                    return SimpleNamespace(
                        predictions=np.random.dirichlet([1, 1, 1], size=n),
                        label_ids=np.array([s.label for s in ds.samples]),
                    )

            class FakeEarlyStopping:
                def __init__(self, **kwargs): pass

            class FakeDataCollator:
                def __init__(self, tokenizer, padding): pass

            fake_xfm.TrainingArguments      = FakeTrainingArguments
            fake_xfm.Trainer                = FakeTrainer
            fake_xfm.EarlyStoppingCallback  = FakeEarlyStopping
            fake_xfm.DataCollatorWithPadding = FakeDataCollator
            fake_xfm.EvalPrediction         = __import__("transformers").EvalPrediction

            # Mock evaluate.py (cần matplotlib → không có trong test)
            def _fake_evaluate(y_true, y_pred, model_name="m", save_dir=None, show_plot=True):
                m = {"accuracy": 0.5, "macro_f1": 0.4, "weighted_f1": 0.45,
                     "f1_negative": 0.5, "f1_neutral": 0.2, "f1_positive": 0.5}
                if save_dir:
                    Path(save_dir).mkdir(parents=True, exist_ok=True)
                    (Path(save_dir) / f"{model_name}_metrics.json").write_text(json.dumps(m))
                    (Path(save_dir) / f"{model_name}_cm.png").write_bytes(b"PNG")
                return m

            fake_eval_mod = types.ModuleType("evaluate")
            fake_eval_mod.evaluate         = _fake_evaluate
            fake_eval_mod.compute_metrics  = lambda *a, **k: {}
            fake_eval_mod.summarize        = lambda *a, **k: None

            with mock.patch.dict(sys.modules, {
                "transformers": fake_xfm,
                "evaluate":     fake_eval_mod,
            }):
                # reload train để dùng mock
                import importlib
                import src.phobert.train as train_mod
                importlib.reload(train_mod)
                TrainingConfig   = train_mod.TrainingConfig
                train_and_evaluate = train_mod.train_and_evaluate

                cfg = TrainingConfig(
                    mode="segmented",
                    train_path=str(tmp / "train.csv"),
                    dev_path  =str(tmp / "dev.csv"),
                    test_path =str(tmp / "test.csv"),
                    results_dir=str(tmp / "results"),
                    predictions_dir=str(tmp / "results/phobert"),
                    models_dir=str(tmp / "models"),
                    logs_dir  =str(tmp / "logs"),
                    epochs=2, patience=2, device="cpu", use_amp=False,
                )
                summary = train_and_evaluate(cfg, model=model, tokenizer=tok)

            # Assertions
            self.assertEqual(summary["run_name"], "phobert_segmented")
            self.assertTrue((tmp / "results/phobert_segmented_metrics.json").is_file())
            self.assertTrue((tmp / "results/phobert_segmented_cm.png").is_file())

            pred_csv = tmp / "results/phobert/phobert_segmented_test_predictions.csv"
            self.assertTrue(pred_csv.is_file())
            pred_df = pd.read_csv(pred_csv)
            self.assertEqual(pred_df["id"].tolist(), df["id"].tolist())
            prob_sums = pred_df[["prob_negative", "prob_neutral", "prob_positive"]].sum(axis=1)
            self.assertTrue(np.allclose(prob_sums.values, 1.0, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
