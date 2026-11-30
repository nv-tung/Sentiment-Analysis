"""Offline tests for the PhoBERT sentiment pipeline (no network or GPU required)."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import torch
from torch import nn

from src.phobert.dataset import (
    PhoBERTSentimentDataset,
    build_collate_fn,
    load_split_dataframe,
)


class _DummyTokenizer:
    pad_token_id = 1

    def __call__(self, texts, truncation=True, max_length=256, padding=False, return_tensors=None):
        input_ids = []
        attention_mask = []
        for text in texts:
            tokens = text.split()[: max_length - 2]
            ids = [0] + [2 + (abs(hash(tok)) % 48) for tok in tokens] + [2]
            mask = [1] * len(ids)
            input_ids.append(ids)
            attention_mask.append(mask)

        if padding:
            max_len = max(len(seq) for seq in input_ids)
            input_ids = [seq + [self.pad_token_id] * (max_len - len(seq)) for seq in input_ids]
            attention_mask = [m + [0] * (max_len - len(m)) for m in attention_mask]

        out = {"input_ids": input_ids, "attention_mask": attention_mask}
        if return_tensors == "pt":
            return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}
        return out

    def save_pretrained(self, save_directory):
        Path(save_directory).mkdir(parents=True, exist_ok=True)
        (Path(save_directory) / "tokenizer_dummy.json").write_text("{}", encoding="utf-8")


class _DummyClassifier(nn.Module):
    def __init__(self, vocab_size=64, hidden_size=16, num_labels=3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=1)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask=None, output_attentions=False):
        emb = self.embedding(input_ids)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = emb.mean(dim=1)
        logits = self.classifier(pooled)
        return types.SimpleNamespace(logits=logits, attentions=None)

    def save_pretrained(self, save_directory):
        Path(save_directory).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(save_directory) / "model.pt")

    @classmethod
    def from_pretrained(cls, save_directory):
        model = cls()
        state = torch.load(Path(save_directory) / "model.pt", map_location="cpu")
        model.load_state_dict(state)
        return model


class TestPhoBERTPipeline(unittest.TestCase):
    def test_load_real_dev_split_modes(self) -> None:
        dev_path = Path("data/dev_segmented.csv")
        if not dev_path.is_file():
            self.skipTest("data/dev_segmented.csv not present")

        df_seg = load_split_dataframe(dev_path, mode="segmented")
        df_raw = load_split_dataframe(dev_path, mode="raw")
        self.assertEqual(len(df_seg), 1583)
        self.assertEqual(df_seg["id"].tolist(), df_raw["id"].tolist())
        self.assertNotEqual(df_seg["segmented_sentence"].iloc[0], df_raw["clean_sentence"].iloc[0])

    def test_dynamic_padding_and_attention_mask(self) -> None:
        tok = _DummyTokenizer()
        ds = PhoBERTSentimentDataset(
            ids=["a", "b"],
            texts=["một", "một hai ba bốn"],
            labels=[0, 2],
            tokenizer=tok,
            max_length=16,
        )
        collate = build_collate_fn(pad_token_id=tok.pad_token_id)
        batch = collate([ds[0], ds[1]])

        self.assertEqual(batch["input_ids"].shape, (2, 6))
        self.assertEqual(batch["attention_mask"][0].tolist(), [1, 1, 1, 0, 0, 0])
        self.assertEqual(batch["attention_mask"][1].tolist(), [1, 1, 1, 1, 1, 1])
        self.assertEqual(batch["input_ids"][0, 3:].tolist(), [1, 1, 1])

    def test_end_to_end_training_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rows = [
                ("id_0", "rat hay", "rất hay", "rất hay", 2, 0),
                ("id_1", "rat te", "rất tệ", "rất tệ", 0, 0),
                ("id_2", "binh thuong", "bình thường", "bình_thường", 1, 3),
                ("id_3", "thay day tot", "thầy dạy tốt", "thầy dạy tốt", 2, 0),
                ("id_4", "mon hoc chan", "môn học chán", "môn_học chán", 0, 1),
                ("id_5", "se hoc lai", "sẽ học lại", "sẽ học lại", 1, 3),
            ]
            cols = ["id", "sentence", "clean_sentence", "segmented_sentence", "sentiment", "topic"]
            df = pd.DataFrame(rows, columns=cols)
            for split in ("train", "dev", "test"):
                df.to_csv(tmp / f"{split}.csv", index=False)

            fake_transformers = types.ModuleType("transformers")

            def _fake_scheduler(optimizer, num_warmup_steps, num_training_steps):
                return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)

            fake_transformers.get_linear_schedule_with_warmup = _fake_scheduler

            def _fake_evaluate(y_true, y_pred, model_name="model", save_dir=None, show_plot=True):
                metrics = {
                    "accuracy": 0.5,
                    "macro_f1": 0.4,
                    "weighted_f1": 0.45,
                    "f1_negative": 0.5,
                    "f1_neutral": 0.2,
                    "f1_positive": 0.5,
                }
                if save_dir:
                    Path(save_dir).mkdir(parents=True, exist_ok=True)
                    (Path(save_dir) / f"{model_name}_metrics.json").write_text(
                        json.dumps(metrics), encoding="utf-8"
                    )
                    (Path(save_dir) / f"{model_name}_cm.png").write_bytes(b"PNG")
                return metrics

            def _fake_compute_metrics(y_true, y_pred):
                return _fake_evaluate(y_true, y_pred)

            fake_evaluate_mod = types.ModuleType("evaluate")
            fake_evaluate_mod.compute_metrics = _fake_compute_metrics
            fake_evaluate_mod.evaluate = _fake_evaluate
            fake_evaluate_mod.summarize = lambda *args, **kwargs: None

            with mock.patch.dict(
                sys.modules,
                {"transformers": fake_transformers, "evaluate": fake_evaluate_mod},
            ):
                from src.phobert.train import TrainingConfig, train_and_evaluate

                cfg = TrainingConfig(
                    mode="segmented",
                    train_path=str(tmp / "train.csv"),
                    dev_path=str(tmp / "dev.csv"),
                    test_path=str(tmp / "test.csv"),
                    results_dir=str(tmp / "results"),
                    predictions_dir=str(tmp / "results/phobert"),
                    models_dir=str(tmp / "models"),
                    logs_dir=str(tmp / "logs"),
                    epochs=2,
                    patience=2,
                    batch_size=2,
                    eval_batch_size=3,
                    use_amp=False,
                    device="cpu",
                )
                summary = train_and_evaluate(cfg, model=_DummyClassifier(), tokenizer=_DummyTokenizer())

            self.assertEqual(summary["run_name"], "phobert_segmented")
            self.assertGreaterEqual(summary["best_epoch"], 1)
            self.assertTrue((tmp / "results/phobert_segmented_metrics.json").is_file())
            self.assertTrue((tmp / "results/phobert_segmented_cm.png").is_file())
            self.assertTrue((tmp / "logs/phobert_segmented/training_curves.csv").is_file())

            pred_df = pd.read_csv(tmp / "results/phobert/phobert_segmented_test_predictions.csv")
            self.assertEqual(pred_df["id"].tolist(), df["id"].tolist())
            prob_sums = pred_df[["prob_negative", "prob_neutral", "prob_positive"]].sum(axis=1)
            self.assertTrue(
                torch.allclose(
                    torch.tensor(prob_sums.values, dtype=torch.float32),
                    torch.ones(len(df), dtype=torch.float32),
                    atol=1e-5,
                )
            )

    def test_predict_texts_and_class_weights(self) -> None:
        from src.phobert.predict import predict_texts

        fake_evaluate_mod = types.ModuleType("evaluate")
        fake_evaluate_mod.compute_metrics = lambda *args, **kwargs: {}
        fake_evaluate_mod.evaluate = lambda *args, **kwargs: {}
        fake_evaluate_mod.summarize = lambda *args, **kwargs: None

        with mock.patch.dict(sys.modules, {"evaluate": fake_evaluate_mod}):
            from src.phobert.train import compute_class_weights

            weights = compute_class_weights([0, 0, 1, 2, 2], mode="sqrt_inv")
        self.assertIsNotNone(weights)
        self.assertEqual(weights.shape, (3,))
        self.assertGreater(float(weights[1]), float(weights[0]))

        with (
            mock.patch("src.phobert.predict.load_phobert_tokenizer", return_value=_DummyTokenizer()),
            mock.patch("src.phobert.predict.load_phobert_model", return_value=_DummyClassifier()),
        ):
            preds = predict_texts(
                ["giảng_viên nhiệt_tình", "phòng học nóng"],
                checkpoint_dir="dummy_ckpt",
                device="cpu",
            )
        self.assertEqual(len(preds), 2)
        for item in preds:
            self.assertIn(item["pred_label"], ["negative", "neutral", "positive"])
            self.assertAlmostEqual(sum(item["probabilities"].values()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
