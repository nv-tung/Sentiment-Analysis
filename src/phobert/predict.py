"""Inference CLI and helper functions for trained PhoBERT checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from .dataset import LABEL_NAMES
from .model import load_phobert_model, load_phobert_tokenizer, resolve_device


@torch.no_grad()
def predict_texts(
    texts: list[str],
    checkpoint_dir: str | Path,
    max_length: int = 256,
    batch_size: int = 64,
    device: str = "auto",
) -> list[dict[str, Any]]:
    """Predict sentiment label and class probabilities for a list of Vietnamese texts."""
    if not texts:
        return []

    dev = resolve_device(device)
    tokenizer = load_phobert_tokenizer(str(checkpoint_dir))
    model = load_phobert_model(str(checkpoint_dir))
    model.to(dev)
    model.eval()

    results: list[dict[str, Any]] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        encoded = tokenizer(
            chunk,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(dev)
        attention_mask = encoded["attention_mask"].to(dev)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = torch.softmax(logits, dim=-1).cpu().tolist()

        for text, prob_vec in zip(chunk, probs, strict=True):
            pred_idx = int(max(range(len(prob_vec)), key=lambda i: prob_vec[i]))
            results.append(
                {
                    "text": text,
                    "pred_id": pred_idx,
                    "pred_label": LABEL_NAMES[pred_idx],
                    "confidence": float(prob_vec[pred_idx]),
                    "probabilities": {
                        name: float(val) for name, val in zip(LABEL_NAMES, prob_vec, strict=True)
                    },
                }
            )
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict Vietnamese sentiment using a saved PhoBERT checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to saved PhoBERT checkpoint directory")
    parser.add_argument("--text", default=None, help="Single sentence to classify")
    parser.add_argument("--input-csv", default=None, help="Optional CSV file for batch prediction")
    parser.add_argument("--text-column", default="segmented_sentence", help="Column in input CSV")
    parser.add_argument("--output-csv", default=None, help="Output CSV path when using --input-csv")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    if args.text is not None:
        preds = predict_texts(
            [args.text],
            checkpoint_dir=args.checkpoint,
            max_length=args.max_length,
            batch_size=1,
            device=args.device,
        )
        print(json.dumps(preds[0], indent=2, ensure_ascii=False))
        return

    if args.input_csv is not None:
        df = pd.read_csv(args.input_csv)
        if args.text_column not in df.columns:
            raise ValueError(f"Column '{args.text_column}' not found in {args.input_csv}")
        texts = df[args.text_column].fillna("").astype(str).tolist()
        preds = predict_texts(
            texts,
            checkpoint_dir=args.checkpoint,
            max_length=args.max_length,
            batch_size=args.batch_size,
            device=args.device,
        )
        out_df = df.copy()
        out_df["y_pred"] = [p["pred_id"] for p in preds]
        out_df["pred_label"] = [p["pred_label"] for p in preds]
        out_df["prob_negative"] = [p["probabilities"]["negative"] for p in preds]
        out_df["prob_neutral"] = [p["probabilities"]["neutral"] for p in preds]
        out_df["prob_positive"] = [p["probabilities"]["positive"] for p in preds]
        out_df["confidence"] = [p["confidence"] for p in preds]
        out_path = Path(args.output_csv or "results/phobert/batch_predictions.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"Saved {len(out_df)} predictions to {out_path}")
        return

    parser.error("Provide either --text or --input-csv")


if __name__ == "__main__":
    main()
