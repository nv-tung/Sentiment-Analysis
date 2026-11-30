"""Inference CLI và helper functions cho checkpoint PhoBERT đã huấn luyện.

Dùng Trainer.predict() để tránh phải tự quản lý batching, device chuyển tensor, v.v.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .dataset import LABEL_NAMES, PhoBERTSentimentDataset, build_collate_fn
from .model import load_phobert_model, load_phobert_tokenizer, resolve_device


def _build_inference_trainer(model, tokenizer, eval_batch_size: int = 64, device: torch.device | None = None):
    """Tạo Trainer ở chế độ inference (không train_dataset, không compute_metrics)."""
    from transformers import Trainer, TrainingArguments

    use_cpu = (device.type == "cpu") if device is not None else (not torch.cuda.is_available())
    args = TrainingArguments(
        output_dir="tmp_predict",
        per_device_eval_batch_size=eval_batch_size,
        dataloader_drop_last=False,
        use_cpu=use_cpu,
        report_to="none",
    )
    _base_collate = build_collate_fn(tokenizer.pad_token_id)

    def data_collator(batch):
        out = _base_collate(batch)
        out.pop("ids", None)
        return out

    return Trainer(
        model=model,
        args=args,
        data_collator=data_collator,
    )


def predict_texts(
    texts: list[str],
    checkpoint_dir: str | Path,
    max_length: int = 256,
    batch_size: int = 64,
    device: str = "auto",
) -> list[dict[str, Any]]:
    """Dự đoán cảm xúc cho danh sách câu. Trả về nhãn và xác suất 3 lớp.

    Lưu ý: Nếu checkpoint được fine-tune ở chế độ `segmented`, `texts` đầu vào
    phải được tách từ tiếng Việt trước (nối từ ghép bằng dấu `_`, ví dụ VnCoreNLP).
    """
    if not texts:
        return []

    ckpt_path = Path(checkpoint_dir)
    # Nếu người dùng truyền vào thư mục cha chứa checkpoint-* mà không có model.safetensors trực tiếp
    if ckpt_path.is_dir() and not (ckpt_path / "model.safetensors").is_file() and not (ckpt_path / "pytorch_model.bin").is_file():
        sub_ckpts = sorted(ckpt_path.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if sub_ckpts:
            ckpt_path = sub_ckpts[0]

    # Thử load tokenizer từ checkpoint, nếu checkpoint không lưu kèm tokenizer thì load từ base pretrained
    try:
        tokenizer = load_phobert_tokenizer(str(ckpt_path))
    except Exception:
        tokenizer = load_phobert_tokenizer()

    model = load_phobert_model(str(ckpt_path))
    dev   = resolve_device(device)
    model.to(dev)
    model.eval()

    # Tạo dataset tạm (labels giả = 0, không dùng để tính metric)
    ds = PhoBERTSentimentDataset(
        ids=[str(i) for i in range(len(texts))],
        texts=texts,
        labels=[0] * len(texts),
        tokenizer=tokenizer,
        max_length=max_length,
    )

    trainer = _build_inference_trainer(model, tokenizer, eval_batch_size=batch_size, device=dev)
    pred_output = trainer.predict(ds)

    with torch.no_grad():
        probs = torch.softmax(
            torch.tensor(pred_output.predictions, dtype=torch.float32), dim=-1
        ).numpy()

    results = []
    for i, (text, prob_vec) in enumerate(zip(texts, probs)):
        pred_idx = int(prob_vec.argmax())
        results.append({
            "text":        text,
            "pred_id":     pred_idx,
            "pred_label":  LABEL_NAMES[pred_idx],
            "confidence":  float(prob_vec[pred_idx]),
            "probabilities": {
                name: float(val) for name, val in zip(LABEL_NAMES, prob_vec)
            },
        })
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict sentiment với PhoBERT checkpoint.")
    parser.add_argument("--checkpoint",   required=True)
    parser.add_argument("--text",         default=None)
    parser.add_argument("--input-csv",    default=None)
    parser.add_argument("--text-column",  default="segmented_sentence")
    parser.add_argument("--output-csv",   default=None)
    parser.add_argument("--max-length",   type=int, default=256)
    parser.add_argument("--batch-size",   type=int, default=64)
    parser.add_argument("--device",       default="auto")
    args = parser.parse_args(argv)

    if args.text is not None:
        preds = predict_texts([args.text], args.checkpoint,
                              max_length=args.max_length, batch_size=1, device=args.device)
        print(json.dumps(preds[0], indent=2, ensure_ascii=False))
        return

    if args.input_csv is not None:
        df = pd.read_csv(args.input_csv)
        if args.text_column not in df.columns:
            raise ValueError(f"Không tìm thấy cột '{args.text_column}' trong {args.input_csv}")
        texts = df[args.text_column].fillna("").astype(str).tolist()
        preds = predict_texts(texts, args.checkpoint,
                              max_length=args.max_length, batch_size=args.batch_size, device=args.device)
        out_df = df.copy()
        out_df["y_pred"]        = [p["pred_id"]    for p in preds]
        out_df["pred_label"]    = [p["pred_label"]  for p in preds]
        out_df["prob_negative"] = [p["probabilities"]["negative"] for p in preds]
        out_df["prob_neutral"]  = [p["probabilities"]["neutral"]  for p in preds]
        out_df["prob_positive"] = [p["probabilities"]["positive"] for p in preds]
        out_df["confidence"]    = [p["confidence"]  for p in preds]
        out_path = Path(args.output_csv or "results/phobert/batch_predictions.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"Lưu {len(out_df)} dự đoán → {out_path}")
        return

    parser.error("Cần truyền --text hoặc --input-csv")


if __name__ == "__main__":
    main()

