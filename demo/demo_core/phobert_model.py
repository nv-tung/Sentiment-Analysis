"""PhoBERT của người C, nạp từ thư mục checkpoint đã fine-tune.

Giống src/phobert/predict.py: tokenizer lấy trong checkpoint nếu có,
không có thì lấy của vinai/phobert-base; max_length = 256;
thứ tự nhãn [negative, neutral, positive].
"""

import torch


class PhoBERTPredictor:
    def __init__(self, checkpoint_dir, max_length=256):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(2)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, use_fast=False)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base", use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
        self.model.eval()
        self.max_length = max_length

    @torch.no_grad()
    def predict_proba(self, text):
        enc = self.tokenizer(text, truncation=True, max_length=self.max_length, return_tensors="pt")
        logits = self.model(**enc).logits
        return [float(p) for p in torch.softmax(logits, dim=-1)[0]]
