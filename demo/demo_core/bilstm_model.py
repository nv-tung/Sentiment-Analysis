"""BiLSTM của người B, nạp lại từ file trọng số e1_best.pt / e2_best.pt.

- Kiến trúc chép từ src/bilstm/model.py (giữ nguyên tên lớp con để khớp state_dict).
- Từ điển dựng lại từ cột tương ứng của data/train_segmented.csv theo đúng
  quy tắc src/bilstm/vocabulary.py (sắp theo tần suất giảm dần, rồi theo chữ cái).
  Đã kiểm chứng: E1 ra 2.486 từ, E2 ra 3.649 từ, khớp metrics.json của B.
- Khác với lúc huấn luyện: từ không có trong từ điển (OOV) được coi là <unk>
  (vector 0) thay vì tra vector fastText 7GB. Câu thông thường gần như không bị ảnh hưởng.
"""

from collections import Counter

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD_IDX, UNK_IDX = 0, 1
MAX_LENGTH = 128


def build_vocab(texts):
    counts = Counter()
    for t in texts:
        counts.update(str(t).split())
    tokens = [tok for tok, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
              if tok not in {"<pad>", "<unk>"}]
    id_to_token = ["<pad>", "<unk>", *tokens]
    return {tok: i for i, tok in enumerate(id_to_token)}


def masked_mean_pool(sequence, lengths):
    positions = torch.arange(sequence.shape[1]).unsqueeze(0)
    mask = positions < lengths.unsqueeze(1)
    summed = (sequence * mask.unsqueeze(-1)).sum(dim=1)
    return summed / lengths.to(sequence.dtype).unsqueeze(-1)


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim=300, hidden_size=128, num_classes=3, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, input_ids, lengths):
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        seq, _ = pad_packed_sequence(out, batch_first=True, total_length=input_ids.shape[1])
        return self.classifier(self.dropout(masked_mean_pool(seq, lengths)))


class BiLSTMPredictor:
    def __init__(self, checkpoint_path, train_texts):
        torch.set_num_threads(2)
        self.vocab = build_vocab(train_texts)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        vocab_size = state["embedding.weight"].shape[0]
        if vocab_size != len(self.vocab):
            raise ValueError(
                f"Từ điển dựng lại có {len(self.vocab)} từ nhưng checkpoint có {vocab_size} từ"
            )
        self.model = BiLSTMClassifier(vocab_size)
        self.model.load_state_dict(state)
        self.model.eval()

    def unknown_tokens(self, text):
        return [t for t in text.split()[:MAX_LENGTH] if t not in self.vocab]

    @torch.no_grad()
    def predict_proba(self, text):
        tokens = text.split()[:MAX_LENGTH] or ["<unk>"]
        ids = torch.tensor([[self.vocab.get(t, UNK_IDX) for t in tokens]], dtype=torch.long)
        logits = self.model(ids, torch.tensor([len(tokens)], dtype=torch.long))
        return [float(p) for p in torch.softmax(logits, dim=-1)[0]]
