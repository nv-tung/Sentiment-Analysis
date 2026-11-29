"""BiLSTM classifier with packed sequences and padding-safe masked pooling."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def masked_mean_pool(sequence: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Mean-pool only valid (non-padding) positions in a batch-first tensor."""
    if sequence.ndim != 3:
        raise ValueError("sequence must have shape [batch, time, features]")
    if lengths.ndim != 1 or lengths.shape[0] != sequence.shape[0]:
        raise ValueError("lengths must have shape [batch]")
    if (lengths <= 0).any() or (lengths > sequence.shape[1]).any():
        raise ValueError("lengths must be between 1 and padded sequence width")
    positions = torch.arange(sequence.shape[1], device=sequence.device).unsqueeze(0)
    mask = positions < lengths.to(sequence.device).unsqueeze(1)
    summed = (sequence * mask.unsqueeze(-1)).sum(dim=1)
    return summed / lengths.to(sequence.device, dtype=sequence.dtype).unsqueeze(-1)


class BiLSTMClassifier(nn.Module):
    """300d embedding → BiLSTM(128/direction) → masked mean → dropout → 3 logits."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        hidden_size: int = 128,
        num_classes: int = 3,
        dropout: float = 0.3,
        pad_idx: int = 0,
        unk_idx: int = 1,
        embedding_weights: torch.Tensor | None = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        if vocab_size < 2:
            raise ValueError("vocab_size must include at least PAD and UNK")
        if num_classes != 3:
            raise ValueError("this project uses exactly three original sentiment labels")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.embedding_dim = embedding_dim
        self.pad_idx = pad_idx
        self.unk_idx = unk_idx
        if embedding_weights is not None:
            if embedding_weights.shape != (vocab_size, embedding_dim):
                raise ValueError("embedding_weights shape does not match vocab/dimension")
            self.embedding = nn.Embedding.from_pretrained(
                embedding_weights.detach().clone(),
                freeze=freeze_embeddings,
                padding_idx=pad_idx,
            )
        else:
            self.embedding = nn.Embedding(
                vocab_size, embedding_dim, padding_idx=pad_idx
            )
        with torch.no_grad():
            self.embedding.weight[pad_idx].zero_()

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
        oov_vectors: torch.Tensor | None = None,
        oov_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a LongTensor with shape [batch, time]")
        if lengths.ndim != 1 or lengths.shape[0] != input_ids.shape[0]:
            raise ValueError("lengths must have shape [batch]")
        if (lengths <= 0).any() or (lengths > input_ids.shape[1]).any():
            raise ValueError("lengths must be between 1 and input width")

        embedded = self.embedding(input_ids)
        if oov_mask is not None:
            if oov_mask.shape != input_ids.shape or oov_mask.dtype != torch.bool:
                raise ValueError("oov_mask must be bool with the same shape as input_ids")
            if oov_vectors is None:
                if oov_mask.any():
                    raise ValueError("oov_vectors are required for marked OOV tokens")
            else:
                expected_shape = (*input_ids.shape, self.embedding_dim)
                if oov_vectors.shape != expected_shape:
                    raise ValueError(f"oov_vectors must have shape {expected_shape}")
                if (oov_mask & input_ids.eq(self.pad_idx)).any():
                    raise ValueError("padding positions cannot be marked as OOV")
                embedded = torch.where(
                    oov_mask.unsqueeze(-1), oov_vectors.to(embedded.dtype), embedded
                )
        elif oov_vectors is not None:
            raise ValueError("provide oov_mask together with oov_vectors")

        packed = pack_padded_sequence(
            embedded,
            lengths.detach().to(device="cpu", dtype=torch.long),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.lstm(packed)
        sequence, _ = pad_packed_sequence(
            packed_output, batch_first=True, total_length=input_ids.shape[1]
        )
        pooled = masked_mean_pool(sequence, lengths)
        return self.classifier(self.dropout(pooled))
