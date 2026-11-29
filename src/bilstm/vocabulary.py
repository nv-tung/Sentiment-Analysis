"""A deterministic vocabulary that is fitted only on explicitly supplied text."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def tokenize(text: str) -> list[str]:
    """Split the project sentence representation on whitespace."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    return text.split()


class Vocabulary:
    """Vocabulary with reserved PAD/UNK IDs and deterministic token ordering.

    ``fit`` consumes only the iterable passed by the caller. In the experiment
    pipeline that iterable is always the training split; validation/test data
    are never passed to it.
    """

    def __init__(self, min_frequency: int = 1) -> None:
        if min_frequency < 1:
            raise ValueError("min_frequency must be >= 1")
        self.min_frequency = min_frequency
        self.token_to_id: dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.id_to_token: list[str] = [PAD_TOKEN, UNK_TOKEN]
        self.frequencies: Counter[str] = Counter()
        self.is_fitted = False

    @property
    def pad_idx(self) -> int:
        return 0

    @property
    def unk_idx(self) -> int:
        return 1

    def fit(self, texts: Iterable[str]) -> "Vocabulary":
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(tokenize(text))

        tokens = [
            token
            for token, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            if count >= self.min_frequency and token not in {PAD_TOKEN, UNK_TOKEN}
        ]
        self.frequencies = counts
        self.id_to_token = [PAD_TOKEN, UNK_TOKEN, *tokens]
        self.token_to_id = {token: index for index, token in enumerate(self.id_to_token)}
        self.is_fitted = True
        return self

    def encode(self, tokens: Iterable[str]) -> list[int]:
        if not self.is_fitted:
            raise RuntimeError("fit the vocabulary on training text before encoding")
        return [self.token_to_id.get(token, self.unk_idx) for token in tokens]

    def __contains__(self, token: str) -> bool:
        return token in self.token_to_id

    def __len__(self) -> int:
        return len(self.id_to_token)
