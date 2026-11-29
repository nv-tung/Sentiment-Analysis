"""Optional fastText binary loader and train-vocabulary initialization."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .vocabulary import PAD_TOKEN, UNK_TOKEN, Vocabulary


class FastTextVectorProvider:
    """Adapter for fastText's binary model, including subword OOV lookup."""

    def __init__(self, model: Any, dimension: int = 300) -> None:
        self.model = model
        self.dimension = int(model.get_dimension())
        if self.dimension != dimension:
            raise ValueError(
                f"fastText dimension {self.dimension} does not match expected {dimension}"
            )

    def get_word_vector(self, token: str) -> np.ndarray:
        vector = np.asarray(self.model.get_word_vector(token), dtype=np.float32)
        if vector.shape != (self.dimension,):
            raise ValueError(
                f"fastText returned shape {vector.shape} for {token!r}; "
                f"expected {(self.dimension,)}"
            )
        if not np.isfinite(vector).all():
            raise ValueError(f"fastText returned non-finite values for {token!r}")
        return vector


def _native_compatible_path(path: Path) -> str:
    """Return an ASCII 8.3 path on Windows for fastText's native file loader.

    The upstream C++ binding calls the Windows CRT file API with a narrow path.
    On systems where a Unicode workspace path is not representable in the active
    code page, the load fails although Python can see the file. NTFS short paths
    avoid that issue; if the volume has no short-name alias, fall back to the
    original path so the native library can still try to open it.
    """
    resolved = str(path.resolve())
    if os.name != "nt":
        return resolved
    try:
        import ctypes
        from ctypes import wintypes

        get_short_path = ctypes.WinDLL("kernel32", use_last_error=True).GetShortPathNameW
        get_short_path.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
        get_short_path.restype = wintypes.DWORD
        buffer = ctypes.create_unicode_buffer(32768)
        length = get_short_path(resolved, buffer, len(buffer))
        if length and length < len(buffer):
            return buffer.value
    except (AttributeError, OSError):
        pass
    return resolved


def load_fasttext_binary(
    model_path: str | Path, expected_dimension: int = 300
) -> FastTextVectorProvider:
    """Load an already-downloaded .bin; this function never downloads files."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"fastText binary not found: {path}")
    try:
        import fasttext  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The optional `fasttext` Python package is required to load a .bin model"
        ) from exc
    native_path = _native_compatible_path(path)
    return FastTextVectorProvider(fasttext.load_model(native_path), expected_dimension)


def build_embedding_matrix(
    vocabulary: Vocabulary, vector_provider: FastTextVectorProvider
) -> torch.Tensor:
    """Initialize only train-fitted vocabulary rows; PAD and UNK start at zero."""
    if not vocabulary.is_fitted:
        raise RuntimeError("fit vocabulary on train text before building embeddings")
    matrix = torch.zeros((len(vocabulary), vector_provider.dimension), dtype=torch.float32)
    for token_id, token in enumerate(vocabulary.id_to_token):
        if token in {PAD_TOKEN, UNK_TOKEN}:
            continue
        matrix[token_id] = torch.from_numpy(vector_provider.get_word_vector(token))
    return matrix
