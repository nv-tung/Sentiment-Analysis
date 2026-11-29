import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.bilstm.dataset import collate_examples
from src.bilstm.evaluate import evaluate_model
from src.bilstm.fasttext_loader import FastTextVectorProvider, build_embedding_matrix
from src.bilstm.model import BiLSTMClassifier
from src.bilstm.vocabulary import Vocabulary


class MockNativeModel:
    def get_dimension(self):
        return 300

    def get_word_vector(self, token):
        value = 1.0 if token == "known" else 3.0
        return np.full(300, value, dtype=np.float32)


def test_fasttext_adapter_checks_dimension_and_returns_float_vectors():
    provider = FastTextVectorProvider(MockNativeModel())
    vector = provider.get_word_vector("unseen")
    assert vector.dtype == np.float32
    assert vector.shape == (300,)
    assert vector[0] == 3.0
    with pytest.raises(ValueError, match="does not match"):
        FastTextVectorProvider(MockNativeModel(), dimension=100)


def test_embedding_matrix_initializes_train_tokens_and_zeroes_special_rows():
    vocabulary = Vocabulary().fit(["known"])
    provider = FastTextVectorProvider(MockNativeModel())
    matrix = build_embedding_matrix(vocabulary, provider)
    assert matrix.shape == (3, 300)
    assert torch.count_nonzero(matrix[vocabulary.pad_idx]).item() == 0
    assert torch.count_nonzero(matrix[vocabulary.unk_idx]).item() == 0
    assert torch.all(matrix[vocabulary.token_to_id["known"]] == 1.0)


def test_evaluation_reports_fixed_three_class_macro_f1_and_support():
    vocabulary = Vocabulary().fit(["negative neutral positive"])
    examples = [
        {"tokens": ["negative"], "label": 0, "row_index": 0},
        {"tokens": ["neutral"], "label": 1, "row_index": 1},
        {"tokens": ["positive"], "label": 2, "row_index": 2},
    ]
    loader = DataLoader(
        examples,
        batch_size=3,
        collate_fn=lambda batch: collate_examples(batch, vocabulary),
    )
    model = BiLSTMClassifier(vocab_size=len(vocabulary))
    metrics = evaluate_model(model, loader)
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert metrics["confusion_matrix"] and len(metrics["confusion_matrix"]) == 3
    assert metrics["support"] == {"0": 1, "1": 1, "2": 1}
    assert set(metrics["per_class"]) >= {"negative", "neutral", "positive"}


def test_evaluation_can_return_row_aligned_examples_for_error_analysis():
    vocabulary = Vocabulary().fit(["review text"])
    examples = [{"tokens": ["review", "text"], "label": 1, "row_index": 17}]
    loader = DataLoader(examples, batch_size=1, collate_fn=lambda batch: collate_examples(batch, vocabulary))
    model = BiLSTMClassifier(vocab_size=len(vocabulary))
    metrics = evaluate_model(model, loader, include_examples=True)
    assert metrics["examples"][0]["row_index"] == 17
    assert metrics["examples"][0]["text"] == "review text"
    assert 0 <= metrics["examples"][0]["prediction"] <= 2
