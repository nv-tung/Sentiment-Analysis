from pathlib import Path

import pandas as pd
import pytest
import torch

from src.bilstm.dataset import (
    SentimentDataset,
    collate_examples,
    find_cross_split_overlaps,
    load_ablation_splits,
)
from src.bilstm.model import BiLSTMClassifier
from src.bilstm.run_ablation import _require_outside_repository, run_ablation
from src.bilstm.vocabulary import Vocabulary


ROOT = Path(__file__).resolve().parents[2]


class MockFastText:
    dimension = 300

    def get_word_vector(self, token: str):
        import numpy as np

        value = 1.0 if token == "oov_alpha" else 2.0
        return np.full(300, value, dtype=np.float32)


def test_vocabulary_fits_only_given_training_text():
    train_text = ["train_word shared"]
    vocabulary = Vocabulary().fit(train_text)
    dev_text = "dev_only_word"
    test_text = "test_only_word"

    assert "train_word" in vocabulary
    assert "dev_only_word" not in vocabulary
    assert "test_only_word" not in vocabulary
    assert vocabulary.encode(dev_text.split()) == [vocabulary.unk_idx]
    assert vocabulary.encode(test_text.split()) == [vocabulary.unk_idx]


def test_two_oov_tokens_keep_distinct_fasttext_subword_vectors():
    vocabulary = Vocabulary().fit(["known_token"])
    batch = [
        {"tokens": ["oov_alpha"], "label": 0, "row_index": 0},
        {"tokens": ["oov_beta"], "label": 2, "row_index": 1},
    ]
    encoded = collate_examples(batch, vocabulary, MockFastText())

    assert encoded["input_ids"].tolist() == [[vocabulary.unk_idx], [vocabulary.unk_idx]]
    assert encoded["oov_mask"].all()
    assert not encoded["oov_vectors"][0, 0].equal(encoded["oov_vectors"][1, 0])
    assert encoded["oov_vectors"][0, 0, 0].item() == 1.0
    assert encoded["oov_vectors"][1, 0, 0].item() == 2.0
    assert len(vocabulary) == 3  # the OOV terms did not enter the train vocabulary

    model = BiLSTMClassifier(vocab_size=len(vocabulary))
    logits = model(
        encoded["input_ids"],
        encoded["lengths"],
        oov_vectors=encoded["oov_vectors"],
        oov_mask=encoded["oov_mask"],
    )
    loss = torch.nn.CrossEntropyLoss()(logits, encoded["labels"])
    loss.backward()
    assert logits.shape == (2, 3)
    assert torch.isfinite(loss)


def test_oov_without_provider_fails_instead_of_collapsing_to_unk():
    vocabulary = Vocabulary().fit(["known_token"])
    batch = [{"tokens": ["dev_oov"], "label": 1, "row_index": 0}]
    with pytest.raises(RuntimeError, match="requires a fastText"):
        collate_examples(batch, vocabulary)


def test_invalid_label_is_rejected():
    frame = pd.DataFrame({"clean_sentence": ["good"], "sentiment": [3]})
    with pytest.raises(ValueError, match="invalid sentiment label"):
        SentimentDataset(frame, "clean_sentence", "train")


def test_empty_text_is_rejected():
    frame = pd.DataFrame({"clean_sentence": ["  "], "sentiment": [0]})
    with pytest.raises(ValueError, match="empty or non-string"):
        SentimentDataset(frame, "clean_sentence", "train")


def test_sequences_are_right_truncated_to_configured_maximum():
    frame = pd.DataFrame({"clean_sentence": ["a b c d"], "sentiment": [0]})
    dataset = SentimentDataset(frame, "clean_sentence", "train", max_length=3)
    assert dataset[0]["tokens"] == ["a", "b", "c"]


def test_e1_e2_share_rows_and_original_labels():
    paths = {
        "train": ROOT / "data" / "train_segmented.csv",
        "dev": ROOT / "data" / "dev_segmented.csv",
        "test": ROOT / "data" / "test_segmented.csv",
    }
    paired = load_ablation_splits(paths)
    for split in ("train", "dev", "test"):
        e1, e2 = paired[split]["E1"], paired[split]["E2"]
        assert len(e1) == len(e2)
        assert [x.row_index for x in e1.examples] == [x.row_index for x in e2.examples]
        assert [x.label for x in e1.examples] == [x.label for x in e2.examples]
        assert {x.label for x in e1.examples} <= {0, 1, 2}


def test_cross_split_overlap_is_reported_without_deduplication():
    paths = {
        "train": ROOT / "data" / "train_segmented.csv",
        "dev": ROOT / "data" / "dev_segmented.csv",
        "test": ROOT / "data" / "test_segmented.csv",
    }
    paired = load_ablation_splits(paths)
    before = len(paired["train"]["E1"])
    overlaps = find_cross_split_overlaps(paired)

    assert overlaps["E1"]["train/test"] == 26
    assert overlaps["E2"]["train/test"] == 26
    assert len(paired["train"]["E1"]) == before


def test_ablation_entrypoint_blocks_known_overlap_before_loading_model(tmp_path):
    paths = {
        "train": ROOT / "data" / "train_segmented.csv",
        "dev": ROOT / "data" / "dev_segmented.csv",
        "test": ROOT / "data" / "test_segmented.csv",
    }
    with pytest.raises(RuntimeError, match="processed-text overlap exists"):
        run_ablation(paths, "missing-fasttext.bin", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_model_artifacts_are_required_to_live_outside_repository(tmp_path):
    with pytest.raises(ValueError, match="outside the repository"):
        _require_outside_repository(ROOT / "artifacts", "test model")
    assert _require_outside_repository(tmp_path, "test output") == tmp_path.resolve()


def test_dynamic_collation_pads_right_and_preserves_lengths():
    vocabulary = Vocabulary().fit(["short long other"])
    batch = [
        {"tokens": ["short"], "label": 0, "row_index": 0},
        {"tokens": ["long", "other"], "label": 2, "row_index": 1},
    ]
    encoded = collate_examples(batch, vocabulary)
    assert encoded["input_ids"].shape == (2, 2)
    assert encoded["lengths"].tolist() == [1, 2]
    assert encoded["input_ids"][0, 1].item() == vocabulary.pad_idx
    assert encoded["labels"].tolist() == [0, 2]
