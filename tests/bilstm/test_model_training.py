import torch
import pytest

from src.bilstm.model import BiLSTMClassifier, masked_mean_pool
from src.bilstm.train import BestCheckpointSelector, validate_labels


def make_model():
    return BiLSTMClassifier(vocab_size=8)


def test_configured_architecture_and_input_output_shapes():
    model = make_model()
    ids = torch.tensor([[2, 3, 0], [4, 5, 6]], dtype=torch.long)
    lengths = torch.tensor([2, 3])
    logits = model(ids, lengths)

    assert model.embedding.embedding_dim == 300
    assert model.lstm.hidden_size == 128
    assert model.lstm.bidirectional is True
    assert model.dropout.p == pytest.approx(0.3)
    assert model.classifier.in_features == 256
    assert model.classifier.out_features == 3
    assert logits.shape == (2, 3)


def test_model_logits_are_invariant_to_extra_right_padding():
    torch.manual_seed(7)
    model = make_model().eval()
    original = torch.tensor([[2, 3], [4, 0]], dtype=torch.long)
    padded = torch.tensor([[2, 3, 0, 0], [4, 0, 0, 0]], dtype=torch.long)
    lengths = torch.tensor([2, 1])

    with torch.no_grad():
        original_logits = model(original, lengths)
        padded_logits = model(padded, lengths)
    torch.testing.assert_close(original_logits, padded_logits, rtol=1e-5, atol=1e-6)


def test_masked_mean_pool_ignores_values_after_each_length():
    first = torch.tensor([[[1.0], [3.0], [0.0]]])
    second = torch.tensor([[[1.0], [3.0], [1000.0]]])
    lengths = torch.tensor([2])
    torch.testing.assert_close(masked_mean_pool(first, lengths), torch.tensor([[2.0]]))
    torch.testing.assert_close(
        masked_mean_pool(first, lengths), masked_mean_pool(second, lengths)
    )


def test_forward_backward_and_cross_entropy_are_finite():
    model = make_model()
    ids = torch.tensor([[2, 3, 0], [4, 5, 6]], dtype=torch.long)
    lengths = torch.tensor([2, 3])
    labels = torch.tensor([0, 2], dtype=torch.long)
    logits = model(ids, lengths)
    loss = torch.nn.CrossEntropyLoss()(logits, labels)
    loss.backward()

    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)
    assert model.lstm.weight_ih_l0.grad is not None
    assert torch.isfinite(model.lstm.weight_ih_l0.grad).all()
    assert model.classifier.weight.grad is not None
    assert torch.isfinite(model.classifier.weight.grad).all()


def test_padding_embedding_starts_zero_and_has_no_gradient():
    model = make_model()
    assert torch.count_nonzero(model.embedding.weight[0]).item() == 0
    model(torch.tensor([[2, 0]]), torch.tensor([1])).sum().backward()
    assert torch.count_nonzero(model.embedding.weight.grad[0]).item() == 0


def test_label_validation_accepts_only_original_three_class_ids():
    validate_labels(torch.tensor([0, 1, 2], dtype=torch.long))
    with pytest.raises(ValueError, match="class IDs"):
        validate_labels(torch.tensor([0, 3], dtype=torch.long))
    with pytest.raises(ValueError, match="LongTensor"):
        validate_labels(torch.tensor([0.0, 1.0]))


def test_checkpoint_selection_uses_dev_macro_f1_and_copies_best_state():
    model = make_model()
    selector = BestCheckpointSelector()
    with torch.no_grad():
        model.classifier.bias.fill_(1.0)
    assert selector.update(dev_macro_f1=0.60, epoch=1, model=model)

    with torch.no_grad():
        model.classifier.bias.fill_(2.0)
    assert not selector.update(dev_macro_f1=0.55, epoch=2, model=model)
    assert selector.update(dev_macro_f1=0.75, epoch=3, model=model)
    assert selector.best_epoch == 3
    assert selector.best_macro_f1 == pytest.approx(0.75)
    assert torch.all(selector.best_state_dict["classifier.bias"] == 2.0)


def test_checkpoint_selector_rejects_invalid_dev_macro_f1():
    with pytest.raises(ValueError, match="dev_macro_f1"):
        BestCheckpointSelector().update(float("nan"), 1, make_model())


def test_model_rejects_padding_marked_as_oov():
    model = make_model()
    ids = torch.tensor([[2, 0]], dtype=torch.long)
    lengths = torch.tensor([1])
    oov_vectors = torch.zeros((1, 2, 300))
    oov_mask = torch.tensor([[False, True]])
    with pytest.raises(ValueError, match="padding positions"):
        model(ids, lengths, oov_vectors=oov_vectors, oov_mask=oov_mask)
