"""Small synthetic examples. These tests do not download MNIST or train on it."""

import numpy as np
import pytest

pytest.importorskip("tensorflow")

from ml_portfolio import digits  # noqa: E402


def test_split_is_deterministic_stratified_and_disjoint():
    y = np.repeat(np.arange(10), 100)
    train, val = digits.split_indices(y)
    assert not np.intersect1d(train, val).size
    np.testing.assert_array_equal(np.sort(np.r_[train, val]), np.arange(len(y)))
    np.testing.assert_array_equal(np.bincount(y[val]), np.full(10, 10))
    np.testing.assert_array_equal(train, digits.split_indices(y)[0])


def test_pixels_normalise_and_add_a_channel():
    data = digits.pixels(np.array([[[0, 255]]], dtype=np.uint8))
    assert data.shape == (1, 1, 2, 1)
    assert data.dtype == np.float32
    assert data.min() == 0 and data.max() == 1


@pytest.mark.parametrize("name", digits.ARCHITECTURES)
def test_models_train_on_integer_labels_and_output_ten_probabilities(name):
    model = digits.build_model(name)
    x = np.zeros((10, 28, 28, 1), dtype=np.float32)
    loss, _ = model.train_on_batch(x, np.arange(10))
    assert np.isfinite(loss)
    probs = model(x, training=False).numpy()
    assert probs.shape == (10, 10)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_confusions_use_actual_digits_as_rows():
    result = digits.score(np.array([7, 7, 2, 3]), np.array([2, 2, 7, 3]))
    assert result["accuracy"] == 0.25
    assert result["errors"] == 3
    assert result["most_common_error"] == {"actual": 7, "predicted": 2, "count": 2}
    assert result["confusion_matrix"][3][3] == 1


def test_perfect_prediction_has_no_fictitious_top_error():
    labels = np.arange(10)
    result = digits.score(labels, labels)
    assert result["most_common_error"] is None
    assert result["macro_f1"] == 1
