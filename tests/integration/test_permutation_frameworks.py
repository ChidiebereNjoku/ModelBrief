"""Permutation importance through the PyTorch and TensorFlow/Keras adapters.

The networks get fixed weights instead of being trained, so each test knows
exactly which feature the model uses. Skipped when the framework is missing.
"""

import numpy as np
import pytest

from modelbrief import ModelBrief


def _data(n=200, seed=0):
    X = np.random.default_rng(seed).normal(size=(n, 3)).astype("float32")
    return X, (X[:, 0] > 0).astype(int)


def _check(content, expected_top, metric):
    assert content["available"] is True
    assert content["method"] == "permutation"
    assert content["metric"] == metric
    assert content["ranking"][0][0] == expected_top
    others = [value for name, value in content["ranking"] if name != expected_top]
    assert content["ranking"][0][1] > max(others)


def test_pytorch_classifier():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(3, 2)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))  # logits from feature 0
        model.bias.zero_()
    X, y = _data()

    content = (
        ModelBrief(model, X_test=X, y_test=y, task="classification").analyse().section("FEATURE IMPORTANCE").content
    )
    _check(content, "feature_0", "accuracy")


def test_pytorch_regressor():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(3, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.0, 3.0, 0.0]]))  # output from feature 1
        model.bias.zero_()
    X, _ = _data()
    y = 3.0 * X[:, 1]

    content = ModelBrief(model, X_test=X, y_test=y, task="regression").analyse().section("FEATURE IMPORTANCE").content
    _check(content, "feature_1", "r2")


def _keras_dense(weights, units):
    tf = pytest.importorskip("tensorflow")
    model = tf.keras.Sequential([tf.keras.Input(shape=(3,)), tf.keras.layers.Dense(units)])
    model.layers[-1].set_weights([np.asarray(weights, dtype="float32"), np.zeros(units, dtype="float32")])
    return model


def test_keras_classifier():
    model = _keras_dense([[-1.0, 1.0], [0.0, 0.0], [0.0, 0.0]], units=2)  # logits from feature 0
    X, y = _data()

    content = (
        ModelBrief(model, X_test=X, y_test=y, task="classification").analyse().section("FEATURE IMPORTANCE").content
    )
    _check(content, "feature_0", "accuracy")


def test_keras_regressor():
    model = _keras_dense([[0.0], [3.0], [0.0]], units=1)  # output from feature 1
    X, _ = _data()
    y = 3.0 * X[:, 1]

    content = ModelBrief(model, X_test=X, y_test=y, task="regression").analyse().section("FEATURE IMPORTANCE").content
    _check(content, "feature_1", "r2")
