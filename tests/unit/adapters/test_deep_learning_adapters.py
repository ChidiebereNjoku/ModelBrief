import numpy as np
import pytest

from modelbrief.adapters.deep_learning.tensorflow import TensorFlowAdapter
from modelbrief.adapters.deep_learning.pytorch import PyTorchAdapter


class KerasLike:
    """Stands in for a Keras model: predict(X, verbose=0) returns raw outputs."""

    def __init__(self, outputs):
        self.outputs = np.asarray(outputs, dtype=float)

    def predict(self, X, verbose=0):
        return self.outputs



# TensorFlow tests


def test_tensorflow_single_output_regression_returns_raw_values():
    adapter = TensorFlowAdapter(KerasLike([[12.5], [-3.0], [40.0]]))
    adapter.task = "regression"

    np.testing.assert_allclose(
        adapter.predict(np.zeros((3, 2))),
        [12.5, -3.0, 40.0]
    )


def test_tensorflow_single_output_classification_still_thresholds():
    adapter = TensorFlowAdapter(KerasLike([[0.9], [0.2], [0.5]]))
    adapter.task = "classification"

    np.testing.assert_array_equal(
        adapter.predict(np.zeros((3, 2))),
        [1, 0, 1]
    )


def test_tensorflow_multi_output_regression_keeps_every_output():
    adapter = TensorFlowAdapter(KerasLike([[1.0, 2.0], [3.0, 4.0]]))
    adapter.task = "regression"

    np.testing.assert_allclose(
        adapter.predict(np.zeros((2, 2))),
        [[1.0, 2.0], [3.0, 4.0]]
    )


def test_tensorflow_multi_output_classification_still_uses_argmax():
    adapter = TensorFlowAdapter(
        KerasLike([
            [0.1, 0.9, 0.0],
            [0.8, 0.1, 0.1],
            [0.2, 0.3, 0.5]
        ])
    )
    adapter.task = "classification"

    np.testing.assert_array_equal(
        adapter.predict(np.zeros((3, 2))),
        [1, 0, 2]
    )



# PyTorch tests


def test_pytorch_regression_report_uses_raw_outputs():
    torch = pytest.importorskip("torch")
    from modelbrief import ModelBrief

    torch.manual_seed(0)

    X = torch.randn(50, 3)
    weights = torch.tensor([[20.0], [-10.0], [5.0]])
    y = (X @ weights).reshape(-1) + 50

    model = torch.nn.Linear(3, 1)

    with torch.no_grad():
        model.weight.copy_(weights.T)
        model.bias.fill_(50)

    result = ModelBrief(
        model,
        X_test=X,
        y_test=y.numpy(),
        task="regression"
    ).analyse()

    metrics = result.section("MODEL PERFORMANCE").content["test"]

    assert metrics["mae"] < 1e-3
    assert metrics["r2"] > 0.999


def test_pytorch_single_output_classification_still_thresholds():
    adapter = PyTorchAdapter(None)
    adapter.task = "classification"

    adapter.predict_proba = lambda X: np.array([0.9, 0.2, 0.5])

    np.testing.assert_array_equal(
        adapter.predict(np.zeros((3, 2))),
        [1, 0, 1]
    )


def test_pytorch_multi_output_classification_still_uses_argmax():
    adapter = PyTorchAdapter(None)
    adapter.task = "classification"

    adapter.predict_proba = lambda X: np.array([
        [0.1, 0.9, 0.0],
        [0.8, 0.1, 0.1],
        [0.2, 0.3, 0.5]
    ])

    np.testing.assert_array_equal(
        adapter.predict(np.zeros((3, 2))),
        [1, 0, 2]
    )

