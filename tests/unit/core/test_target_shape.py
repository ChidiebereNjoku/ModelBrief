import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from modelbrief import ModelBrief

# A target selected as df[["target"]] reaches ModelBrief with shape (n, 1);
# a plain column or Series has shape (n,). Numpy arrays keep the test free
# of a pandas dependency.
X = np.arange(1, 41, dtype=float).reshape(-1, 1)
Y_REG = 2 * X[:, 0] + np.random.default_rng(0).normal(0, 1, 40)
Y_CLF = (X[:, 0] > 20).astype(int)


def _report(model, y, task):
    return ModelBrief(model, X_test=X, y_test=y, task=task).analyse()


@pytest.mark.parametrize("task", ["regression", "time_series"])
def test_single_column_target_gives_same_report_as_flat_target(task):
    model = LinearRegression().fit(X, Y_REG)
    flat, column = _report(model, Y_REG, task), _report(model, Y_REG.reshape(-1, 1), task)
    assert column.section("MODEL PERFORMANCE").content["test"] == pytest.approx(
        flat.section("MODEL PERFORMANCE").content["test"]
    )
    errors = column.section("ERROR ANALYSIS").content
    assert errors["available"] and len(errors["largest"]) == 25
    assert errors == flat.section("ERROR ANALYSIS").content


def test_single_column_target_counts_classification_errors_per_row():
    model = LogisticRegression().fit(X, Y_CLF)
    flat, column = _report(model, Y_CLF, "classification"), _report(model, Y_CLF.reshape(-1, 1), "classification")
    errors = column.section("ERROR ANALYSIS").content
    assert errors["available"]
    assert errors["error_count"] == flat.section("ERROR ANALYSIS").content["error_count"]
