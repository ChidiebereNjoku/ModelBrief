import numpy as np
import pytest

catboost = pytest.importorskip("catboost")
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import accuracy_score, r2_score

from modelbrief import ModelBrief


def fit_classifier(n_classes):
    X, y = make_classification(n_samples=120, n_features=5, n_informative=3, n_classes=n_classes, random_state=7)
    model = catboost.CatBoostClassifier(
        iterations=20, depth=3, random_seed=7, verbose=False, thread_count=1, allow_writing_files=False
    )
    return model.fit(X[:80], y[:80]), X[80:], y[80:]


def test_catboost_binary_classification_report(tmp_path):
    model, X, y = fit_classifier(2)
    report = ModelBrief(model, X_test=X, y_test=y)
    result = report.analyse()
    metrics = result.section("MODEL PERFORMANCE").content["test"]

    assert result.metadata["task"] == "classification"
    assert metrics["samples"] == 40
    assert metrics["accuracy"] == pytest.approx(accuracy_score(y, model.predict(X)))
    assert "roc_auc" in metrics
    assert result.section("FEATURE IMPORTANCE").content["available"]
    assert "MODEL PERFORMANCE" in report.html(tmp_path / "catboost.html").read_text(encoding="utf-8")


def test_catboost_multiclass_error_count_matches_column_predictions():
    # CatBoost returns multiclass predictions as a (n, 1) column.
    model, X, y = fit_classifier(3)
    assert np.asarray(model.predict(X)).shape == (40, 1)

    result = ModelBrief(model, X_test=X, y_test=y).analyse()
    errors = result.section("ERROR ANALYSIS").content

    assert errors["error_count"] == int((model.predict(X).reshape(-1) != y).sum())
    assert sum(map(sum, result.section("MODEL PERFORMANCE").content["test"]["confusion_matrix"])) == 40


def test_catboost_regression_report():
    X, y = make_regression(n_samples=120, n_features=5, random_state=7)
    model = catboost.CatBoostRegressor(
        iterations=20, depth=3, random_seed=7, verbose=False, thread_count=1, allow_writing_files=False
    )
    model.fit(X[:80], y[:80])
    result = ModelBrief(model, X_test=X[80:], y_test=y[80:]).analyse()

    assert result.metadata["task"] == "regression"
    assert result.section("MODEL PERFORMANCE").content["test"]["r2"] == pytest.approx(
        r2_score(y[80:], model.predict(X[80:]))
    )
