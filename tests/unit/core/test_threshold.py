from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix

from modelbrief import ModelBrief
from modelbrief.adapters.tabular.sklearn import SklearnAdapter
from modelbrief.analysis.threshold import threshold_counts
from modelbrief.core.context import DataSplit


class ProbabilityClassifier:
    _estimator_type = "classifier"
    classes_ = np.array(["negative", "positive"])

    def __init__(self, scores):
        self.scores = np.asarray(scores)

    def predict_proba(self, X):
        n_rows = X.shape[0] if hasattr(X, "shape") else len(X)
        scores = self.scores[:n_rows]
        return np.column_stack((1 - scores, scores))

    def predict(self, X):
        return self.classes_[(self.scores[:len(X)] >= 0.5).astype(int)]


def test_counts_match_sklearn_at_every_threshold_for_both_classes():
    model = ProbabilityClassifier([0.0, 0.1, 0.3, 0.3, 0.95, 1.0])
    y = np.array(["negative", "positive", "negative", "positive", "positive", "negative"])
    split = DataSplit([[i] for i in range(len(y))], y)
    for label, scores in (("positive", model.scores), ("negative", 1 - model.scores)):
        rows = threshold_counts(model, SklearnAdapter(model), split, label)["counts"]
        assert 0.5 in [row[0] for row in rows]
        for threshold, tp, fp, tn, fn in rows:
            expected = confusion_matrix(y == label, scores >= threshold, labels=[False, True])
            assert [[tn, fp], [fn, tp]] == expected.tolist()


def test_sparse_validation_features():
    from scipy.sparse import csr_matrix

    model = ProbabilityClassifier([0.2, 0.8])
    split = DataSplit(csr_matrix([[1], [2]]), ["negative", "positive"])
    assert threshold_counts(model, SklearnAdapter(model), split, "positive")["counts"][1] == [
        0.2, 1, 1, 0, 0
    ]


def test_explorer_is_opt_in_and_uses_validation_not_test(tmp_path):
    model = ProbabilityClassifier([0.2, 0.5, 0.9])
    report = ModelBrief(
        model, X_val=[[1], [2], [3]], y_val=["negative", "positive", "positive"],
        X_test=[[1], [2]], y_test=["negative", "negative"],
    )
    plain = report.html(tmp_path / "plain.html").read_text()
    interactive = report.html(
        tmp_path / "interactive.html", interactive=True, positive_label="positive",
    ).read_text()
    assert 'id="threshold-explorer"' not in plain
    assert 'id="threshold-explorer"' in interactive
    assert "[0.5, 2, 0, 1, 0]" in interactive
    assert "Choose thresholds on validation data" in interactive


def test_explorer_initializes_and_updates_in_browser(tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    model = ProbabilityClassifier([0.2, 0.5, 0.9])
    report = ModelBrief(model, X_val=[[1], [2], [3]], y_val=["negative", "positive", "positive"])
    html = report.html(tmp_path / "interactive.html", interactive=True, positive_label="positive")
    with playwright.sync_playwright() as runtime:
        if not Path(runtime.chromium.executable_path).exists():
            pytest.skip("Playwright Chromium is not installed")
        browser = runtime.chromium.launch()
        try:
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(html.as_uri())
            assert page.locator("#threshold-workspace").is_visible()
            assert page.locator("#threshold-tp").inner_text() == "2"
            slider = page.locator("#threshold-slider")
            slider.evaluate("""element => {
                element.value = element.max;
                element.dispatchEvent(new Event("input", {bubbles: true}));
            }""")
            assert page.locator("#threshold-tp").inner_text() == "0"
            assert page.locator("#threshold-fn").inner_text() == "2"
            page.locator("#threshold-reset").click()
            assert page.locator("#threshold-value").inner_text() == "0.5"
            assert not errors
        finally:
            browser.close()


@pytest.mark.parametrize(
    ("model", "X", "y", "label", "message"),
    [
        (ProbabilityClassifier([0.5]), None, None, "positive", "labeled validation"),
        (ProbabilityClassifier([0.5]), [[1]], ["positive"], None, "positive_label"),
        (ProbabilityClassifier([0.5]), [[1]], ["positive"], "unknown", "model's classes"),
        (ProbabilityClassifier([0.5]), [[1]], ["other"], "positive", "Validation labels"),
        (ProbabilityClassifier([float("nan")]), [[1]], ["positive"], "positive", "finite probabilities"),
    ],
)
def test_invalid_inputs_are_reported(tmp_path, model, X, y, label, message):
    report = ModelBrief(model, X_val=X, y_val=y, task="classification")
    with pytest.raises(ValueError, match=message):
        report.html(tmp_path / "interactive.html", interactive=True, positive_label=label)
