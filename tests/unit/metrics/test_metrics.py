from modelbrief.metrics.classification import classification_metrics
from modelbrief.metrics.regression import regression_metrics


def test_metrics():
 assert classification_metrics([0,1],[0,1])["accuracy"]==1.0
 assert regression_metrics([1,2],[1,2])["rmse"]==0.0


def test_classification_metrics_reports_skipped_probability_metrics():
    import numpy as np
    proba = np.array([[0.9, 0.1, 0.0], [0.2, 0.7, 0.1]])
    out = classification_metrics([0, 1], [0, 1], proba)
    assert "roc_auc" not in out and "log_loss" not in out
    assert set(out["skipped_metrics"]) == {"roc_auc", "log_loss"}


def test_classification_metrics_computes_probability_metrics_when_all_classes_present():
    import numpy as np
    proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])
    out = classification_metrics([0, 1, 0, 1], [0, 1, 0, 1], proba)
    assert out["roc_auc"] == 1.0 and "skipped_metrics" not in out
