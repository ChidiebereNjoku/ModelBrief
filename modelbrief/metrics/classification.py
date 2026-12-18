import numpy as np


def _probability_metrics(y, proba):
    """Return (metrics, skipped). Each skipped metric maps to the reason it is missing."""
    from sklearn.metrics import log_loss, roc_auc_score

    proba = np.asarray(proba)
    classes_seen = np.unique(y)
    n_columns = proba.shape[1] if proba.ndim > 1 else 2

    if len(classes_seen) < n_columns:
        reason = f"split contains {len(classes_seen)} of {n_columns} classes"
        return {}, {"log_loss": reason, "roc_auc": reason}

    metrics, skipped = {}, {}
    try:
        metrics["log_loss"] = float(log_loss(y, proba))
    except Exception as e:  # noqa: BLE001 - best-effort fallback
        skipped["log_loss"] = f"{type(e).__name__}: {e}"

    try:
        if proba.ndim > 1 and n_columns > 2:
            auc = roc_auc_score(y, proba, multi_class="ovr")
        else:
            auc = roc_auc_score(y, proba[:, 1] if proba.ndim > 1 else proba)
        metrics["roc_auc"] = float(auc)
    except Exception as e:  # noqa: BLE001 - best-effort fallback
        skipped["roc_auc"] = f"{type(e).__name__}: {e}"
    return metrics, skipped


def classification_metrics(y, pred, proba=None):
    """Label metrics always; log_loss and roc_auc when probabilities allow.

    Metrics that cannot be computed are listed under "skipped_metrics" with a reason
    instead of silently disappearing.
    """
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    y, pred = np.asarray(y), np.asarray(pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }
    if proba is not None:
        metrics, skipped = _probability_metrics(y, proba)
        out.update(metrics)
        if skipped:
            out["skipped_metrics"] = skipped
    return out
