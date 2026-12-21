"""Model-agnostic permutation feature importance.

Many trained models expose no ``feature_importances_`` or ``coef_`` attribute:
SVMs with non-linear kernels, k-nearest neighbours, MLPs, most scikit-learn
Pipelines, and PyTorch or Keras models trained on tabular data. For those,
ModelBrief can still estimate how much the model relies on each feature by
shuffling one column at a time and measuring how much the score drops.

Only the model's prediction function is called. The model is never fitted.
"""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral
from typing import Any

import numpy as np

# Image tasks are skipped even when images arrive as flattened 2-D arrays:
# shuffling one pixel column says little about what the model looks at.
CLASSIFICATION_TASKS = (
    "classification",
    "anomaly_detection",
    "nlp",
    "text_classification",
    "sentiment",
)
REGRESSION_TASKS = ("regression", "time_series")


def _check_int(name: str, value: Any, minimum: int, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        allowed = f"an integer >= {minimum}" + (" or None" if allow_none else "")
        raise ValueError(f"{name} must be {allowed}, got {value!r}")


def _score_function(task: str) -> tuple[str, Callable[[np.ndarray, np.ndarray], float]] | None:
    if task in CLASSIFICATION_TASKS:
        return "accuracy", lambda y, p: float(np.mean(y == p))
    if task in REGRESSION_TASKS:
        from sklearn.metrics import r2_score

        return "r2", lambda y, p: float(r2_score(y, p))
    return None


def _is_frame(X: Any) -> bool:
    return hasattr(X, "iloc") and hasattr(X, "columns")


def _take_rows(X: Any, idx: np.ndarray) -> Any:
    if _is_frame(X):
        return X.iloc[idx].reset_index(drop=True)
    return np.asarray(X)[idx]


def _shuffled_copy(X: Any, column: int, perm: np.ndarray) -> Any:
    """Return a copy of ``X`` with one column permuted, keeping its dtype."""
    if _is_frame(X):
        shuffled = X.iloc[:, column].iloc[perm].reset_index(drop=True)
        out = X.copy()
        if hasattr(out, "isetitem"):
            out.isetitem(column, shuffled)
        else:  # pandas < 1.5
            out.iloc[:, column] = shuffled.to_numpy()
        return out
    out = X.copy()
    out[:, column] = X[perm, column]
    return out


def permutation_importance(
    predict: Callable[[Any], Any],
    X: Any,
    y: Any,
    task: str,
    feature_names: list[str] | None = None,
    n_repeats: int = 5,
    max_samples: int | None = 2000,
    max_features: int | None = 100,
    random_state: int | None = 0,
) -> dict[str, Any] | None:
    """Estimate feature importance by permuting one feature at a time.

    The importance of a feature is the mean drop in score (accuracy for
    classification tasks, R² for regression tasks) over ``n_repeats``
    shuffles of that feature. A value near zero means the model does not use
    the feature; a negative value means shuffling it did slightly better than
    the original, which usually indicates noise.

    Returns ``None`` when the task or the input shape is not supported, so the
    caller can report importance as unavailable: image tasks (including
    flattened images), clustering, segmentation, non-2-D inputs and
    multi-output targets. Raises ``ValueError`` for invalid settings or when
    the input exceeds ``max_features``.
    """
    _check_int("n_repeats", n_repeats, 1)
    _check_int("max_samples", max_samples, 2, allow_none=True)
    _check_int("max_features", max_features, 1, allow_none=True)
    scorer = _score_function(task)
    if scorer is None or X is None or y is None:
        return None
    metric, score = scorer

    if not _is_frame(X):
        X = np.asarray(X)
    if len(getattr(X, "shape", ())) != 2:
        return None

    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.reshape(-1)
    if y.ndim != 1 or len(y) != X.shape[0] or len(y) < 2:
        return None

    n_rows, n_features = X.shape
    if n_features == 0:
        return None
    if max_features is not None and n_features > max_features:
        raise ValueError(
            f"{n_features} features exceeds permutation_max_features={max_features}; "
            "raise the limit to compute permutation importance"
        )

    rng = np.random.default_rng(random_state)
    if max_samples is not None and n_rows > max_samples:
        idx = np.sort(rng.choice(n_rows, size=max_samples, replace=False))
        X, y = _take_rows(X, idx), y[idx]
    elif _is_frame(X):
        X = X.reset_index(drop=True)
    n_rows = X.shape[0]

    def evaluate(data: Any) -> float:
        pred = np.asarray(predict(data))
        if pred.ndim == 2 and pred.shape[1] == 1:
            pred = pred.reshape(-1)
        if pred.shape != y.shape:
            raise ValueError(f"predictions with shape {pred.shape} do not match targets with shape {y.shape}")
        return score(y, pred)

    baseline = evaluate(X)
    names = (
        list(feature_names)
        if feature_names and len(feature_names) == n_features
        else [f"feature_{i}" for i in range(n_features)]
    )

    drops = np.empty((n_features, n_repeats))
    for j in range(n_features):
        for r in range(n_repeats):
            drops[j, r] = baseline - evaluate(_shuffled_copy(X, j, rng.permutation(n_rows)))

    means = drops.mean(axis=1)
    stds = drops.std(axis=1)
    order = np.argsort(-means, kind="stable")
    return {
        "ranking": [(names[j], float(means[j])) for j in order],
        "std": {names[j]: float(stds[j]) for j in order},
        "metric": metric,
        "baseline_score": baseline,
        "n_repeats": int(n_repeats),
        "samples": int(n_rows),
    }
