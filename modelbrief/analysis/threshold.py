import numpy as np


def threshold_counts(model, adapter, split, positive_label):
    """Compute binary validation confusion counts at each distinct probability.

    Args:
        model: Fitted binary classifier exposing classes_.
        adapter: Adapter providing predict_proba for the validation features.
        split: Validation data split containing aligned features and labels.
        positive_label: Class treated as positive.

    Returns:
        A dictionary containing the positive label and threshold rows in the
        order [threshold, true positives, false positives, true negatives, false negatives].

    Raises:
        ValueError: If the labels, model classes, or predicted probabilities are invalid.
    """
    if positive_label is None:
        raise ValueError("An explicit positive_label is required for the threshold explorer.")
    if split.X is None or split.y is None:
        raise ValueError("The threshold explorer requires labeled validation data.")

    classes = np.asarray(getattr(model, "classes_", []))
    if classes.ndim != 1 or len(classes) != 2:
        raise ValueError("The threshold explorer requires a binary model with classes_.")
    positive_index = np.flatnonzero(classes == positive_label)
    if len(positive_index) != 1:
        raise ValueError("positive_label must match one of the model's classes_.")

    y = np.asarray(split.y)
    shape = getattr(split.X, "shape", None)
    n_rows = shape[0] if shape is not None else len(split.X)
    if y.ndim != 1 or len(y) == 0 or len(y) != n_rows:
        raise ValueError("Validation labels must be a non-empty 1D array aligned with X_val.")
    if not np.all(np.isin(y, classes)):
        raise ValueError("Validation labels must belong to the model's classes_.")

    probabilities = adapter.predict_proba(split.X)
    if probabilities is None:
        raise ValueError("The threshold explorer requires predict_proba.")
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(y), 2):
        raise ValueError("predict_proba must return one probability per class and validation row.")
    if not (
        np.issubdtype(probabilities.dtype, np.floating)
        or np.issubdtype(probabilities.dtype, np.integer)
    ):
        raise ValueError("predict_proba must return numeric probabilities.")
    if (
        not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    ):
        raise ValueError("predict_proba must return finite probabilities in [0, 1] that sum to 1.")

    scores = probabilities[:, positive_index[0]]
    positive = y == positive_label
    order = np.argsort(scores)
    sorted_scores = scores[order]
    cumulative_positives = np.concatenate(([0], np.cumsum(positive[order])))
    thresholds = np.unique(np.concatenate(([0.0, 0.5, 1.0], sorted_scores)))
    indices = np.searchsorted(sorted_scores, thresholds, side="left")
    positives = int(np.sum(positive))
    negatives = len(y) - positives
    rows = []
    for threshold, index in zip(thresholds, indices):
        fn = int(cumulative_positives[index])
        tn = int(index - fn)
        rows.append([float(threshold), positives - fn, negatives - tn, tn, fn])
    return {"positive_label": str(positive_label), "counts": rows}
