_LABELS = {
    "f1_weighted": "F1 score (weighted)",
    "precision_weighted": "Precision (weighted)",
    "recall_weighted": "Recall (weighted)",
    "roc_auc": "ROC AUC",
    "mae": "MAE",
    "mse": "MSE",
    "rmse": "RMSE",
    "r2": "R²",
    "median_ae": "Median absolute error",
    "samples": "Samples",
    "examples": "Error examples",
    "largest": "Largest errors",
    "X": "X",
    "y": "y",
}


def display_name(value):
    """Return a readable label for a report field."""
    text = str(value).replace("_", " ")
    return _LABELS.get(value, text[:1].upper() + text[1:])
