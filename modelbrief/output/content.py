import math

METRIC_HELP = {
    "accuracy": "Fraction of predictions that are correct. Higher is better; class imbalance can make it misleading.",
    "balanced_accuracy": (
        "For each class, what fraction of its actual examples did the model find? "
        "Balanced accuracy averages those fractions, giving every class equal weight."
    ),
    "precision_weighted": (
        "Of the examples predicted as a class, what fraction actually belong to it? "
        "The report averages precision across classes, weighting by each class’s actual example count."
    ),
    "recall_weighted": (
        "Of the examples that actually belong to a class, what fraction did the model find? "
        "The report averages recall across classes, weighting by each class’s actual example count."
    ),
    "f1_weighted": (
        "F1 combines precision (how often predictions for a class are right) and recall (how many actual "
        "examples of that class the model finds). F1 is their harmonic mean, so a low value in either pulls "
        "it down. The report averages F1 across classes, weighting by each class’s actual example count."
    ),
    "roc_auc": "How well scores rank classes across thresholds. Higher is better.",
    "log_loss": "Probability prediction error that penalizes confident mistakes. Lower is better.",
    "mae": "Mean absolute prediction error in target units. Lower is better.",
    "mse": "Mean squared prediction error; larger errors have more influence. Lower is better.",
    "rmse": "Square root of mean squared error, in target units. Lower is better.",
    "r2": "Coefficient of determination: 1 is ideal and negative values are possible. Higher is better.",
    "median_ae": "Median absolute prediction error in target units. Lower is better.",
    "explained_variance": "Proportion of target variation explained by predictions. Higher is better; 1 is ideal.",
}

PERFORMANCE_NOTE = (
    "Training scores are typically in-sample. Validation and test scores should use held-out data."
)


def misclassification_rate(count, samples):
    """Return a display rate only when the count and sample size are valid."""
    if (isinstance(count, int) and not isinstance(count, bool)
            and isinstance(samples, int) and not isinstance(samples, bool) and 0 <= count <= samples and samples):
        return f"{count / samples:.1%}"
    return None


def valid_feature_ranking(ranking):
    """Return whether a ranking can be shown as numeric feature bars."""
    return isinstance(ranking, (list, tuple)) and all(
        isinstance(item, (list, tuple)) and len(item) == 2
        and isinstance(item[1], (int, float)) and math.isfinite(item[1]) for item in ranking
    )


def same_data(left, right):
    """Compare supported report values without ambiguous array comparisons."""
    if left is right:
        return True
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same_data(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(same_data(a, b) for a, b in zip(left, right))
    if isinstance(left, (str, int, float, bool, type(None))) and isinstance(right, type(left)):
        return left == right
    return False


def feature_importance_note(method):
    """Describe the meaning and limits of feature-importance scores."""
    notes = {
        "absolute_coefficients": (
            "Absolute model coefficients, averaged across classes where applicable. "
            "Values depend on feature scale and do not indicate direction or causation."
        ),
        "model_feature_importances": (
            "Importance values supplied by the model. The interpretation depends on the model and method."
        ),
    }
    return notes.get(method, "Model or adapter-provided scores. Interpretation depends on the model and method.")
