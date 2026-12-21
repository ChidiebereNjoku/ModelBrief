from ..metrics.regression import regression_metrics


def analyse(y, pred):
    return regression_metrics(y, pred)
