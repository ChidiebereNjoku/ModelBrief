from ..metrics.time_series import time_series_metrics


def analyse(y, pred):
    return time_series_metrics(y, pred)
