from ..metrics.clustering import clustering_metrics


def analyse(X, labels):
    return clustering_metrics(X, labels)
