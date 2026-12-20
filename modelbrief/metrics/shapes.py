import numpy as np


def _flatten_column(a):
    a = np.asarray(a)
    return a.reshape(-1) if a.ndim == 2 and a.shape[1] == 1 else a


def align_target(y, pred):
    """Return ``y`` and ``pred`` as arrays with matching shapes.

    A single-column target such as ``df[["target"]]`` has shape ``(n, 1)``
    while most models predict ``(n,)``. Comparing the two with numpy
    broadcasts them into an ``(n, n)`` matrix, which silently skews every
    metric computed from it. Single-column inputs are flattened to ``(n,)``,
    and 1-D inputs of different lengths raise a clear error. Anything else
    (e.g. segmentation masks or multi-output targets) is returned as is.
    """
    y, pred = _flatten_column(y), _flatten_column(pred)
    if y.ndim == 1 and pred.ndim == 1 and len(y) != len(pred):
        raise ValueError(f"y has {len(y)} values but the model returned {len(pred)} predictions")
    return y, pred
