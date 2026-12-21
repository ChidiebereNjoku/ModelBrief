import numpy as np
import pytest

from modelbrief.metrics.regression import regression_metrics
from modelbrief.metrics.shapes import align_target
from modelbrief.metrics.time_series import time_series_metrics
from modelbrief.visualization.errors import largest_errors

Y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
PRED = Y + 0.5


def test_align_target_flattens_single_column_inputs():
    y, pred = align_target(Y.reshape(-1, 1), PRED)
    assert y.shape == pred.shape == (5,)
    y, pred = align_target(Y, PRED.reshape(-1, 1))
    assert y.shape == pred.shape == (5,)


def test_align_target_leaves_multi_dimensional_targets_alone():
    masks = np.zeros((2, 4, 4))
    y, pred = align_target(masks, masks)
    assert y.shape == pred.shape == (2, 4, 4)


def test_align_target_rejects_length_mismatch():
    with pytest.raises(ValueError, match="5 values but the model returned 4"):
        align_target(Y, PRED[:4])


@pytest.mark.parametrize("y,pred", [(Y.reshape(-1, 1), PRED), (Y, PRED.reshape(-1, 1))])
def test_time_series_metrics_match_for_column_and_flat_inputs(y, pred):
    flat = time_series_metrics(Y, PRED)
    assert time_series_metrics(y, pred) == pytest.approx(flat)
    assert flat["mape"] == pytest.approx(22.8333, rel=1e-4)


def test_regression_metrics_match_for_column_and_flat_inputs():
    assert regression_metrics(Y.reshape(-1, 1), PRED) == pytest.approx(regression_metrics(Y, PRED))


def test_largest_errors_returns_numbers_for_column_predictions():
    top = largest_errors(Y, PRED.reshape(-1, 1), n=2)
    assert len(top) == 2
    assert all(isinstance(row["predicted"], float) and row["absolute_error"] == pytest.approx(0.5) for row in top)
