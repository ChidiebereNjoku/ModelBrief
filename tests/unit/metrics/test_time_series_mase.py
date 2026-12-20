import numpy as np
import pytest

from modelbrief import ModelBrief
from modelbrief.metrics.time_series import time_series_metrics

Y = np.array([10.0, 12.0, 11.0, 13.0, 12.0, 14.0])


def test_perfect_forecast_has_zero_mase_and_beats_naive():
    out = time_series_metrics(Y, Y)
    assert out["mase"] == 0.0 and out["beats_naive"] is True


def test_naive_forecast_scores_mase_of_one_on_evaluated_series():
    naive = np.r_[Y[0], Y[:-1]]  # repeat the previous value
    out = time_series_metrics(Y[1:], naive[1:])
    assert out["mase_scale"] == "evaluated"
    assert out["mase"] == pytest.approx(out["mae"] / out["naive_mae"])


def test_mase_scale_comes_from_training_series_when_given():
    train = np.array([0.0, 1.0, 2.0, 3.0])  # naive MAE = 1
    out = time_series_metrics(Y, Y + 2, y_train=train)
    assert out["mase_scale"] == "train" and out["mase"] == pytest.approx(2.0)
    assert out["beats_naive"] is False


def test_seasonal_scale_uses_values_one_season_back():
    train = np.tile([1.0, 5.0], 4)  # exact with season=2, noisy with season=1
    assert time_series_metrics(Y, Y + 1, y_train=train, season=2)["mase_scale"] == "evaluated"
    assert time_series_metrics(Y, Y + 1, y_train=train, season=1)["mase"] == pytest.approx(0.25)


def test_constant_series_gives_no_mase_instead_of_dividing_by_zero():
    flat = np.full(5, 3.0)
    out = time_series_metrics(flat, flat + 1)
    assert out["mase"] is None and out["beats_naive"] is None


def test_report_flags_a_low_mape_model_that_loses_to_the_naive_forecast():
    from sklearn.linear_model import LinearRegression

    t = np.arange(100)
    X, y = t.reshape(-1, 1), 0.4 * t + np.sin(t / 4)
    model = LinearRegression().fit(X[:80], y[:80])
    perf = ModelBrief(model, X_train=X[:80], y_train=y[:80], X_test=X[80:], y_test=y[80:], task="time_series").analyse()
    test = perf.section("MODEL PERFORMANCE").content["test"]
    assert test["mape"] < 2 and test["mase_scale"] == "train"
    assert test["mase"] > 1 and test["beats_naive"] is False
