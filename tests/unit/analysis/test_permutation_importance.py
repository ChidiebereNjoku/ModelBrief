import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from modelbrief import ModelBrief
from modelbrief.analysis.permutation_importance import permutation_importance


class FirstColumnClassifier:
    """Predicts from feature 0 only, so only feature 0 should matter."""

    _estimator_type = "classifier"

    def __init__(self):
        self.fit_calls = 0

    def fit(self, X, y):
        self.fit_calls += 1
        return self

    def predict(self, X):
        return (np.asarray(X)[:, 0] > 0).astype(int)


class SecondColumnRegressor:
    _estimator_type = "regressor"

    def predict(self, X):
        return 3.0 * np.asarray(X)[:, 1]


def _signal_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    return X, (X[:, 0] > 0).astype(int)


def test_only_the_used_feature_gets_importance():
    X, y = _signal_data()
    result = permutation_importance(FirstColumnClassifier().predict, X, y, "classification", ["a", "b", "c"])

    names = [name for name, _ in result["ranking"]]
    scores = dict(result["ranking"])
    assert names[0] == "a"
    assert scores["a"] > 0.3
    assert scores["b"] == 0.0 and scores["c"] == 0.0
    assert result["metric"] == "accuracy"
    assert result["baseline_score"] == 1.0
    assert set(result["std"]) == {"a", "b", "c"}


def test_regression_uses_r2_drop():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3))
    y = 3.0 * X[:, 1]
    result = permutation_importance(SecondColumnRegressor().predict, X, y, "regression")

    assert result["metric"] == "r2"
    assert result["ranking"][0][0] == "feature_1"
    assert result["ranking"][0][1] > 1.0  # R² drops from 1 to about -1


def test_results_are_reproducible_with_a_fixed_seed():
    X, y = _signal_data()
    predict = FirstColumnClassifier().predict

    first = permutation_importance(predict, X, y, "classification", random_state=7)
    second = permutation_importance(predict, X, y, "classification", random_state=7)

    assert first == second


def test_large_inputs_are_subsampled():
    X, y = _signal_data(n=1000)
    calls = []

    def predict(data):
        calls.append(len(data))
        return FirstColumnClassifier().predict(data)

    result = permutation_importance(predict, X, y, "classification", n_repeats=2, max_samples=100)

    assert result["samples"] == 100
    assert set(calls) == {100}
    assert len(calls) == 1 + 3 * 2  # baseline + features * repeats


def test_too_many_features_raises():
    X, y = _signal_data()
    with pytest.raises(ValueError, match="permutation_max_features"):
        permutation_importance(FirstColumnClassifier().predict, X, y, "classification", max_features=2)


@pytest.mark.parametrize(
    "task, X",
    [
        ("clustering", np.zeros((10, 2))),
        ("image_segmentation", np.zeros((10, 2))),
        ("classification", np.zeros((10, 2, 2, 3))),  # images
        ("classification", np.array(["some text"] * 10)),  # raw text
    ],
)
def test_unsupported_tasks_and_shapes_return_none(task, X):
    assert permutation_importance(lambda d: np.zeros(len(d)), X, np.zeros(10), task) is None


def test_dataframe_columns_keep_their_dtype():
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame(
        {"num": np.arange(40, dtype=float), "cat": pd.Categorical(["x", "y"] * 20)},
        index=np.arange(100, 140),  # non-default index must not misalign the shuffle
    )
    y = (X["num"] > 19).astype(int).to_numpy()
    seen_dtypes = []

    def predict(frame):
        seen_dtypes.append(str(frame["cat"].dtype))
        return (frame["num"] > 19).astype(int).to_numpy()

    result = permutation_importance(predict, X, y, "classification", ["num", "cat"])

    assert set(seen_dtypes) == {"category"}
    assert dict(result["ranking"])["cat"] == 0.0
    assert dict(result["ranking"])["num"] > 0.3


def test_report_falls_back_to_permutation_for_pipeline_without_importances():
    X, y = make_classification(n_samples=200, n_features=4, n_informative=2, n_redundant=0, random_state=0)
    model = make_pipeline(StandardScaler(), SVC()).fit(X, y)
    report = ModelBrief(model, X_test=X, y_test=y, feature_names=["a", "b", "c", "d"])
    result = report.analyse()
    content = result.section("FEATURE IMPORTANCE").content

    assert content["available"] is True
    assert content["method"] == "permutation"
    assert content["split"] == "test"
    assert {name for name, _ in content["ranking"]} == {"a", "b", "c", "d"}
    assert result.figures[0]["title"] == "Permutation feature importance"


def test_report_prefers_validation_split_for_permutation():
    X, y = make_regression(n_samples=200, n_features=3, random_state=0)
    model = SVR().fit(X, y)
    content = (
        ModelBrief(model, X_train=X, y_train=y, X_val=X[:50], y_val=y[:50], X_test=X[50:], y_test=y[50:])
        .analyse()
        .section("FEATURE IMPORTANCE")
        .content
    )

    assert content["split"] == "validation"
    assert content["samples"] == 50
    assert content["metric"] == "r2"


def test_report_keeps_native_importance_when_available():
    from sklearn.ensemble import RandomForestClassifier

    X, y = make_classification(n_samples=100, n_features=4, random_state=0)
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
    content = ModelBrief(model, X_test=X, y_test=y).analyse().section("FEATURE IMPORTANCE").content

    assert content["method"] == "native"


def test_permutation_importance_can_be_disabled():
    X, y = make_classification(n_samples=100, n_features=4, random_state=0)
    model = KNeighborsClassifier().fit(X, y)
    content = (
        ModelBrief(model, X_test=X, y_test=y, permutation_importance=False)
        .analyse()
        .section("FEATURE IMPORTANCE")
        .content
    )

    assert content == {"available": False, "ranking": []}


def test_report_never_fits_the_model():
    X, y = _signal_data(n=100)
    model = FirstColumnClassifier()
    ModelBrief(model, X_test=X, y_test=y).analyse()

    assert model.fit_calls == 0


def test_failure_becomes_a_warning():
    class ShapeShifter:
        _estimator_type = "classifier"

        def predict(self, X):
            X = np.asarray(X)
            return np.zeros(len(X)) if X[0, 0] == 0 else np.zeros(len(X) + 1)

    X = np.zeros((20, 2))
    X[0, 0] = 1.0  # first row decides the output length; shuffling changes it
    y = np.zeros(20)
    result = ModelBrief(ShapeShifter(), X_test=X, y_test=y, permutation_max_samples=None).analyse()

    assert result.section("FEATURE IMPORTANCE").content["available"] is False
    assert any(w.startswith("Permutation importance skipped") for w in result.warnings)


# --- Parameter validation -------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"n_repeats": 0}, "n_repeats must be an integer >= 1"),
        ({"n_repeats": -1}, "n_repeats must be an integer >= 1"),
        ({"n_repeats": 2.5}, "n_repeats must be an integer >= 1"),
        ({"n_repeats": True}, "n_repeats must be an integer >= 1"),
        ({"max_samples": 0}, "max_samples must be an integer >= 2 or None"),
        ({"max_samples": 1}, "max_samples must be an integer >= 2 or None"),
        ({"max_features": 0}, "max_features must be an integer >= 1 or None"),
        ({"max_features": "10"}, "max_features must be an integer >= 1 or None"),
    ],
)
def test_invalid_settings_are_rejected(kwargs, message):
    X, y = _signal_data(n=50)
    with pytest.raises(ValueError, match=message):
        permutation_importance(FirstColumnClassifier().predict, X, y, "classification", **kwargs)


def test_numpy_integers_and_none_limits_are_accepted():
    X, y = _signal_data(n=50)
    result = permutation_importance(
        FirstColumnClassifier().predict,
        X,
        y,
        "classification",
        n_repeats=np.int64(2),
        max_samples=None,
        max_features=None,
    )
    assert result["n_repeats"] == 2
    assert result["samples"] == 50
    assert all(np.isfinite(v) for _, v in result["ranking"])


def test_invalid_setting_in_report_becomes_a_warning():
    X, y = _signal_data(n=50)
    result = ModelBrief(FirstColumnClassifier(), X_test=X, y_test=y, permutation_repeats=0).analyse()

    assert result.section("FEATURE IMPORTANCE").content == {"available": False, "ranking": []}
    assert any("n_repeats must be an integer >= 1" in w for w in result.warnings)


# --- Input validation -----------------------------------------------------


def test_flattened_images_are_skipped_for_computer_vision():
    images = np.random.default_rng(0).normal(size=(20, 64))  # 8x8 images, flattened
    assert permutation_importance(lambda d: np.zeros(len(d)), images, np.zeros(20), "computer_vision") is None


def test_multi_output_regression_is_skipped():
    X = np.random.default_rng(0).normal(size=(30, 3))
    y = X[:, :2]
    assert permutation_importance(lambda d: np.asarray(d)[:, :2], X, y, "regression") is None


def test_single_column_target_is_flattened():
    X, y = _signal_data(n=50)
    result = permutation_importance(FirstColumnClassifier().predict, X, y.reshape(-1, 1), "classification")
    assert result["ranking"][0][0] == "feature_0"


# --- Edge cases -----------------------------------------------------------


def test_multiclass_classification():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = np.digitize(X[:, 2], [-0.5, 0.5])  # three classes driven by feature 2

    result = permutation_importance(lambda d: np.digitize(np.asarray(d)[:, 2], [-0.5, 0.5]), X, y, "classification")

    assert set(np.unique(y)) == {0, 1, 2}
    assert result["ranking"][0][0] == "feature_2"
    assert result["ranking"][0][1] > 0.4
    assert {name for name, value in result["ranking"] if value == 0.0} == {"feature_0", "feature_1"}


def test_constant_regression_target_gives_finite_scores():
    X = np.random.default_rng(0).normal(size=(50, 3))
    result = permutation_importance(lambda d: np.asarray(d)[:, 0], X, np.ones(50), "regression")

    assert all(np.isfinite(v) for _, v in result["ranking"])
    assert np.isfinite(result["baseline_score"])


def test_negative_importance_is_kept_and_ranked_last():
    # Feature 1 is a noisy copy of feature 0. The model flips its answer when
    # both are high, so its mistakes line up with feature 1. Shuffling feature 1
    # breaks that link, the model makes fewer mistakes, and the importance of
    # feature 1 comes out negative.
    rng = np.random.default_rng(0)
    x0 = rng.normal(size=400)
    X = np.c_[x0, x0 + rng.normal(scale=0.1, size=400)]
    y = (X[:, 0] > 0).astype(int)

    def predict(d):
        d = np.asarray(d)
        right = (d[:, 0] > 0).astype(int)
        return np.where((d[:, 0] > 0) & (d[:, 1] > 0.5), 1 - right, right)

    result = permutation_importance(predict, X, y, "classification", n_repeats=10)
    scores = dict(result["ranking"])

    assert scores["feature_1"] < 0
    assert result["ranking"][-1][0] == "feature_1"


def test_empty_native_importances_are_kept_as_native():
    class EmptyImportanceModel:
        _estimator_type = "classifier"
        feature_importances_ = ()

        def predict(self, X):
            return np.arange(len(X)) % 2

    content = (
        ModelBrief(EmptyImportanceModel(), X_test=[[1], [2]], y_test=[0, 1])
        .analyse()
        .section("FEATURE IMPORTANCE")
        .content
    )
    assert content == {"available": True, "method": "native", "ranking": []}


# --- Report outputs -------------------------------------------------------


def _permutation_report():
    X, y = make_classification(n_samples=120, n_features=4, n_informative=2, n_redundant=0, random_state=0)
    model = make_pipeline(StandardScaler(), SVC()).fit(X, y)
    return ModelBrief(model, X_test=X, y_test=y, feature_names=["a", "b", "c", "d"])


def test_console_output_shows_permutation_metadata():
    text = str(_permutation_report().show())
    section = text[text.index("FEATURE IMPORTANCE") : text.index("MODEL PERFORMANCE")]

    for field in ('"method": "permutation"', '"split": "test"', '"metric": "accuracy"', '"std"', '"baseline_score"'):
        assert field in section


def test_html_output_shows_permutation_metadata_and_chart(tmp_path):
    report = _permutation_report()
    path = tmp_path / "report.html"
    report.html(str(path))
    html = path.read_text(encoding="utf-8")

    assert "FEATURE IMPORTANCE" in html
    assert "&quot;permutation&quot;" in html or '"permutation"' in html
    assert "Permutation feature importance" in html
    assert "data:image/png;base64," in html


def test_pdf_output_renders_with_permutation_chart(tmp_path):
    report = _permutation_report()
    path = tmp_path / "report.pdf"
    report.pdf(str(path))

    assert path.read_bytes().startswith(b"%PDF")
    assert path.stat().st_size > 10_000  # includes the embedded chart
    assert report.result.figures[0]["title"] == "Permutation feature importance"
