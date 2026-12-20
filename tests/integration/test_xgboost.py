import pytest
xgboost = pytest.importorskip('xgboost')
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score
from modelbrief import ModelBrief


def test_xgboost_classification_report(tmp_path):
    X, y = make_classification(n_samples=100, n_features=5, random_state=7)
    model = xgboost.XGBClassifier(n_estimators=5, max_depth=2, random_state=7,
                                 n_jobs=1, eval_metric='logloss').fit(X[:70], y[:70])
    report = ModelBrief(model, X_test=X[70:], y_test=y[70:], task='classification')
    result = report.analyse()
    metrics = result.section('MODEL PERFORMANCE').content['test']
    assert metrics['samples'] == 30
    assert metrics['accuracy'] == pytest.approx(accuracy_score(y[70:], model.predict(X[70:])))
    assert sum(map(sum, metrics['confusion_matrix'])) == 30
    page = report.html(tmp_path / 'xgboost.html').read_text(encoding='utf-8')
    assert '<h2>Model performance</h2>' in page
    assert f'<td data-split="Test"><span class="number">{metrics["accuracy"]}</span></td>' in page
