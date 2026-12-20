import numpy as np
from sklearn.dummy import DummyClassifier
from modelbrief import ModelBrief
from modelbrief.ai.providers import groq


def test_ai_findings_checked_against_actual_metrics(monkeypatch, tmp_path):
    calls = []
    class FakeProvider:
        def complete(self, system, user):
            calls.append((system, user))
            if len(calls) == 1:
                return '- test.accuracy = 50%\n- test.accuracy = 90%\n- Consider collecting more data.'
            return '- Review the test results.'
    monkeypatch.setattr(groq, 'GroqProvider', FakeProvider)
    X = np.arange(8).reshape(-1, 1)
    y = np.array([0, 1] * 4)
    model = DummyClassifier(strategy='constant', constant=0).fit(X[:4], y[:4])
    report = ModelBrief(model, X_test=X[4:], y_test=y[4:], ai=True)
    result = report.analyse()
    assert result.section('MODEL PERFORMANCE').content['test']['accuracy'] == 0.5
    verification = result.section('AI INSIGHT VERIFICATION').content
    assert verification['summary'] == {'verified': 1, 'contradicted': 1, 'unverifiable': 0}
    assert verification['qualitative_observations'] == 1
    assert result.section('AI EXPLANATION').content['text'].startswith('- test.accuracy')
    assert result.recommendations == ['- Review the test results.']
    console = report.show()
    assert 'AI INSIGHT VERIFICATION' in console and 'contradicted' in console
    assert 'qualitative_observations' in console
    html = report.html(tmp_path / 'report.html').read_text(encoding='utf-8')
    assert 'AI INSIGHT VERIFICATION' in html and 'contradicted' in html
    assert report.pdf(tmp_path / 'report.pdf').read_bytes().startswith(b'%PDF')
    assert len(calls) == 2  # Cached report; no live requests or repeated API calls.


def test_non_ai_path_unchanged(monkeypatch):
    def unexpected():
        raise AssertionError('AI provider must not be initialized')
    monkeypatch.setattr(groq, 'GroqProvider', unexpected)
    X = np.arange(8).reshape(-1, 1)
    y = np.array([0, 1] * 4)
    model = DummyClassifier(strategy='constant', constant=0).fit(X[:4], y[:4])
    result = ModelBrief(model, X_test=X[4:], y_test=y[4:]).analyse()
    assert result.section('AI INSIGHT VERIFICATION') is None
    assert result.section('MODEL PERFORMANCE').content['test']['accuracy'] == 0.5


def test_ai_verification_with_missing_performance(monkeypatch, tmp_path):
    class FakeProvider:
        def complete(self, system, user):
            return '- test.accuracy = 0.5\n- The model needs more data.'
    monkeypatch.setattr(groq, 'GroqProvider', FakeProvider)
    X = np.arange(8).reshape(-1, 1)
    y = np.array([0, 1] * 4)
    model = DummyClassifier(strategy='constant', constant=0).fit(X[:4], y[:4])
    report = ModelBrief(model, X_train=X[:4], y_train=y[:4], ai=True)  # no test split
    result = report.analyse()
    assert 'test' not in result.section('MODEL PERFORMANCE').content
    verification = result.section('AI INSIGHT VERIFICATION').content
    assert verification['summary'] == {'verified': 0, 'contradicted': 0, 'unverifiable': 1}
    assert verification['finding_1']['reason'] == 'Metrics for the test split are missing or malformed'
    assert 'AI INSIGHT VERIFICATION' in report.show()
    assert 'AI INSIGHT VERIFICATION' in report.html(tmp_path / 'r.html').read_text(encoding='utf-8')
    assert report.pdf(tmp_path / 'r.pdf').read_bytes().startswith(b'%PDF')
