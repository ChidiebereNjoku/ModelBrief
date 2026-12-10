import pytest
from modelbrief.ai.verification import verify_insights, verification_section

PERF = {"train": {"accuracy": 0.98}, "test": {"accuracy": 0.8512, "samples": 20,
        "rmse": 1.23456, "r2": -0.125, "predictions_generated": True,
        "confusion_matrix": [[1, 2], [3, 4]], "mae": float('nan')}}

@pytest.mark.parametrize('claim,status', [
    ('- test.accuracy = 0.85', 'verified'),
    ('- test.accuracy = 85.12%', 'verified'),
    ('- test.accuracy = 99%', 'contradicted'),
    ('- train.accuracy = 0.85', 'contradicted'),
    ('- test.rmse = 1.235', 'verified'),
    ('- test.r2 = -0.125', 'verified'),
    ('- test.samples = 20', 'verified'),
    ('- test.samples = 20.1', 'contradicted'),
    ('- test.rmse = 123.456%', 'unverifiable'),
    ('- validation.accuracy = 0.85', 'unverifiable'),
    ('- test.unknown = 0.85', 'unverifiable'),
    ('- test.predictions_generated = 1', 'unverifiable'),
    ('- test.confusion_matrix = 1', 'unverifiable'),
    ('- test.mae = 0', 'unverifiable'),
    ('- test.accuracy = 0.85 and the model is perfect', 'unverifiable'),
    ('- test.accuracy = 0.85; train.accuracy = 0.98', 'unverifiable'),
    ('- The model may benefit from more data.', 'unverifiable'),
    ('- test.accuracy = NaN', 'unverifiable'),
    ('- test.accuracy = 1', 'contradicted'),
    ('- test.accuracy = 8.512e-1', 'unverifiable'),
    ('', 'unverifiable'),
    (None, 'unverifiable'),
])
def test_claims(claim, status):
    assert verify_insights(claim, PERF)[0]['status'] == status


def test_summary_keeps_contradictions_and_unknowns_separate():
    result = verification_section('- test.accuracy = 85.12%\n- test.samples = 3\n- Improve data quality.', PERF)
    assert result['summary'] == {'verified': 1, 'contradicted': 1, 'unverifiable': 1}
    assert result['finding_1']['actual'] == 0.8512
    assert result['finding_2']['evidence'] == 'MODEL PERFORMANCE.test.samples'
