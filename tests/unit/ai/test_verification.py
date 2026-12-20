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
    ('- The model may benefit from more data.', 'qualitative'),
    ('- Accuracy is 99% on the test set.', 'unverifiable'),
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
    assert result['summary'] == {'verified': 1, 'contradicted': 1, 'unverifiable': 0}
    assert result['qualitative_observations'] == 1
    assert result['finding_1']['actual'] == 0.8512
    assert result['finding_2']['evidence'] == 'MODEL PERFORMANCE.test.samples'


FRACTION_METRICS = ['accuracy', 'balanced_accuracy', 'roc_auc', 'average_precision', 'iou', 'mean_iou',
                    'dice'] + [f'{m}{s}' for m in ('precision', 'recall', 'f1')
                               for s in ('', '_weighted', '_macro', '_micro', '_binary', '_samples')]


@pytest.mark.parametrize('metric', FRACTION_METRICS)
def test_percent_notation_supported_for_fractional_metrics(metric):
    perf = {'test': {metric: 0.8512}}
    assert verify_insights(f'- test.{metric} = 85.12%', perf)[0]['status'] == 'verified'
    assert verify_insights(f'- test.{metric} = 95%', perf)[0]['status'] == 'contradicted'


@pytest.mark.parametrize('metric', ['r2', 'explained_variance', 'silhouette', 'mape', 'smape', 'rmse', 'log_loss'])
def test_percent_notation_rejected_for_non_fraction_metrics(metric):
    record = verify_insights(f'- test.{metric} = 12%', {'test': {metric: 0.12}})[0]
    assert record['status'] == 'unverifiable'
    assert record['reason'] == 'Percent notation is not supported for this metric'


@pytest.mark.parametrize('line,status', [
    ('- The r2 score looks strong and f1_weighted is stable.', 'qualitative'),
    ('- Consider collecting more representative data.', 'qualitative'),
    ('- Precision is about 0.9.', 'unverifiable'),
    ('- The top 3 features dominate.', 'unverifiable'),
])
def test_qualitative_observations_separated_from_numeric_claims(line, status):
    assert verify_insights(line, PERF)[0]['status'] == status


def test_qualitative_observations_excluded_from_summary():
    text = '- test.accuracy = 0.85\n- Collect more data.\n- Monitor drift.\n- Recall is 70%.'
    result = verification_section(text, PERF)
    assert result['summary'] == {'verified': 1, 'contradicted': 0, 'unverifiable': 1}
    assert result['qualitative_observations'] == 2
    assert [k for k in result if k.startswith('finding_')] == ['finding_1', 'finding_2']
    assert all(result[k]['status'] != 'qualitative' for k in result if k.startswith('finding_'))


@pytest.mark.parametrize('performance,reason', [
    (None, 'MODEL PERFORMANCE is missing or malformed'),
    ([], 'MODEL PERFORMANCE is missing or malformed'),
    ('accuracy=0.85', 'MODEL PERFORMANCE is missing or malformed'),
    ({}, 'Metrics for the test split are missing or malformed'),
    ({'test': None}, 'Metrics for the test split are missing or malformed'),
    ({'test': [0.85]}, 'Metrics for the test split are missing or malformed'),
    ({'test': 'accuracy=0.85'}, 'Metrics for the test split are missing or malformed'),
    ({'test': {}}, 'Missing or non-finite scalar metric'),
    ({'test': {'accuracy': '0.85'}}, 'Missing or non-finite scalar metric'),
    ({'test': {'accuracy': None}}, 'Missing or non-finite scalar metric'),
])
def test_missing_or_malformed_performance_never_raises(performance, reason):
    record = verify_insights('- test.accuracy = 0.85', performance)[0]
    assert record['status'] == 'unverifiable'
    assert record['reason'] == reason
    section = verification_section('- test.accuracy = 0.85\n- Looks fine.', performance)
    assert section['summary'] == {'verified': 0, 'contradicted': 0, 'unverifiable': 1}
    assert section['qualitative_observations'] == 1


@pytest.mark.parametrize('value', [10**400, -10**400, 10**5000], ids=['1e400', '-1e400', '1e5000'])
def test_huge_integer_metric_is_unverifiable_not_an_error(value):
    record = verify_insights('- test.accuracy = 0.85', {'test': {'accuracy': value}})[0]
    assert record['status'] == 'unverifiable'
    assert record['reason'] == 'Missing or non-finite scalar metric'
    section = verification_section('- test.accuracy = 0.85', {'test': {'accuracy': value}})
    assert section['summary'] == {'verified': 0, 'contradicted': 0, 'unverifiable': 1}
