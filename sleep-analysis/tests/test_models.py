from src.data_generator import generate_sleep_data
from src.anomaly_models import detect_anomalies


def test_generator_and_models_are_reproducible_shape():
    data = generate_sleep_data(users=2, nights_per_user=12, random_state=5)
    result, _ = detect_anomalies(data, contamination=.1, random_state=5)
    assert len(result) == 24
    assert "ensemble_score" in result
    assert result.anomaly_label.sum() > 0
