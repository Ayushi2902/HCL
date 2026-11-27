import pandas as pd
from src.anomaly_rules import apply_rules, statistical_scores


def test_rule_flags_and_explanation():
    result = apply_rules(pd.DataFrame({"sleep_duration": [4.2, 8.0], "sleep_efficiency": [71, 92]}))
    assert result.rule_anomaly.tolist() == [True, False]
    assert "below 6 h" in result.loc[0, "anomaly_reason"]


def test_statistics_handles_constant_and_missing_columns():
    result = statistical_scores(pd.DataFrame({"sleep_duration": [7, 7, 7]}))
    assert result.stat_anomaly.sum() == 0
