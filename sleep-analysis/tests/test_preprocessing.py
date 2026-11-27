import pandas as pd
from src.preprocessing import normalize_columns, prepare_data, build_preprocessor


def test_blood_pressure_and_bmi_normalization():
    result = normalize_columns(pd.DataFrame({"Blood Pressure": ["126/83"], "BMI Category": ["Normal Weight"]}))
    assert result.loc[0, "systolic"] == 126
    assert result.loc[0, "diastolic"] == 83
    assert result.loc[0, "bmi_category"] == "Normal"


def test_partial_schema_and_preprocessor():
    result = prepare_data(pd.DataFrame({"Sleep Duration": [7.0, None], "Gender": ["F", "M"]}), cap_outliers=False)
    assert "sleep_duration" in result
    assert build_preprocessor(result).fit_transform(result).shape[0] == 2
