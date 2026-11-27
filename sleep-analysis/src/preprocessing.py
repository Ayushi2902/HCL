"""Schema normalization and leakage-safe preprocessing utilities."""
from __future__ import annotations
import logging
import re
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LOGGER = logging.getLogger(__name__)


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Map common Kaggle and nightly field names into a stable snake_case schema."""
    data = frame.copy()
    data.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_") for c in data.columns]
    aliases = {"person_id": "user_id", "sleep_duration": "sleep_duration", "quality_of_sleep": "quality_of_sleep",
               "physical_activity_level": "physical_activity_level", "bmi_category": "bmi_category",
               "sleep_disorder": "sleep_disorder", "daily_steps": "daily_steps", "heart_rate": "heart_rate"}
    data = data.rename(columns={key: value for key, value in aliases.items() if key in data.columns})
    if "blood_pressure" in data:
        bp = data["blood_pressure"].astype("string").str.extract(r"(?P<systolic>\d+(?:\.\d+)?)/(?P<diastolic>\d+(?:\.\d+)?)")
        for col in ("systolic", "diastolic"):
            data[col] = pd.to_numeric(bp[col], errors="coerce")
    if "bmi_category" in data:
        data["bmi_category"] = data["bmi_category"].replace({"Normal Weight": "Normal", "normal weight": "Normal"})
    if "date" in data:
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
    return data


def build_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    """Create fit-on-training-data imputation/encoding/scaling pipeline."""
    numeric = frame.select_dtypes(include="number").columns.tolist()
    categorical = frame.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    return ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ], remainder="drop")


def cap_iqr(frame: pd.DataFrame) -> pd.DataFrame:
    """Cap numeric values to 1.5-IQR fences, retaining missing values."""
    data = frame.copy()
    for col in data.select_dtypes(include="number"):
        q1, q3 = data[col].quantile([.25, .75])
        spread = q3 - q1
        if pd.notna(spread) and spread > 0:
            data[col] = data[col].clip(q1 - 1.5 * spread, q3 + 1.5 * spread)
    return data


def prepare_data(frame: pd.DataFrame, cap_outliers: bool = True) -> pd.DataFrame:
    """Normalize labels, remove exact duplicates and safely coerce likely numeric fields."""
    data = normalize_columns(frame).drop_duplicates().reset_index(drop=True)
    for col in data.columns:
        if col not in {"user_id", "gender", "occupation", "bmi_category", "sleep_disorder", "date", "bedtime", "wake_time"}:
            if data[col].dtype == "object":
                converted = pd.to_numeric(data[col], errors="coerce")
                if converted.notna().any():
                    data[col] = converted
    if cap_outliers:
        data = cap_iqr(data)
    LOGGER.info("Prepared %d rows; missing values by column: %s", len(data), data.isna().sum().to_dict())
    return data
