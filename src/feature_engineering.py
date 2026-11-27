"""Derived sleep and lifestyle features."""
import numpy as np
import pandas as pd


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add available derived fields without requiring any particular source schema."""
    data = frame.copy()
    if "sleep_duration" in data:
        data["sleep_debt"] = (8 - pd.to_numeric(data["sleep_duration"], errors="coerce")).clip(lower=0)
    if "sleep_duration" in data and "sleep_efficiency" not in data and {"time_asleep", "time_in_bed"}.issubset(data.columns):
        data["sleep_efficiency"] = 100 * data["time_asleep"] / data["time_in_bed"].replace(0, np.nan)
    if {"stress_level", "physical_activity_level"}.issubset(data.columns):
        data["stress_activity_ratio"] = data["stress_level"] / data["physical_activity_level"].replace(0, np.nan)
    if "age" in data:
        data["age_group"] = pd.cut(data["age"], [0, 25, 40, 60, np.inf], labels=["18-25", "26-40", "41-60", "60+"])
    if "daily_steps" in data:
        data["steps_bin"] = pd.cut(data["daily_steps"], [-np.inf, 5000, 10000, np.inf], labels=["low", "moderate", "high"])
    if {"user_id", "date", "sleep_duration"}.issubset(data.columns):
        data = data.sort_values(["user_id", "date"])
        grouped = data.groupby("user_id", sort=False)["sleep_duration"]
        data["sleep_7d_avg"] = grouped.transform(lambda x: x.rolling(7, min_periods=1).mean())
        baselines = data.groupby("user_id")["sleep_duration"].transform("median")
        data["sleep_baseline_deviation"] = data["sleep_duration"] - baselines
        if "bedtime" in data:
            minutes = pd.to_datetime(data["bedtime"], format="%H:%M", errors="coerce").dt.hour * 60 + pd.to_datetime(data["bedtime"], format="%H:%M", errors="coerce").dt.minute
            data["bedtime_variability_minutes"] = minutes.groupby(data["user_id"]).transform(lambda x: x.rolling(7, min_periods=2).std())
            weekend = pd.to_datetime(data["date"], errors="coerce").dt.dayofweek >= 5
            if "wake_time" in data:
                wake_dt = pd.to_datetime(data["wake_time"], format="%H:%M", errors="coerce")
                wake_minutes = wake_dt.dt.hour * 60 + wake_dt.dt.minute
                midpoint = (minutes + ((wake_minutes - minutes) % 1440) / 2) % 1440
            else:
                midpoint = minutes
            wk = midpoint[~weekend].groupby(data.loc[~weekend, "user_id"]).mean()
            we = midpoint[weekend].groupby(data.loc[weekend, "user_id"]).mean()
            data["social_jet_lag_minutes"] = data["user_id"].map((wk - we).abs())
    return data
