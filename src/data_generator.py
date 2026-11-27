"""Reproducible synthetic nightly sleep data with known injected anomalies."""
from __future__ import annotations
import numpy as np
import pandas as pd


def generate_sleep_data(users: int = 30, nights_per_user: int = 60,
                        start_date: str = "2024-01-01", anomaly_rate: float = .08,
                        random_state: int = 42) -> pd.DataFrame:
    """Generate nightly observations, with anomaly_label marking injected nights."""
    if users < 1 or nights_per_user < 1 or not 0 <= anomaly_rate <= 1:
        raise ValueError("users and nights_per_user must be positive; anomaly_rate must be in [0, 1]")
    rng = np.random.default_rng(random_state)
    records = []
    dates = pd.date_range(start_date, periods=nights_per_user)
    for user in range(users):
        usual_bed = rng.normal(22.7, .45)
        for day, date in enumerate(dates):
            anomaly = bool(rng.random() < anomaly_rate)
            bedtime_hour = (usual_bed + .18 * np.sin(day / 5) + rng.normal(0, .22)) % 24
            duration = float(np.clip(rng.normal(7.35, .55), 5.8, 9.2))
            efficiency = float(np.clip(rng.normal(91, 4), 76, 99))
            latency = int(np.clip(rng.normal(14, 8), 2, 40))
            if anomaly:
                kind = int(rng.integers(4))
                if kind == 0:
                    duration = float(rng.uniform(3.5, 5.8))
                elif kind == 1:
                    duration = float(rng.uniform(9.5, 11))
                elif kind == 2:
                    efficiency = float(rng.uniform(65, 82))
                else:
                    latency = int(rng.integers(40, 90))
            bedtime = int(bedtime_hour * 60) % 1440
            wake = (bedtime + int(duration * 60)) % 1440
            light = float(np.clip(rng.normal(51, 6), 30, 70))
            deep = float(np.clip(rng.normal(21, 4), 10, 35))
            rem = 100 - light - deep
            records.append({
                "user_id": f"user_{user + 1:03d}", "date": date,
                "bedtime": f"{bedtime // 60:02d}:{bedtime % 60:02d}",
                "wake_time": f"{wake // 60:02d}:{wake % 60:02d}",
                "sleep_duration": round(duration, 2), "sleep_efficiency": round(efficiency, 1),
                "awakenings": int(max(0, rng.poisson(1.2) + (2 if anomaly and kind == 2 else 0))),
                "rem_percent": round(rem, 1), "deep_percent": round(deep, 1),
                "light_percent": round(light, 1), "heart_rate": int(rng.normal(62 + (5 if anomaly else 0), 5)),
                "sleep_onset_latency": latency, "anomaly_label": int(anomaly),
                "age": int(rng.integers(20, 66)), "stress_level": int(rng.integers(1, 9)),
                "physical_activity_level": int(rng.integers(20, 80)),
            })
    return pd.DataFrame.from_records(records)
