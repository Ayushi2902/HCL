"""Configurable, explainable nightly anomaly rules."""
import numpy as np
import pandas as pd


DEFAULT_THRESHOLDS = {"duration_min_hours": 6., "duration_max_hours": 9., "efficiency_min": 85.,
                      "bedtime_variability_max_minutes": 90., "latency_max_minutes": 30.,
                      "heart_rate_min": 40., "heart_rate_max": 100.}


def apply_rules(frame: pd.DataFrame, thresholds: dict | None = None) -> pd.DataFrame:
    """Return rowwise rule flags, reasons, and severity; absent fields are ignored."""
    limits = DEFAULT_THRESHOLDS | (thresholds or {})
    result = frame.copy()
    reasons, scores = [], []
    for _, row in result.iterrows():
        flags = []
        checks = [("sleep_duration", row.get("sleep_duration"), limits["duration_min_hours"], limits["duration_max_hours"], "duration")]
        for col, value, lo, hi, label in checks:
            if pd.notna(value) and value < lo: flags.append(f"Sleep duration {value:.1f} h, below {lo:g} h threshold")
            elif pd.notna(value) and value > hi: flags.append(f"Sleep duration {value:.1f} h, above {hi:g} h threshold")
        for col, key, condition, msg in [
            ("sleep_efficiency", "efficiency_min", lambda x,t:x<t, "Sleep efficiency {v:.0f}%, below {t:g}% threshold"),
            ("bedtime_variability_minutes", "bedtime_variability_max_minutes", lambda x,t:x>t, "Bedtime variability {v:.0f} min, above {t:g} min threshold"),
            ("sleep_onset_latency", "latency_max_minutes", lambda x,t:x>t, "Sleep onset latency {v:.0f} min, above {t:g} min threshold")]:
            value = row.get(col)
            if pd.notna(value) and condition(value, limits[key]): flags.append(msg.format(v=value,t=limits[key]))
        value = row.get("heart_rate")
        if pd.notna(value) and not limits["heart_rate_min"] <= value <= limits["heart_rate_max"]:
            flags.append(f"Heart rate {value:.0f} bpm, outside {limits['heart_rate_min']:g}–{limits['heart_rate_max']:g} bpm reference range")
        reasons.append("; ".join(flags) if flags else "No configured rule exceeded")
        scores.append(min(100, len(flags) * 30))
    result["rule_anomaly"] = [bool(s) for s in scores]
    result["rule_score"] = scores
    result["anomaly_reason"] = reasons
    result["severity"] = ["Normal" if s == 0 else "Mild" if s <= 30 else "Moderate" if s <= 60 else "Severe" for s in scores]
    return result


def statistical_scores(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Combine robust IQR and z-score outlier flags for numeric available columns."""
    cols = columns or [c for c in ["sleep_duration", "sleep_efficiency", "heart_rate", "awakenings"] if c in frame]
    flagged = pd.Series(False, index=frame.index)
    for col in cols:
        x = pd.to_numeric(frame[col], errors="coerce")
        std = x.std()
        z = ((x - x.mean()).abs() / std) if std and np.isfinite(std) else pd.Series(0, index=x.index)
        q1, q3 = x.quantile([.25, .75]); iqr = q3 - q1
        iqr_flag = ((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)) if iqr > 0 else pd.Series(False, index=x.index)
        flagged |= (z > 3) | iqr_flag
    result = frame.copy(); result["stat_anomaly"] = flagged
    return result
