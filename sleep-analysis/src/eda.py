"""Exploratory summaries and available statistical association tests."""
import logging
import pandas as pd
from scipy.stats import pearsonr, spearmanr, ttest_ind

LOGGER = logging.getLogger(__name__)


def summarize(frame: pd.DataFrame) -> dict:
    """Return data health and sleep summary; tests are added only when fields exist."""
    report = {"rows": len(frame), "duplicates": int(frame.duplicated().sum()),
              "missing": frame.isna().sum().to_dict(), "statistics": {}}
    if "sleep_duration" in frame:
        report["mean_sleep_duration"] = float(frame["sleep_duration"].mean())
    if "quality_of_sleep" in frame:
        report["mean_quality"] = float(frame["quality_of_sleep"].mean())
    if {"stress_level", "quality_of_sleep"}.issubset(frame.columns):
        pairs = frame[["stress_level", "quality_of_sleep"]].dropna()
        if len(pairs) >= 3:
            r, p = spearmanr(pairs.iloc[:, 0], pairs.iloc[:, 1]); report["statistics"]["stress_quality_spearman"] = {"correlation": float(r), "p_value": float(p)}
    if {"sleep_duration", "gender"}.issubset(frame.columns):
        groups = [g["sleep_duration"].dropna() for _, g in frame.groupby("gender")]
        if len(groups) == 2 and all(len(x) > 1 for x in groups):
            stat, p = ttest_ind(*groups, equal_var=False); report["statistics"]["duration_gender_ttest"] = {"statistic": float(stat), "p_value": float(p)}
    LOGGER.info("EDA summary: %s", report)
    return report
