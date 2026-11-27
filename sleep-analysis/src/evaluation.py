"""Anomaly model metrics and method comparison reports."""
from pathlib import Path
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.metrics import silhouette_score


def evaluate_synthetic(frame: pd.DataFrame, label: str = "anomaly_label") -> dict:
    """Calculate binary classifier metrics when injected ground-truth labels exist."""
    if label not in frame: return {}
    truth = frame[label].astype(int); prediction = frame.get("ensemble_anomaly", pd.Series(False, index=frame.index)).astype(int)
    score = frame.get("ensemble_score", prediction).astype(float)
    try: auc = float(roc_auc_score(truth, score))
    except ValueError: auc = float("nan")
    try: pr_auc = float(average_precision_score(truth, score))
    except ValueError: pr_auc = float("nan")
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
    return {"precision": float(precision_score(truth, prediction, zero_division=0)),
            "recall": float(recall_score(truth, prediction, zero_division=0)),
            "f1": float(f1_score(truth, prediction, zero_division=0)), "roc_auc": auc,
            "pr_auc": pr_auc, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def method_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize anomaly rates and synthetic metrics per available method."""
    rows = []
    truth = frame["anomaly_label"].astype(int) if "anomaly_label" in frame else None
    for col in [c for c in frame if c.endswith("_anomaly")]:
        pred = frame[col].astype(bool)
        row = {"method": col.removesuffix("_anomaly"), "anomaly_rate": float(pred.mean())}
        if truth is not None:
            row.update(precision=float(precision_score(truth, pred, zero_division=0)),
                       recall=float(recall_score(truth, pred, zero_division=0)),
                       f1=float(f1_score(truth, pred, zero_division=0)))
        rows.append(row)
    return pd.DataFrame(rows)


def save_comparison(frame: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    """Create parent directories and write comparison CSV."""
    table = method_comparison(frame); target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False); return table


def safe_silhouette(features, labels) -> float | None:
    """Silhouette is undefined for fewer than 2 or one cluster; return None then."""
    labels = pd.Series(labels)
    if labels.nunique() < 2 or labels.nunique() >= len(labels): return None
    return float(silhouette_score(features, labels))
