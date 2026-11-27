"""Unsupervised anomaly estimators and optional supervised baseline."""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.model_selection import StratifiedKFold, cross_val_score

LOGGER = logging.getLogger(__name__)
METHODS = ("isolation_forest", "local_outlier_factor", "one_class_svm", "dbscan")


def _matrix(frame: pd.DataFrame) -> np.ndarray:
    cols = [c for c in ["sleep_duration", "sleep_efficiency", "awakenings", "rem_percent", "deep_percent", "heart_rate", "sleep_onset_latency"] if c in frame]
    if not cols: raise ValueError("No supported numeric sleep features available for anomaly models")
    return SimpleImputer(strategy="median").fit_transform(frame[cols].apply(pd.to_numeric, errors="coerce"))


def detect_anomalies(frame: pd.DataFrame, contamination: float = .08, random_state: int = 42) -> tuple[pd.DataFrame, dict]:
    """Fit all requested unsupervised methods; output booleans plus normalized scores."""
    if not 0 < contamination < .5: raise ValueError("contamination must be between 0 and 0.5")
    x = _matrix(frame); scaled = StandardScaler().fit_transform(x); result = frame.copy(); models = {}
    if len(scaled) < 3: raise ValueError("At least 3 rows are needed for unsupervised anomaly detection")
    models["isolation_forest"] = IsolationForest(contamination=contamination, random_state=random_state)
    models["local_outlier_factor"] = LocalOutlierFactor(n_neighbors=max(2, min(20, len(x)-1)), contamination=contamination, novelty=False)
    models["one_class_svm"] = OneClassSVM(nu=contamination, gamma="scale")
    for name, model in models.items():
        pred = model.fit_predict(scaled) if name != "local_outlier_factor" else model.fit_predict(scaled)
        result[f"{name}_anomaly"] = pred == -1
        raw = -model.negative_outlier_factor_ if name == "local_outlier_factor" else -model.score_samples(scaled) if hasattr(model,"score_samples") else -model.decision_function(scaled)
        lo, hi = np.nanmin(raw), np.nanmax(raw)
        result[f"{name}_score"] = (raw - lo) / (hi - lo) * 100 if hi > lo else np.zeros(len(raw))
    # DBSCAN's noise points are anomalies; eps is selected on standardized distances.
    from sklearn.cluster import DBSCAN
    from sklearn.neighbors import NearestNeighbors
    neighbors = NearestNeighbors(n_neighbors=min(5, len(scaled))).fit(scaled)
    distances = neighbors.kneighbors(scaled)[0][:, -1]
    eps = float(np.quantile(distances, max(.5, 1 - contamination)))
    db = DBSCAN(eps=max(eps, .1), min_samples=min(5, len(scaled))).fit(scaled)
    result["dbscan_anomaly"] = db.labels_ == -1
    result["dbscan_score"] = result["dbscan_anomaly"].astype(float) * 100
    score_cols = [f"{m}_score" for m in METHODS]
    result["ensemble_score"] = result[score_cols].mean(axis=1)
    result["ensemble_anomaly"] = result["ensemble_score"] >= 50
    return result, {**models, "dbscan": db}


def supervised_cv(frame: pd.DataFrame, label: str = "sleep_disorder", random_state: int = 42) -> dict[str, float]:
    """Evaluate logistic regression and random forest when a usable label exists."""
    if label not in frame or frame[label].nunique(dropna=True) < 2: return {}
    y = frame[label].dropna().astype(str); xframe = frame.loc[y.index]
    x = _matrix(xframe)
    folds = min(5, int(y.value_counts().min()))
    if folds < 2: return {}
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    results = {}
    for name, model in [("logistic_regression", LogisticRegression(class_weight="balanced", max_iter=1000)),
                        ("random_forest", RandomForestClassifier(class_weight="balanced", n_estimators=150, random_state=random_state))]:
        results[name] = float(cross_val_score(model, x, y, cv=cv, scoring="f1_weighted").mean())
    return results
