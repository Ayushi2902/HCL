"""CLI entry point for the sleep analysis pipeline."""
import argparse
import json
import logging
from pathlib import Path
import joblib
import pandas as pd
from src.config import load_config
from src.data_loader import load_data
from src.preprocessing import prepare_data, build_preprocessor
from src.feature_engineering import engineer_features
from src.anomaly_rules import apply_rules, statistical_scores
from src.anomaly_models import detect_anomalies
from src.eda import summarize
from src.evaluation import evaluate_synthetic, save_comparison
from src.visualization import save_eda_figures


def run(data_path: str | None, synthetic: bool, config_path: str = "config.yaml") -> pd.DataFrame:
    """Run ingestion, analysis, evaluation, and report persistence."""
    config = load_config(config_path)
    raw = load_data(data_path or config.get("data", {}).get("path"), synthetic, config.get("data", {}).get("synthetic", {}))
    cap = config.get("preprocessing", {}).get("cap_outliers", True) and not synthetic
    data = engineer_features(prepare_data(raw, cap))
    data = apply_rules(data, config.get("anomaly", {})); data = statistical_scores(data)
    modeled, models = detect_anomalies(data, config.get("anomaly", {}).get("contamination", .08), config.get("anomaly", {}).get("random_state", 42))
    model_cols = [c for c in modeled if c.endswith("_score") and c.removesuffix("_score") in ("isolation_forest", "local_outlier_factor", "one_class_svm", "dbscan")]
    modeled["ensemble_score"] = ((modeled[model_cols].mean(axis=1) + modeled["rule_score"] + modeled["stat_anomaly"].astype(float) * 100) / 3).round(1)
    modeled["ensemble_anomaly"] = modeled["ensemble_score"] >= 50
    flagged = modeled["ensemble_anomaly"] & (modeled["anomaly_reason"] == "No configured rule exceeded")
    modeled.loc[flagged, "anomaly_reason"] = "Flagged by statistical or unsupervised anomaly methods"
    modeled["severity"] = pd.cut(modeled["ensemble_score"], [-1, 0, 30, 60, 100], labels=["Normal", "Mild", "Moderate", "Severe"]).astype(str)
    paths = config.get("paths", {}); processed = Path(paths.get("processed", "data/processed")); processed.mkdir(parents=True, exist_ok=True)
    modeled.to_csv(processed / "sleep_analysis.csv", index=False)
    reports = Path(paths.get("reports", "reports")); reports.mkdir(parents=True, exist_ok=True)
    summary = summarize(data); summary["synthetic_metrics"] = evaluate_synthetic(modeled) if synthetic else {}
    (reports / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    save_comparison(modeled, reports / "model_comparison.csv")
    save_eda_figures(data, paths.get("figures", "reports/figures"))
    model_dir = Path(paths.get("models", "models")); model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, model_dir / "anomaly_models.joblib")
    numeric = data.select_dtypes(include="number")
    if not numeric.empty: joblib.dump(build_preprocessor(numeric), model_dir / "preprocessor_template.joblib")
    logging.info("Analysis complete. Results: %s; flagged: %.1f%%", processed / "sleep_analysis.csv", 100 * modeled["ensemble_anomaly"].mean())
    return modeled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Input Kaggle-compatible CSV")
    parser.add_argument("--mode", choices=["full"], default="full")
    parser.add_argument("--synthetic", action="store_true", help="Generate labeled sample time-series data")
    parser.add_argument("--config", default="config.yaml", help="YAML configuration path")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    use_synthetic = args.synthetic or (args.data is None and config.get("data", {}).get("source") == "synthetic")
    run(args.data, use_synthetic, args.config)


if __name__ == "__main__": main()
