"""CSV and sample-data loading with tolerant schema diagnostics."""
import logging
from pathlib import Path
import pandas as pd
from src.data_generator import generate_sleep_data

LOGGER = logging.getLogger(__name__)
KAGGLE_COLUMNS = ["Person ID", "Gender", "Age", "Occupation", "Sleep Duration",
                  "Quality of Sleep", "Physical Activity Level", "Stress Level",
                  "BMI Category", "Blood Pressure", "Heart Rate", "Daily Steps", "Sleep Disorder"]


def load_data(path: str | Path | None = None, synthetic: bool = False,
              synthetic_options: dict | None = None) -> pd.DataFrame:
    """Load configured CSV or generate sample data; absent optional columns never fail."""
    if synthetic:
        return generate_sleep_data(**(synthetic_options or {}))
    if path is None or not Path(path).exists():
        raise FileNotFoundError(f"Sleep CSV not found: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("Input CSV contains no records")
    missing = [column for column in KAGGLE_COLUMNS if column not in frame.columns]
    LOGGER.info("Loaded %d rows; absent optional Kaggle columns: %s", len(frame), missing)
    LOGGER.info("Missing cells: %d; duplicate rows: %d", int(frame.isna().sum().sum()), int(frame.duplicated().sum()))
    return frame
