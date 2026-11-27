# Sleep Pattern Analysis and Abnormality Detection

A Python project for exploring sleep and lifestyle data, detecting unusual records, and reviewing results in an interactive Streamlit dashboard. It supports the Kaggle Sleep Health and Lifestyle CSV format (including partial schemas) and reproducible synthetic nightly time-series data.

> **Health disclaimer:** This project is for educational and analytical purposes only. It is not a medical diagnostic device. An anomaly flag is not a diagnosis; discuss health concerns with a qualified healthcare professional.

## Project report and links

- Full project report: [`PROJECT_REPORT.docx`](PROJECT_REPORT.docx) ([Markdown source](PROJECT_REPORT.md))
- Live dashboard: **Not deployed yet** — ____________________________________________
- Source repository: ______________________________________________________________

## Requirements

- Python 3.10 or newer; 64-bit Python is recommended on Windows.
- Install dependencies from `requirements.txt` inside a virtual environment.

### Windows PowerShell setup

From the `sleep-analysis` project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If Python 3.12 is not installed, use another installed supported version, e.g. `py -3.13 -m venv .venv`.

### macOS/Linux setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the project

### Run the full analysis on synthetic data

```bash
python main.py --synthetic --mode full
```

### Run with a Kaggle CSV

Download the dataset from Kaggle yourself, place it under `data/raw/`, then run:

```bash
python main.py --data data/raw/sleep.csv --mode full
```

### Open the dashboard

From the project directory, with the virtual environment activated:

```bash
python -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit, commonly `http://localhost:8501`. The dashboard has generated sample data enabled by default; use the sidebar to upload a CSV or change the anomaly contamination setting.

### Run tests

```bash
python -m pytest
```

## Analysis workflow

1. Load a CSV dataset or generate synthetic nightly records with known injected anomaly labels.
2. Normalize common column names, parse blood pressure when present, report missingness/duplicates, and optionally cap numeric outliers for real CSV data.
3. Derive available sleep and lifestyle features, including sleep debt, age groups, stress/activity ratio, rolling sleep averages, user baseline deviations, bedtime variability, and social jet lag when the necessary time-series fields exist.
4. Apply configurable rule-based and statistical flags, then compare Isolation Forest, Local Outlier Factor, One-Class SVM, and DBSCAN.
5. Export processed records, summaries, model comparisons, plots, and fitted model artifacts.
6. Explore available records in the Streamlit dashboard.

## Main outputs

- `data/processed/sleep_analysis.csv` — processed records, features, anomaly flags/scores, ensemble score, severity, and explanations.
- `reports/summary.json` — dataset summary and synthetic evaluation metrics when labels are available.
- `reports/model_comparison.csv` — anomaly rates and labeled precision/recall/F1 comparisons.
- `reports/figures/` — generated static exploratory plots.
- `models/` — saved unsupervised estimators and preprocessing template.

Adjust thresholds, synthetic data size, output paths, and contamination in `config.yaml`.

## Project structure

```text
sleep-analysis/
├── app/streamlit_app.py
├── config.yaml
├── data/raw/ and data/processed/
├── main.py
├── models/
├── notebooks/01_eda.ipynb
├── reports/figures/
├── requirements.txt
├── src/                 # reusable data, feature, analysis, model, and plotting code
├── tests/               # pytest coverage
├── PROJECT_REPORT.md
└── README.md
```

## Data handling and limitations

The command-line workflow operates on local files. In a local Streamlit session, uploads are processed by the local app; in a hosted deployment, uploaded CSV content is sent to that hosting server for processing. Avoid uploading identifiable or sensitive health records to a public deployment. The project does not intentionally persist uploaded dashboard files or log row-level personal data.

The Kaggle dataset is generally one record per person, not a nightly time series. Time-series features require repeated dated records and suitable bedtime/wake-time columns. Synthetic results are not clinical evidence; thresholds are broad references, and wearable-derived estimates can be inaccurate. The project does not include deep-learning sequence models, XGBoost/LightGBM, SHAP, or SMOTE. Its supervised cross-validation helper is available only when a usable label exists and is not part of the default anomaly ensemble.

See [`PROJECT_REPORT.md`](PROJECT_REPORT.md) for the formal report, methodology, blank project-information fields, and future work.

The Word report can be regenerated after editing its Markdown source with `python tools/build_report_docx.py`.
