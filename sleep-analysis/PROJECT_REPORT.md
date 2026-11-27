# Sleep Pattern Analysis and Abnormality Detection
## Project Report

### Project information

| Item | Details |
|---|---|
| Project title | Sleep Pattern Analysis and Abnormality Detection |
| Prepared by | ______________________________________________ |
| Student / team ID | ______________________________________________ |
| Institution / organization | ______________________________________________ |
| Course / department | ______________________________________________ |
| Supervisor / instructor | ______________________________________________ |
| Submission date | ______________________________________________ |
| Source repository link | ______________________________________________ |
| **Live dashboard link** | **________________________________________________** |
| Dashboard platform | ______________________________________________ |

> **Health disclaimer:** This project is an educational and analytical tool, not a medical diagnostic device. Detected patterns and flags are not diagnoses. Users should discuss health concerns with a qualified healthcare professional.

## Abstract

This project analyzes sleep and lifestyle data to summarize sleep patterns and identify potentially unusual records. It supports the Kaggle Sleep Health and Lifestyle dataset schema and a reproducible synthetic nightly dataset that includes injected anomaly labels. Its modular Python pipeline performs schema normalization, preprocessing, feature engineering, exploratory analysis, rule-based and statistical checks, and unsupervised anomaly detection. An interactive Streamlit dashboard provides summary indicators, visual comparisons, user filtering, anomaly-method selection, and flagged-record export. The system is designed for exploration and education; it does not provide medical advice or diagnosis.

## 1. Introduction

Sleep duration and quality can vary with individual routines and lifestyle factors. A structured analysis tool can help users and researchers inspect these relationships, compare nights, and identify observations that merit review. This project combines transparent threshold rules with statistical and machine-learning methods so that results can be explored from multiple perspectives.

The project handles two different kinds of input: a cross-sectional health-and-lifestyle CSV and nightly time-series records. Time-dependent features are only calculated when the input contains the required repeated dates and time fields; the system does not fabricate time-series measurements from cross-sectional rows.

## 2. Problem statement

Sleep datasets can have inconsistent column names, incomplete fields, different data types, and varying schemas. A useful analysis workflow should load available fields without crashing, make data-quality issues visible, derive meaningful features where possible, and produce understandable anomaly indicators alongside visual summaries.

## 3. Objectives

1. Load synthetic or CSV sleep data and tolerate absent optional columns.
2. Normalize common dataset labels and parse blood pressure when available.
3. Summarize missingness, duplicates, distributions, and selected statistical associations.
4. Derive sleep and lifestyle features from available fields.
5. Detect potentially unusual records using configurable rules, statistical methods, and unsupervised algorithms.
6. Evaluate detection against known synthetic labels and compare available methods.
7. Present outputs in an interactive Streamlit dashboard and provide exportable records.

## 4. Scope and assumptions

- Python 3.10+ project; 64-bit Python is recommended on Windows.
- Kaggle CSV data is supplied by the user and is not bundled with the project.
- Synthetic data is the no-download example path and includes ground-truth `anomaly_label` values.
- Missing optional columns are skipped by relevant processing and visualization functions.
- The CLI uses local files. A hosted dashboard processes uploaded data on the deployment server; sensitive data should not be uploaded to a public instance.
- Reference thresholds are configurable broad analytical defaults, not clinical standards.

## 5. System architecture and data flow

```text
Synthetic generator / CSV input
            ↓
Data loading and schema diagnostics
            ↓
Normalization, blood-pressure parsing, duplicate handling
            ↓
Feature engineering and exploratory analysis
            ↓
Rule flags + statistical flags + unsupervised ML methods
            ↓
Ensemble score, severity, reasons, and evaluation
            ↓
CSV / JSON / figures / saved models / Streamlit dashboard
```

### Main components

| Component | Responsibility |
|---|---|
| `src/data_loader.py` | CSV loading, synthetic selection, schema diagnostics |
| `src/data_generator.py` | Seeded nightly data and injected anomalies |
| `src/preprocessing.py` | Column normalization, blood pressure parsing, IQR cap, preprocessing pipeline |
| `src/feature_engineering.py` | Sleep debt, age/steps groups, user and time-based features |
| `src/eda.py` and `src/visualization.py` | Summaries, selected statistical tests, static plots |
| `src/anomaly_rules.py` | Configurable rule checks and robust statistical outlier flags |
| `src/anomaly_models.py` | Isolation Forest, LOF, One-Class SVM, DBSCAN, supervised CV helper |
| `src/evaluation.py` | Synthetic metrics and model-comparison tables |
| `main.py` | Full command-line analysis and artifact generation |
| `app/streamlit_app.py` | Interactive dashboard and CSV export |

## 6. Data and preprocessing

### Supported inputs

The primary CSV format is the Kaggle Sleep Health and Lifestyle Dataset, with familiar fields including Person ID, Gender, Age, Occupation, Sleep Duration, Quality of Sleep, Physical Activity Level, Stress Level, BMI Category, Blood Pressure, Heart Rate, Daily Steps, and Sleep Disorder. Columns are optional: processing uses those that are present. The synthetic generator produces per-user nightly records with date, bedtime, wake time, sleep duration, efficiency, awakenings, sleep-stage percentages, heart rate, latency, lifestyle fields, and an injected-anomaly label.

### Processing steps

- Convert column labels to a consistent snake-case form and normalize the BMI label `Normal Weight` to `Normal`.
- Parse blood pressure strings such as `126/83` into systolic and diastolic values.
- Remove exact duplicate records in preparation and log missingness/duplicate counts.
- Offer a scikit-learn `ColumnTransformer` with median numeric imputation/scaling and mode categorical imputation/one-hot encoding.
- Optionally cap numeric outliers using 1.5-IQR fences. The synthetic CLI path skips this step to preserve its injected anomalies for evaluation.

## 7. Feature engineering

Available derived fields include:

- Sleep debt relative to an eight-hour target.
- Sleep efficiency from time asleep and time in bed when both inputs exist and efficiency is not already supplied.
- Age categories, steps bins, and stress-to-activity ratio when source fields exist.
- Per-user rolling seven-record sleep average and deviation from the user's median baseline when user, date, and duration are available.
- Rolling bedtime variability and weekday/weekend sleep midpoint difference when repeated dated bedtime/wake-time observations are present.

## 8. Abnormality detection methodology

### Rule-based checks

The default configuration checks sleep duration below 6 or above 9 hours, sleep efficiency below 85%, bedtime variability above 90 minutes, sleep-onset latency above 30 minutes, and heart rate outside 40–100 bpm. Thresholds are configured in `config.yaml`. Checks are skipped when their required input is missing. Explanations include measured values and thresholds where applicable.

### Statistical checks

Available numeric sleep measures are flagged using absolute z-score greater than 3 and/or values outside 1.5-IQR fences. These population-level methods may be less suitable when the dataset combines distinct user groups; use personalized baselines only when enough repeated observations exist.

### Unsupervised models

The project compares Isolation Forest, Local Outlier Factor, One-Class SVM, and DBSCAN. The CLI computes an ensemble score from averaged model scores, rule score, and statistical flag; a score of at least 50 is flagged by the CLI ensemble. The dashboard exposes method-specific flags for exploration. Scores and DBSCAN noise labels depend on the sample distribution and should not be interpreted as probabilities.

### Supervised helper

When a usable label is available, `supervised_cv()` can evaluate balanced logistic regression and random forest with stratified folds. It is a helper and is not used by the default CLI ensemble. The project does not currently include XGBoost/LightGBM, SMOTE, SHAP explanations, or deep-learning sequence models.

### Severity

The CLI maps the ensemble score into Normal, Mild, Moderate, or Severe categories. These are technical prioritization labels only; they do not express medical severity.

## 9. Evaluation and outputs

When synthetic ground-truth labels exist, the pipeline calculates precision, recall, F1, ROC-AUC, PR-AUC, and confusion-matrix counts for the ensemble. It also writes a method comparison table containing anomaly rates and labeled precision/recall/F1 where applicable. Unlabeled data receives agreement/anomaly-rate summaries rather than invented ground truth.

Generated artifacts:

| Path | Contents |
|---|---|
| `data/processed/sleep_analysis.csv` | Prepared records, engineered features, flags, scores, severity, and reasons |
| `reports/summary.json` | Data summary, missingness, available statistical findings, synthetic metrics |
| `reports/model_comparison.csv` | Comparison of available anomaly flags |
| `reports/figures/` | Correlation and distribution figures when source columns allow |
| `models/anomaly_models.joblib` | Fitted unsupervised estimators |
| `models/preprocessor_template.joblib` | Preprocessing pipeline template |

**Run-specific result notes:**

- Dataset used: _________________________________________________________________
- Number of records/users: ______________________________________________________
- Overall flagged-record rate: __________________________________________________
- Best-performing method (if labeled): ___________________________________________
- Key finding: __________________________________________________________________
- Figure / screenshot references: ________________________________________________

Use the generated files for actual project results; do not copy example metrics from another run because they depend on the data and environment.

## 10. Dashboard and deployment

The Streamlit dashboard is located at `app/streamlit_app.py`. It supports sample data or CSV upload, KPI cards, anomaly-method selection, contamination adjustment, user drill-down, interactive charts, flagged rows, and CSV export.

- Local dashboard URL: ___________________________________________________________
- Hosted live dashboard URL: _____________________________________________________
- Hosting platform: ______________________________________________________________
- Deployment date: _______________________________________________________________

To run locally from the project directory:

```bash
python -m streamlit run app/streamlit_app.py
```

For a hosted deployment, publish the project to a GitHub repository and configure the hosting service to run `app/streamlit_app.py` with `requirements.txt`. Do not upload identifiable health information to a public deployment.

## 11. Installation and execution

Create a virtual environment, install dependencies, and execute the synthetic end-to-end path:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py --synthetic --mode full
python -m pytest
```

For a user-provided CSV:

```bash
python main.py --data data/raw/sleep.csv --mode full
```

Full setup instructions, including the Windows Python launcher commands, are in `README.md`.

## 12. Testing

The pytest suite covers blood-pressure parsing and label normalization, partial-schema preprocessing, rule explanations, statistical edge cases, and synthetic generation/model output. Record the final test run here:

- Test date: __________________________
- Python version: ______________________
- Result: ______________________________
- Notes: _________________________________________________________________________

## 13. Privacy, ethics, and safety

Sleep-related records may be sensitive. The project does not intentionally log row-level personal information or persist dashboard uploads as files. In local use, the Streamlit process runs on the user's machine. In hosted use, uploaded CSV content is transmitted to and processed by the hosting server. Use synthetic or de-identified data for public demonstrations, disclose hosting behavior, and obtain appropriate permission before processing personal data.

The models may produce false positives and false negatives, and input measurements may be inaccurate or incomplete. Results should be interpreted as flags for further review, not treatment guidance or diagnosis.

## 14. Limitations

- The Kaggle dataset is cross-sectional and does not support true nightly pattern analysis by itself.
- Synthetic observations and injected anomalies are illustrative, not representative clinical data.
- Default thresholds are broad configurable references and are not personalized or clinically validated.
- Contamination and unsupervised scores depend on the selected sample and feature distribution.
- The current visualization and statistical analysis are limited to fields available in the input.
- Deep sequence models, wearable APIs, real-time monitoring, external validation, and clinical review are outside the current scope.

## 15. Future work

1. Add consent-based wearable API ingestion and robust timestamp/time-zone handling.
2. Develop personalized baselines after sufficient user history is available.
3. Validate methods and thresholds on representative, appropriately governed datasets.
4. Explore optional sequence autoencoders and supervised methods with reproducible comparisons.
5. Add accessible alerts and audit-friendly explanations without presenting them as diagnoses.
6. Improve deployment controls, authentication, retention settings, and privacy disclosures for hosted use.

## 16. Conclusion

The project provides a reproducible end-to-end foundation for sleep data exploration and abnormality detection, with both explainable rules and unsupervised comparisons. Its modular design supports synthetic demonstrations and partial real-world schemas, while the dashboard makes outputs easier to inspect. It remains an educational analytical system and requires careful validation before any consequential or health-related use.

### Sign-off (optional)

- Prepared by: ____________________________________ Date: _______________________
- Reviewed by: ____________________________________ Date: _______________________
