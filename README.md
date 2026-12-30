# Recruitment Forecasting Model

An end-to-end data science and predictive analytics solution designed to forecast future hiring demand, estimate role-level time-to-hire, and optimize recruiter capacity and sourcing budgets.

**Project Deadline:** January 1, 2027   
**Dataset:** Human Resources Data Set (`data/raw/HRDataset_v14.csv`)

---

## Project Structure

```text
recruitment-forecasting-model/
├── data/
│   ├── raw/                  # Original unmodified dataset (HRDataset_v14.csv)
│   └── processed/            # Cleaned data, engineered features, and chronological train/test splits
├── notebooks/                # Jupyter notebooks for EDA, forecasting models, and funnel analysis
├── src/                      # Modular Python scripts for preprocessing, modeling, and optimization
├── dashboard/                # Interactive visualization app (Streamlit / Web UI)
├── docs/                     # Feature documentation, data dictionary, and final project report
├── .gitignore
├── requirements.txt          # Python dependencies
└── README.md
```
---

## Track 1 — Data Engineering, Preprocessing & EDA (Completed)

Full details and reproduction steps: [`src/track-01/README.md`](src/track-01/README.md)

**Ready-to-use inputs for downstream tracks:**

- `data/processed/train_features.csv` — 245 rows × 53 columns
- `data/processed/test_features.csv` — 66 rows × 53 columns
- `data/processed/split_metadata.json` — cutoff, date ranges, leakage checks, target balance
- `data/processed/feature_metadata.json` — engineered feature list and leakage warnings

**Rules all tracks must follow:**

- Chronological split by `DateofHire`, cutoff **2014-11-10** — do not switch to a random split.
- No hire-date or `EmpID` overlap between train and test.
- Target `Termd` balance: train ≈ 39.2% terminated, test ≈ 12.1% terminated. Test metrics will be noisy; this is expected from chronological splitting.
- Do **not** use `DateofTermination`, `TermReason`, `EmploymentStatus`, or `Termd` as `Termd` predictors.
- Fit imputation / scaling / encoding on **train only**.
- New time features must be causal — no same-day or future information.

**Track 1 deliverables:**

- Audit: `docs/data_audit_report.md`, `docs/data_audit_column_profile.csv`
- Cleaning: `docs/cleaning_log.md`, `docs/cleaning_log.csv`, `data/processed/hr_clean.csv`
- Split: `data/processed/train.csv`, `data/processed/test.csv`, `data/processed/split_metadata.json`
- EDA: `docs/track1_eda_report.md`, `docs/figures/track01/`
- Features: `data/processed/train_features.csv`, `data/processed/test_features.csv`, `docs/feature_engineering_log.md`

---

## Track 2 — Forecasting Model Development (Completed)

Details: [`src/track-02/README.md`](src/track-02/README.md)

**Member 1 — Statistical time-series (completed):**
naive / seasonal-naive / moving-average baselines, SARIMA(2,0,1)(1,1,1)12, and
Prophet are fitted on monthly hire counts. The chronological train window is
2011-01 → 2014-10 and the test window is 2014-11 → 2018-07.
Report: [`docs/track2_statistical_models.md`](docs/track2_statistical_models.md).
Metrics: [`data/processed/track2_statistical_metrics.csv`](data/processed/track2_statistical_metrics.csv).

**Member 2 — ML models & final forecast (completed):**
Random Forest and XGBoost use causal monthly lag/rolling features and monthly
aggregates from Track 1's `train_features.csv` and `test_features.csv`.
Eligible aggregate features are shifted by one month, while termination,
post-hire, and unrelated employee fields are excluded.

The unified statistical-vs-ML comparison is in
[`data/processed/track2_model_comparison.csv`](data/processed/track2_model_comparison.csv).
SARIMA is selected by the lowest recursive validation RMSE (2.728 hires/month).
The six-month historical forecast for August 2018–January 2019 is in
[`data/processed/track2_future_forecast.csv`](data/processed/track2_future_forecast.csv).
Details: [`docs/track2_ml_models.md`](docs/track2_ml_models.md).

### Track 2 reproduction

```powershell
pip install -r requirements.txt
python src\track-02\statistical_models.py
python src\track-02\ml_forecasting.py
```

---

## Power BI Recruitment Analytics Dashboard

An interactive four-page Power BI dashboard was developed to present
the key findings from the recruitment forecasting project.

### Dashboard Pages

**Page 1 — Overview**
- Employee overview and workforce KPIs.
- Department-wise employee distribution.
- Recruitment source distribution.
- Hiring trends and workforce performance.

**Page 2 — Hiring Forecast**
- Historical monthly hiring trends.
- Statistical and machine learning model comparison.
- Future hiring demand forecast.
- Actual vs predicted hiring analysis.

**Page 3 — Source Analysis**
- Recruitment source performance.
- Employee retention and attrition analysis.
- Recruitment channel effectiveness.
- Source-level recruitment ROI.

**Page 4 — Budget & Capacity**
- Recruitment budget scenarios.
- Expected retained hires.
- Monthly recruiter capacity.
- Recruiter workload and utilization.

### Dashboard File

`dashboard/Recruitment_Analytics_Dashboard.pbix`