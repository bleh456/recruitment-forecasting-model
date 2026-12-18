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