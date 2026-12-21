@'
# Track 1 — Data Engineering, Preprocessing & EDA

**Branch:** `feature/eda-preprocessing`  
**Status:** Completed (audit, cleaning, chronological split, EDA, causal time features)

## What was done

1. **Data audit** — profiled `data/raw/HRDataset_v14.csv` (shape, missing values, duplicates, date validity, constant columns, sentinel values).
2. **Cleaning** — trimmed text, collapsed repeated spaces, left-padded ZIP codes, dropped duplicate `EmpID`/full rows, parsed dates with explicit formats, removed invalid `DateofHire` rows, fixed termination-before-hire violations, mapped `TermReason = "N/A-StillEmployed"` to `"Not Terminated"`, set `Salary <= 0` to missing.
3. **Chronological split by `DateofHire`** — 80/20 with no hire date shared between train and test.
4. **EDA & visualization** — split timeline, termination rate by hire year, recruitment source, department salary/termination, numeric distributions, train-only correlation heatmap, tenure at termination.
5. **Causal time-based features** — prior hiring volume (strictly earlier dates), hire calendar features, age at hire, hire-to-review timing.

## Outputs

| File | Purpose |
|---|---|
| `docs/data_audit_report.md` | Raw data audit report |
| `docs/data_audit_column_profile.csv` | Per-column profile |
| `docs/cleaning_log.md` / `.csv` | Cleaning actions and counts |
| `data/processed/hr_clean.csv` | Cleaned dataset (311 rows) |
| `data/processed/train.csv` | Chronological train (245 rows) |
| `data/processed/test.csv` | Chronological test (66 rows) |
| `data/processed/split_metadata.json` | Cutoff, ranges, leakage checks, target balance |
| `docs/track1_eda_report.md` | EDA findings |
| `docs/figures/track01/*.png` | EDA figures |
| `data/processed/train_features.csv` | Train + engineered features (245 x 53) |
| `data/processed/test_features.csv` | Test + engineered features (66 x 53) |
| `data/processed/feature_metadata.json` | Feature list, leakage warnings |
| `docs/feature_engineering_log.md` | Feature engineering log |

## Split details

- Time key: `DateofHire`
- Cutoff date: **2014-11-10**
- Train range: 2006-01-09 → 2014-09-30
- Test range: 2014-11-10 → 2018-07-09
- Hire-date overlap: **0**
- EmpID overlap: **0**
- Target `Termd`: train `{0: 149, 1: 96}` (≈39.2% terminated), test `{0: 58, 1: 8}` (≈12.1% terminated)

**Important:** do **not** switch to a random split. The low termination rate in test is expected from chronological splitting and makes test classification metrics noisy.

## Engineered features (17)

`hires_prior_30d`, `hires_prior_90d`, `hires_prior_365d`, `cumulative_prior_hires`, `days_since_prev_hire`, `hire_year`, `hire_month`, `hire_quarter`, `hire_dayofweek`, `hire_is_weekend`, `hire_month_sin`, `hire_month_cos`, `hire_quarter_sin`, `hire_quarter_cos`, `age_at_hire_years`, `days_hire_to_review`, `review_date_missing`

Volume features use only dates strictly before the current hire date; same-day hires are excluded.

## Leakage rules

- Do **not** use `DateofTermination`, `TermReason`, `EmploymentStatus`, or `Termd` as predictors when modeling `Termd`.
- `days_hire_to_review` / `LastPerformanceReview_Date` are post-hire timing variables — confirm availability at prediction time before using them.
- Fit any imputation, scaling, and encoding on **train only**.
- Any further time features must be causal: no future or same-day information.

## How to run

```powershell
python src\track-01\data_engineering.py --stage all --test-size 0.2
python src\track-01\eda_visualization.py
python src\track-01\time_feature_engineering.py