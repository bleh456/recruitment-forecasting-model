# Track 1 — Time-Based Feature Engineering Log

- Train output: `data\processed\train_features.csv` (245 rows)
- Test output: `data\processed\test_features.csv` (66 rows)
- Metadata: `data\processed\feature_metadata.json`

## Engineered features

- `hires_prior_30d`
- `hires_prior_90d`
- `hires_prior_365d`
- `cumulative_prior_hires`
- `days_since_prev_hire`
- `hire_year`
- `hire_month`
- `hire_quarter`
- `hire_dayofweek`
- `hire_is_weekend`
- `hire_month_sin`
- `hire_month_cos`
- `hire_quarter_sin`
- `hire_quarter_cos`
- `age_at_hire_years`
- `days_hire_to_review`
- `review_date_missing`

## Leakage warnings

- Do **not** use `DateofTermination`, `TermReason`, `EmploymentStatus`, or `Termd` as predictors when modeling `Termd`.
- `days_hire_to_review` / `LastPerformanceReview_Date` are post-hire timing variables; confirm they are available at prediction time before using them.
- Volume features are causal: strictly prior hire dates only, no same-day or future hires.