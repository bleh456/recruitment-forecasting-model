from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def find_repo_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "data" / "raw").exists():
            return p
    return start.parents[2]


ROOT = find_repo_root(Path(__file__).resolve())
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "docs"

TRAIN_PATH = PROCESSED / "train.csv"
TEST_PATH = PROCESSED / "test.csv"
TRAIN_FEAT = PROCESSED / "train_features.csv"
TEST_FEAT = PROCESSED / "test_features.csv"
META_PATH = PROCESSED / "feature_metadata.json"
LOG_PATH = DOCS / "feature_engineering_log.md"


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    for c in (
        "DOB",
        "DateofHire",
        "DateofTermination",
        "LastPerformanceReview_Date",
    ):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def build_volume_features(all_df: pd.DataFrame) -> pd.DataFrame:
    """
    Causal hiring-volume features based strictly on hire dates BEFORE t.
    Same-day hires are excluded from 'prior' counts to avoid same-day leakage.
    """
    work = all_df.copy()
    work["DateofHire"] = pd.to_datetime(work["DateofHire"], errors="coerce")
    work = work[work["DateofHire"].notna()].copy()

    min_d = work["DateofHire"].min()
    max_d = work["DateofHire"].max()
    full_range = pd.date_range(min_d, max_d, freq="D")
    daily = work.groupby("DateofHire").size().reindex(full_range, fill_value=0)

    # shift(1) ensures the window ends strictly before the current day
    prior_30 = daily.rolling("30D").sum().shift(1).fillna(0)
    prior_90 = daily.rolling("90D").sum().shift(1).fillna(0)
    prior_365 = daily.rolling("365D").sum().shift(1).fillna(0)
    cumulative_prior = daily.cumsum().shift(1).fillna(0)

    unique_dates = np.sort(work["DateofHire"].unique())
    prev_map = {}
    days_since_map = {}
    for i, d in enumerate(unique_dates):
        if i == 0:
            prev_map[d] = np.nan
            days_since_map[d] = np.nan
        else:
            prev = unique_dates[i - 1]
            prev_map[d] = prev
            days_since_map[d] = (pd.Timestamp(d) - pd.Timestamp(prev)).days

    work["hires_prior_30d"] = work["DateofHire"].map(prior_30).astype(float)
    work["hires_prior_90d"] = work["DateofHire"].map(prior_90).astype(float)
    work["hires_prior_365d"] = work["DateofHire"].map(prior_365).astype(float)
    work["cumulative_prior_hires"] = work["DateofHire"].map(cumulative_prior).astype(float)
    work["days_since_prev_hire"] = work["DateofHire"].map(days_since_map).astype(float)
    return work


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    hire = pd.to_datetime(out["DateofHire"], errors="coerce")

    out["hire_year"] = hire.dt.year
    out["hire_month"] = hire.dt.month
    out["hire_quarter"] = hire.dt.quarter
    out["hire_dayofweek"] = hire.dt.dayofweek
    out["hire_is_weekend"] = (hire.dt.dayofweek >= 5).astype(int)
    out["hire_month_sin"] = np.sin(2 * np.pi * out["hire_month"] / 12.0)
    out["hire_month_cos"] = np.cos(2 * np.pi * out["hire_month"] / 12.0)
    out["hire_quarter_sin"] = np.sin(2 * np.pi * out["hire_quarter"] / 4.0)
    out["hire_quarter_cos"] = np.cos(2 * np.pi * out["hire_quarter"] / 4.0)

    if "DOB" in out.columns:
        dob = pd.to_datetime(out["DOB"], errors="coerce")
        age = (hire - dob).dt.days / 365.25
        out["age_at_hire_years"] = age.clip(lower=16, upper=80)

    if "LastPerformanceReview_Date" in out.columns:
        review = pd.to_datetime(out["LastPerformanceReview_Date"], errors="coerce")
        out["days_hire_to_review"] = (review - hire).dt.days
        out["review_date_missing"] = review.isna().astype(int)

    return out


def main():
    train = parse_dates(pd.read_csv(TRAIN_PATH))
    test = parse_dates(pd.read_csv(TEST_PATH))
    all_df = pd.concat([train.assign(_split="train"), test.assign(_split="test")], ignore_index=True)

    all_df = build_volume_features(all_df)
    all_df = add_time_features(all_df)

    all_df = all_df.sort_values(["DateofHire", "EmpID"], na_position="last").reset_index(drop=True)

    train_out = all_df[all_df["_split"] == "train"].drop(columns=["_split"]).copy()
    test_out = all_df[all_df["_split"] == "test"].drop(columns=["_split"]).copy()

    for df in (train_out, test_out):
        for c in (
            "DOB",
            "DateofHire",
            "DateofTermination",
            "LastPerformanceReview_Date",
        ):
            if c in df.columns:
                df[c] = df[c].dt.strftime("%Y-%m-%d")

    train_out.to_csv(TRAIN_FEAT, index=False)
    test_out.to_csv(TEST_FEAT, index=False)

    engineered_cols = [
        "hires_prior_30d",
        "hires_prior_90d",
        "hires_prior_365d",
        "cumulative_prior_hires",
        "days_since_prev_hire",
        "hire_year",
        "hire_month",
        "hire_quarter",
        "hire_dayofweek",
        "hire_is_weekend",
        "hire_month_sin",
        "hire_month_cos",
        "hire_quarter_sin",
        "hire_quarter_cos",
        "age_at_hire_years",
        "days_hire_to_review",
        "review_date_missing",
    ]
    engineered_cols = [c for c in engineered_cols if c in train_out.columns]

    metadata = {
        "source_train": str(TRAIN_PATH.relative_to(ROOT)),
        "source_test": str(TEST_PATH.relative_to(ROOT)),
        "output_train": str(TRAIN_FEAT.relative_to(ROOT)),
        "output_test": str(TEST_FEAT.relative_to(ROOT)),
        "n_train": int(len(train_out)),
        "n_test": int(len(test_out)),
        "time_key": "DateofHire",
        "engineered_features": engineered_cols,
        "causal_volume_assumption": (
            "Prior hiring counts use only dates strictly before the current hire date; "
            "same-day hires are excluded. No future dates are used."
        ),
        "leakage_warning_columns": [
            "DateofTermination",
            "TermReason",
            "EmploymentStatus",
            "Termd",
        ],
        "post_hire_timing_warning": [
            "days_hire_to_review",
            "LastPerformanceReview_Date",
        ],
        "notes": [
            "Termd is the target and must not be used as a predictor.",
            "Termination-related columns are outcome leakage for Termd classification.",
            "If forecasting future hiring demand instead of employee turnover, treat target and leakage list accordingly.",
            "Any imputation/scaling/encoding for Track 2 must be fit on train only.",
        ],
    }
    META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    log_lines = [
        "# Track 1 — Time-Based Feature Engineering Log",
        "",
        f"- Train output: `{TRAIN_FEAT.relative_to(ROOT)}` ({len(train_out)} rows)",
        f"- Test output: `{TEST_FEAT.relative_to(ROOT)}` ({len(test_out)} rows)",
        f"- Metadata: `{META_PATH.relative_to(ROOT)}`",
        "",
        "## Engineered features",
        "",
        *[f"- `{c}`" for c in engineered_cols],
        "",
        "## Leakage warnings",
        "",
        "- Do **not** use `DateofTermination`, `TermReason`, `EmploymentStatus`, or `Termd` as predictors when modeling `Termd`.",
        "- `days_hire_to_review` / `LastPerformanceReview_Date` are post-hire timing variables; confirm they are available at prediction time before using them.",
        "- Volume features are causal: strictly prior hire dates only, no same-day or future hires.",
    ]
    LOG_PATH.write_text("\n".join(log_lines), encoding="utf-8")

    print(f"Train features: {TRAIN_FEAT} ({len(train_out)} rows)")
    print(f"Test features:  {TEST_FEAT} ({len(test_out)} rows)")
    print(f"Metadata:       {META_PATH}")
    print(f"Log:            {LOG_PATH}")


if __name__ == "__main__":
    main()