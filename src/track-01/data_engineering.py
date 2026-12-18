from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

def _find_repo_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "data" / "raw").exists():
            return p
    return start.parents[2]


ROOT = _find_repo_root(Path(__file__).resolve())
RAW_PATH = ROOT / "data" / "raw" / "HRDataset_v14.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
DOCS_DIR = ROOT / "docs"

CLEAN_PATH = PROCESSED_DIR / "hr_clean.csv"
TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"
SPLIT_META_PATH = PROCESSED_DIR / "split_metadata.json"

DATE_FORMATS = {
    "DOB": "%m/%d/%y",
    "DateofHire": "%m/%d/%Y",
    "DateofTermination": "%m/%d/%Y",
    "LastPerformanceReview_Date": "%m/%d/%Y",
}

TEXT_COLUMNS_TO_COLLAPSE = [
    "Employee_Name",
    "Position",
    "State",
    "Sex",
    "MaritalDesc",
    "CitizenDesc",
    "HispanicLatino",
    "RaceDesc",
    "TermReason",
    "EmploymentStatus",
    "Department",
    "ManagerName",
    "RecruitmentSource",
    "PerformanceScore",
]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"Zip": "string"}, low_memory=False)


def parse_date_column(series: pd.Series, fmt: str) -> pd.Series:
    parsed = pd.to_datetime(series, format=fmt, errors="coerce")
    mask = series.notna() & parsed.isna()
    if mask.any():
        parsed.loc[mask] = pd.to_datetime(series[mask], errors="coerce")
    return parsed


def md_table(headers: list[str], rows: list[tuple]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def audit_raw_data() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw()

    missing = df.isna().sum().sort_values(ascending=False)
    missing_nonzero = missing[missing > 0]

    duplicate_rows = int(df.duplicated().sum())
    duplicate_emp_ids = (
        int(df["EmpID"].duplicated().sum()) if "EmpID" in df.columns else 0
    )
    constant_cols = [
        c for c in df.columns if df[c].nunique(dropna=False) <= 1
    ]

    date_ranges = {}
    for col, fmt in DATE_FORMATS.items():
        if col not in df.columns:
            continue
        parsed = parse_date_column(df[col], fmt)
        non_null = int(df[col].notna().sum())
        valid = int(parsed.notna().sum())
        date_ranges[col] = {
            "min": parsed.min().date().isoformat() if valid else None,
            "max": parsed.max().date().isoformat() if valid else None,
            "non_null": non_null,
            "valid": valid,
            "invalid_or_unparseable": non_null - valid,
        }

    date_order_violations = 0
    if {"DateofHire", "DateofTermination"}.issubset(df.columns):
        hire = parse_date_column(df["DateofHire"], DATE_FORMATS["DateofHire"])
        term = parse_date_column(
            df["DateofTermination"], DATE_FORMATS["DateofTermination"]
        )
        date_order_violations = int(
            (term.notna() & hire.notna() & (term < hire)).sum()
        )

    salary_nonpositive = 0
    if "Salary" in df.columns:
        salary = pd.to_numeric(df["Salary"], errors="coerce")
        salary_nonpositive = int((salary <= 0).sum())

    department_whitespace = 0
    if "Department" in df.columns:
        dept = df["Department"].astype("string")
        department_whitespace = int((dept != dept.str.strip()).sum())

    term_reason_sentinel = 0
    if "TermReason" in df.columns:
        term_reason_sentinel = int(
            (
                df["TermReason"].astype("string").str.strip()
                == "N/A-StillEmployed"
            ).sum()
        )

    termd_counts = {}
    if "Termd" in df.columns:
        termd_counts = {
            str(k): int(v)
            for k, v in df["Termd"].value_counts(dropna=False).items()
        }

    issues = []
    if len(missing_nonzero):
        issues.append(
            f"{len(missing_nonzero)} columns have missing values (see table)."
        )
    if duplicate_rows:
        issues.append(f"{duplicate_rows} fully duplicated rows.")
    if duplicate_emp_ids:
        issues.append(f"{duplicate_emp_ids} duplicate EmpID values.")
    if constant_cols:
        issues.append(
            f"Constant/zero-variance columns: {', '.join(constant_cols)}."
        )
    if any(v["invalid_or_unparseable"] for v in date_ranges.values()):
        issues.append("Some non-blank date values could not be parsed.")
    if date_order_violations:
        issues.append(
            f"{date_order_violations} rows have DateofTermination before DateofHire."
        )
    if salary_nonpositive:
        issues.append(f"{salary_nonpositive} rows have Salary <= 0.")
    if department_whitespace:
        issues.append(
            f"{department_whitespace} Department values have leading/trailing whitespace."
        )
    if term_reason_sentinel:
        issues.append(
            f"{term_reason_sentinel} active employees use TermReason='N/A-StillEmployed'."
        )

    lines = [
        "# Track 1 — Raw Data Audit Report",
        "",
        f"Source file: `{RAW_PATH.relative_to(ROOT)}`",
        "",
        "## 1. Dataset shape",
        "",
        f"- Rows: **{df.shape[0]}**",
        f"- Columns: **{df.shape[1]}**",
        "",
        "## 2. Missing values",
        "",
    ]

    if len(missing_nonzero):
        rows = [
            (c, int(v), f"{v / len(df) * 100:.2f}%")
            for c, v in missing_nonzero.items()
        ]
        lines.append(md_table(["Column", "Missing", "Missing %"], rows))
    else:
        lines.append("No missing values found.")

    lines += ["", "## 3. Data quality checks", ""]
    rows = [
        ("Duplicate full rows", duplicate_rows),
        ("Duplicate EmpID values", duplicate_emp_ids),
        ("Constant / zero-variance columns", len(constant_cols)),
        ("DateofTermination before DateofHire", date_order_violations),
        ("Salary <= 0", salary_nonpositive),
        ("Department values with whitespace", department_whitespace),
        ("TermReason = N/A-StillEmployed", term_reason_sentinel),
    ]
    lines.append(md_table(["Check", "Count"], rows))

    lines += ["", "## 4. Date coverage", ""]
    rows = []
    for col, info in date_ranges.items():
        rows.append(
            (
                col,
                info["min"],
                info["max"],
                info["non_null"],
                info["invalid_or_unparseable"],
            )
        )
    lines.append(
        md_table(
            ["Date column", "Min", "Max", "Non-null", "Invalid / unparseable"],
            rows,
        )
    )

    lines += ["", "## 5. Target availability", ""]
    if termd_counts:
        lines.append(f"`Termd` distribution: `{termd_counts}`")
    else:
        lines.append("`Termd` column not found.")

    lines += ["", "## 6. Issues to handle in cleaning", ""]
    if issues:
        lines += [f"- {x}" for x in issues]
    else:
        lines.append("- No major issues detected by automated checks.")

    lines += [
        "",
        "## 7. Column profile",
        "",
        "Full column profile is saved to `docs/data_audit_column_profile.csv`.",
    ]

    (DOCS_DIR / "data_audit_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    profile = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(t) for t in df.dtypes],
            "non_null": df.notna().sum().values,
            "missing": df.isna().sum().values,
            "missing_pct": (df.isna().mean().values * 100).round(2),
            "unique": df.nunique(dropna=True).values,
        }
    )
    profile.to_csv(DOCS_DIR / "data_audit_column_profile.csv", index=False)

    print(f"Audit written: {DOCS_DIR / 'data_audit_report.md'}")
    print(f"Column profile: {DOCS_DIR / 'data_audit_column_profile.csv'}")


def clean_data() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw()
    logs = []

    def add(step: str, detail: str, count: int) -> None:
        logs.append(
            {
                "step": step,
                "detail": detail,
                "rows_affected": int(count),
            }
        )

    # 1. Trim leading/trailing whitespace in all text columns
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    whitespace_changes = 0
    for c in text_cols:
        before = df[c].astype("string")
        after = before.str.strip()
        whitespace_changes += int(
            (before.fillna("") != after.fillna("")).sum()
        )
        df[c] = after

    if whitespace_changes:
        add(
            "Whitespace",
            "Trimmed leading/trailing whitespace from text columns.",
            whitespace_changes,
        )

    # 2. Collapse repeated internal spaces in selected columns
    for c in TEXT_COLUMNS_TO_COLLAPSE:
        if c not in df.columns:
            continue
        before = df[c].copy()
        df[c] = df[c].str.replace(r"\s+", " ", regex=True)
        changed = int((before.fillna("") != df[c].fillna("")).sum())
        if changed:
            add(
                "Whitespace",
                f"Collapsed repeated internal spaces in {c}.",
                changed,
            )

    # 3. Preserve ZIP leading zeros
    if "Zip" in df.columns:
        before = df["Zip"].astype("string")
        df["Zip"] = before.str.zfill(5)
        changed = int((before.fillna("") != df["Zip"].fillna("")).sum())
        if changed:
            add("Zip", "Left-padded ZIP codes to 5 digits.", changed)

    # 4. Drop duplicate employees
    dup_emp = (
        int(df.duplicated(subset=["EmpID"]).sum())
        if "EmpID" in df.columns
        else 0
    )
    if dup_emp:
        df = df.drop_duplicates(subset=["EmpID"], keep="first").copy()
        add("Duplicates", "Dropped duplicate EmpID rows, keeping first.", dup_emp)

    dup_full = int(df.duplicated().sum())
    if dup_full:
        df = df.drop_duplicates().copy()
        add("Duplicates", "Dropped fully duplicated rows.", dup_full)

    # 5. Parse dates
    for col, fmt in DATE_FORMATS.items():
        if col in df.columns:
            df[col] = parse_date_column(df[col], fmt)

    # 6. Drop rows with invalid hire date
    if "DateofHire" in df.columns:
        invalid_hire = int(df["DateofHire"].isna().sum())
        if invalid_hire:
            df = df[df["DateofHire"].notna()].copy()
            add(
                "DateofHire",
                "Dropped rows with missing/unparseable DateofHire.",
                invalid_hire,
            )

    # 7. Termination date must not be before hire date
    if {"DateofHire", "DateofTermination"}.issubset(df.columns):
        mask = df["DateofTermination"].notna() & (
            df["DateofTermination"] < df["DateofHire"]
        )
        n = int(mask.sum())
        if n:
            df.loc[mask, "DateofTermination"] = pd.NaT
            add(
                "Date consistency",
                "Cleared DateofTermination when it was before DateofHire.",
                n,
            )

    # 8. Termd vs DateofTermination consistency
    if {"Termd", "DateofTermination"}.issubset(df.columns):
        termd = pd.to_numeric(df["Termd"], errors="coerce")

        mask_active_with_date = (termd == 0) & df[
            "DateofTermination"
        ].notna()
        n_active = int(mask_active_with_date.sum())
        if n_active:
            df.loc[mask_active_with_date, "DateofTermination"] = pd.NaT
            add(
                "Termination consistency",
                "Cleared DateofTermination where Termd=0.",
                n_active,
            )

        mask_termed_without_date = (termd == 1) & df[
            "DateofTermination"
        ].isna()
        add(
            "Termination consistency",
            "Termd=1 but DateofTermination missing; kept and not imputed.",
            int(mask_termed_without_date.sum()),
        )

    # 9. Normalize sentinel term reason
    if "TermReason" in df.columns:
        mask = df["TermReason"].eq("N/A-StillEmployed")
        n = int(mask.sum())
        if n:
            df.loc[mask, "TermReason"] = "Not Terminated"
            add(
                "Sentinel values",
                "Mapped TermReason 'N/A-StillEmployed' to 'Not Terminated'.",
                n,
            )

    # 10. Salary sanity
    if "Salary" in df.columns:
        salary = pd.to_numeric(df["Salary"], errors="coerce")
        mask = salary <= 0
        n = int(mask.sum())
        if n:
            df.loc[mask, "Salary"] = np.nan
            add("Salary", "Set Salary <= 0 to missing.", n)

    # 11. Record remaining missingness
    missing_after = df.isna().sum()
    missing_after = missing_after[missing_after > 0]
    detail = (
        ", ".join(f"{c}={int(v)}" for c, v in missing_after.items())
        or "none"
    )
    add(
        "Remaining missing values",
        f"Missing after cleaning: {detail}",
        int(missing_after.sum()),
    )

    df.to_csv(CLEAN_PATH, index=False, date_format="%Y-%m-%d")

    log_rows = [
        (x["step"], x["detail"], x["rows_affected"]) for x in logs
    ]
    lines = [
        "# Track 1 — Cleaning Log",
        "",
        f"Output: `{CLEAN_PATH.relative_to(ROOT)}`",
        "",
        md_table(["Step", "Detail", "Rows affected"], log_rows),
    ]
    (DOCS_DIR / "cleaning_log.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    pd.DataFrame(logs).to_csv(DOCS_DIR / "cleaning_log.csv", index=False)

    print(f"Cleaned data: {CLEAN_PATH}")
    print(f"Cleaning log: {DOCS_DIR / 'cleaning_log.md'}")


def chronological_split(test_size: float = 0.2) -> None:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_PATH)
    df["DateofHire"] = pd.to_datetime(df["DateofHire"], errors="coerce")
    df = df[df["DateofHire"].notna()].copy()
    df = df.sort_values(["DateofHire", "EmpID"]).reset_index(drop=True)

    n = len(df)
    if n < 2:
        raise ValueError("Need at least 2 rows to split.")

    target_test = max(1, int(round(n * test_size)))
    target_train = n - target_test

    counts = df.groupby("DateofHire", dropna=False).size().sort_index()
    cumulative = counts.cumsum()
    crossing = cumulative[cumulative >= target_train]
    cutoff = crossing.index[0] if not crossing.empty else counts.index[-1]

    train = df[df["DateofHire"] < cutoff].copy()
    test = df[df["DateofHire"] >= cutoff].copy()
    method = "chronological date boundary (no hire date shared)"

    if train.empty or test.empty:
        train = df.iloc[:target_train].copy()
        test = df.iloc[target_train:].copy()
        cutoff = train["DateofHire"].max()
        method = "row-count fallback"

    def date_range(frame: pd.DataFrame) -> dict:
        if frame.empty:
            return {"start": None, "end": None}
        return {
            "start": frame["DateofHire"].min().date().isoformat(),
            "end": frame["DateofHire"].max().date().isoformat(),
        }

    def target_distribution(frame: pd.DataFrame) -> dict:
        if "Termd" not in frame.columns:
            return {}
        return {
            str(k): int(v)
            for k, v in frame["Termd"].value_counts(dropna=False).items()
        }

    hire_date_overlap = len(
        set(train["DateofHire"].dt.date).intersection(
            set(test["DateofHire"].dt.date)
        )
    )
    emp_id_overlap = (
        len(set(train["EmpID"]).intersection(set(test["EmpID"])))
        if "EmpID" in df.columns
        else None
    )

    train.to_csv(TRAIN_PATH, index=False, date_format="%Y-%m-%d")
    test.to_csv(TEST_PATH, index=False, date_format="%Y-%m-%d")

    metadata = {
        "split_method": method,
        "time_key": "DateofHire",
        "requested_test_size": test_size,
        "cutoff_date": cutoff.date().isoformat()
        if pd.notna(cutoff)
        else None,
        "n_rows_total": int(n),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "train_date_range": date_range(train),
        "test_date_range": date_range(test),
        "hire_date_overlap": int(hire_date_overlap),
        "emp_id_overlap": int(emp_id_overlap)
        if emp_id_overlap is not None
        else None,
        "target_distribution": {
            "train": target_distribution(train),
            "test": target_distribution(test),
        },
    }

    SPLIT_META_PATH.write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"Train: {TRAIN_PATH}  ({len(train)} rows)")
    print(f"Test:  {TEST_PATH}  ({len(test)} rows)")
    print(f"Metadata: {SPLIT_META_PATH}")
    print(f"Cutoff date: {metadata['cutoff_date']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Track 1: audit, clean, and chronological split."
    )
    parser.add_argument(
        "--stage",
        choices=["audit", "clean", "split", "all"],
        default="all",
        help="Which Track 1 stage to run.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of rows in the chronological test set.",
    )
    args = parser.parse_args()

    if args.stage in {"audit", "all"}:
        audit_raw_data()
    if args.stage in {"clean", "all"}:
        clean_data()
    if args.stage in {"split", "all"}:
        chronological_split(args.test_size)


if __name__ == "__main__":
    main()