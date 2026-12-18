from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def find_repo_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "data" / "raw").exists():
            return p
    return start.parents[2]


ROOT = find_repo_root(Path(__file__).resolve())
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
FIG_DIR = DOCS / "figures" / "track01"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_split():
    clean = pd.read_csv(PROCESSED / "hr_clean.csv")
    train = pd.read_csv(PROCESSED / "train.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    meta = json.loads(
        (PROCESSED / "split_metadata.json").read_text(encoding="utf-8")
    )
    for df in (clean, train, test):
        for c in (
            "DOB",
            "DateofHire",
            "DateofTermination",
            "LastPerformanceReview_Date",
        ):
            if c in df.columns:
                df[c] = pd.to_datetime(df[c], errors="coerce")
    return clean, train, test, meta


def save_fig(name: str) -> None:
    path = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_split_timeline(clean: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame, meta: dict):
    all_df = pd.concat(
        [train.assign(split="train"), test.assign(split="test")],
        ignore_index=True,
    )
    all_df["quarter"] = all_df["DateofHire"].dt.to_period("Q").dt.to_timestamp()
    ts = (
        all_df.groupby(["quarter", "split"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )
    ax = ts.plot(kind="bar", stacked=True, figsize=(12, 5))
    cutoff = pd.to_datetime(meta["cutoff_date"])
    ax.axvline(
        x=ts.index.get_loc(cutoff.to_period("Q").to_timestamp())
        if cutoff.to_period("Q").to_timestamp() in ts.index
        else len(ts) - 1,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Split cutoff ({meta['cutoff_date']})",
    )
    ax.set_title("Hires per quarter: chronological train vs test split")
    ax.set_xlabel("Hire quarter")
    ax.set_ylabel("Number of hires")
    ax.tick_params(axis="x", rotation=90)
    ax.legend()
    save_fig("01_split_timeline.png")


def plot_target_by_year(train: pd.DataFrame, test: pd.DataFrame):
    all_df = pd.concat(
        [train.assign(split="train"), test.assign(split="test")],
        ignore_index=True,
    )
    all_df["hire_year"] = all_df["DateofHire"].dt.year
    grp = (
        all_df.groupby(["hire_year", "split"])
        .agg(n=("Termd", "size"), term_rate=("Termd", "mean"))
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=grp, x="hire_year", y="n", hue="split", ax=axes[0])
    axes[0].set_title("Hires per year by split")
    axes[0].tick_params(axis="x", rotation=45)

    sns.lineplot(
        data=grp,
        x="hire_year",
        y="term_rate",
        hue="split",
        marker="o",
        ax=axes[1],
    )
    axes[1].set_title("Termination rate by hire year")
    axes[1].set_ylabel("Termination rate (Termd mean)")
    axes[1].set_ylim(0, 1)
    save_fig("02_target_by_year.png")


def plot_categorical_term_rate(train: pd.DataFrame, col: str, top_n: int, filename: str):
    if col not in train.columns:
        return
    g = (
        train.groupby(col)
        .agg(n=("Termd", "size"), term_rate=("Termd", "mean"))
        .sort_values("n", ascending=False)
        .head(top_n)
        .reset_index()
    )
    fig, ax1 = plt.subplots(figsize=(11, 5))
    sns.barplot(data=g, x=col, y="n", color="#4C72B0", ax=ax1)
    ax1.set_ylabel("Employees in train")
    ax1.set_title(f"{col}: train volume and termination rate")
    ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx()
    ax2.plot(g[col], g["term_rate"], color="darkred", marker="o")
    ax2.set_ylabel("Termination rate")
    ax2.set_ylim(0, 1)
    save_fig(filename)


def plot_department(train: pd.DataFrame):
    if "Department" not in train.columns:
        return
    g = (
        train.groupby("Department")
        .agg(
            n=("Termd", "size"),
            term_rate=("Termd", "mean"),
            mean_salary=("Salary", "mean"),
        )
        .sort_values("n", ascending=False)
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=g, y="Department", x="term_rate", ax=axes[0], color="#C44E52")
    axes[0].set_title("Termination rate by department (train)")
    axes[0].set_xlim(0, 1)

    sns.barplot(data=g, y="Department", x="mean_salary", ax=axes[1], color="#55A868")
    axes[1].set_title("Mean salary by department (train)")
    save_fig("04_department_salary_term.png")


def plot_numeric_distributions(train: pd.DataFrame):
    cols = [
        c
        for c in [
            "Salary",
            "EngagementSurvey",
            "EmpSatisfaction",
            "Absences",
            "DaysLateLast30",
            "SpecialProjectsCount",
        ]
        if c in train.columns
    ]
    n = len(cols)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 2, figsize=(12, 3.2 * n))
    axes = np.atleast_2d(axes)
    for i, c in enumerate(cols):
        sns.histplot(train[c].dropna(), kde=True, ax=axes[i, 0], color="#4C72B0")
        axes[i, 0].set_title(f"{c} distribution (train)")
        sns.boxplot(x=train[c], ax=axes[i, 1], color="#55A868")
        axes[i, 1].set_title(f"{c} boxplot (train)")
    save_fig("05_numeric_distributions.png")


def plot_correlation_train(train: pd.DataFrame):
    candidates = [
        "Termd",
        "Salary",
        "EngagementSurvey",
        "EmpSatisfaction",
        "Absences",
        "DaysLateLast30",
        "SpecialProjectsCount",
        "PerfScoreID",
        "EmpStatusID",
        "FromDiversityJobFairID",
    ]
    cols = [c for c in candidates if c in train.columns]
    corr = train[cols].corr(numeric_only=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation heatmap (train only)")
    save_fig("06_correlation_heatmap_train.png")


def plot_termination_tenure(train: pd.DataFrame):
    if not {"DateofTermination", "DateofHire"}.issubset(train.columns):
        return
    term = train[train["Termd"] == 1].copy()
    term["tenure_years"] = (
        (term["DateofTermination"] - term["DateofHire"]).dt.days / 365.25
    )
    valid = term["tenure_years"].dropna()
    if valid.empty:
        return
    plt.figure(figsize=(8, 5))
    sns.histplot(valid, bins=20, kde=True, color="#C44E52")
    plt.title("Tenure at termination (terminated employees in train)")
    plt.xlabel("Tenure (years)")
    save_fig("07_termination_tenure_train.png")


def write_report(clean, train, test, meta):
    lines = [
        "# Track 1 — EDA & Visualization Report",
        "",
        "Generated by `src/track-01/eda_visualization.py`.",
        "",
        "## Dataset and split",
        "",
        f"- Clean rows: **{len(clean)}**",
        f"- Train rows: **{len(train)}** ({meta['train_date_range']['start']} → {meta['train_date_range']['end']})",
        f"- Test rows: **{len(test)}** ({meta['test_date_range']['start']} → {meta['test_date_range']['end']})",
        f"- Split cutoff: **{meta['cutoff_date']}**",
        f"- Hire-date overlap: **{meta['hire_date_overlap']}**",
        f"- EmpID overlap: **{meta['emp_id_overlap']}**",
        "",
        "## Target balance",
        "",
        f"- Train Termd distribution: `{meta['target_distribution']['train']}`",
        f"- Test Termd distribution: `{meta['target_distribution']['test']}`",
        "",
        "**Important:** the test set has very few terminated employees (8/66 ≈ 12%) compared with train (96/245 ≈ 39%). This is expected from chronological splitting and means test classification metrics on `Termd` will be noisy. Do not switch to a random split.",
        "",
        "## Key EDA observations",
        "",
        "- Termination rate changes over hire cohorts; later cohorts (test window) contain mostly still-active employees.",
        "- Recruitment source, department and satisfaction/engagement variables should be compared on the train split only when selecting predictors.",
        "- `DateofTermination`, `TermReason` and `EmploymentStatus` are outcome-related and must not be used as predictors for `Termd`.",
        "- `LastPerformanceReview_Date` relative to hire date is a post-hire timing variable; check availability-at-prediction-time before using it.",
        "",
        "## Figures",
        "",
        "- `docs/figures/track01/01_split_timeline.png`",
        "- `docs/figures/track01/02_target_by_year.png`",
        "- `docs/figures/track01/03_recruitment_source.png`",
        "- `docs/figures/track01/04_department_salary_term.png`",
        "- `docs/figures/track01/05_numeric_distributions.png`",
        "- `docs/figures/track01/06_correlation_heatmap_train.png`",
        "- `docs/figures/track01/07_termination_tenure_train.png`",
    ]
    path = DOCS / "track1_eda_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written: {path}")


def main():
    clean, train, test, meta = load_split()
    plot_split_timeline(clean, train, test, meta)
    plot_target_by_year(train, test)
    plot_categorical_term_rate(train, "RecruitmentSource", 10, "03_recruitment_source.png")
    plot_department(train)
    plot_numeric_distributions(train)
    plot_correlation_train(train)
    plot_termination_tenure(train)
    write_report(clean, train, test, meta)


if __name__ == "__main__":
    main()