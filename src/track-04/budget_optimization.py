from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


DEFAULT_BASE_CPH: dict[str, float] = {
    "Employee Referral": 1500.0,
    "Website": 2200.0,
    "On-line Web application": 2400.0,
    "LinkedIn": 4200.0,
    "Indeed": 3500.0,
    "Google Search": 3200.0,
    "CareerBuilder": 3600.0,
    "Diversity Job Fair": 4800.0,
    "Other": 4000.0,
}

SCENARIO_CONFIG: dict[str, dict[str, float | str]] = {
    "baseline": {
        "label": "Baseline",
        "demand_multiplier": 1.00,
        "retention_weight": 0.65,
        "min_channel_share": 0.03,
        "max_channel_share": 0.40,
        "budget_cap_multiplier": 1.00,
    },
    "low_budget": {
        "label": "Low Budget",
        "demand_multiplier": 0.85,
        "retention_weight": 0.85,
        "min_channel_share": 0.00,
        "max_channel_share": 0.55,
        "budget_cap_multiplier": 0.80,
    },
    "high_growth": {
        "label": "High Growth",
        "demand_multiplier": 1.40,
        "retention_weight": 0.55,
        "min_channel_share": 0.04,
        "max_channel_share": 0.35,
        "budget_cap_multiplier": 1.35,
    },
}


def resolve_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here.parents[2], Path.cwd()]:
        if (candidate / "data" / "processed").exists():
            return candidate
    return Path.cwd()


def load_capacity_context(processed_dir: Path) -> dict:
    cap_path = processed_dir / "track4_capacity_plan.csv"
    context = {
        "total_hires": 2.6,
        "forecast_model": "handover_fallback",
        "department_demand": {},
        "total_recruiter_hours": 0.0,
        "overdue_roles": 0,
        "avg_delay_days": 0.0,
    }
    if cap_path.exists():
        cap_df = pd.read_csv(cap_path)
        hire_col = next(
            (c for c in ["forecast_hires", "expected_hires", "hires"] if c in cap_df.columns),
            None,
        )
        if hire_col is not None:
            context["total_hires"] = float(pd.to_numeric(cap_df[hire_col], errors="coerce").fillna(0.0).sum())
            if "forecast_model" in cap_df.columns and not cap_df["forecast_model"].dropna().empty:
                context["forecast_model"] = str(cap_df["forecast_model"].dropna().iloc[0])
            if "Department" in cap_df.columns:
                grouped = cap_df.groupby("Department", dropna=False)[hire_col].sum()
                context["department_demand"] = {str(k): round(float(v), 3) for k, v in grouped.items()}
        if "recruiter_hours" in cap_df.columns:
            context["total_recruiter_hours"] = round(
                float(pd.to_numeric(cap_df["recruiter_hours"], errors="coerce").fillna(0.0).sum()), 2
            )
        if "start_overdue" in cap_df.columns:
            context["overdue_roles"] = int(cap_df["start_overdue"].astype(bool).sum())
        if "delay_days" in cap_df.columns:
            context["avg_delay_days"] = round(
                float(pd.to_numeric(cap_df["delay_days"], errors="coerce").fillna(0.0).mean()), 2
            )
        return context

    fc_path = processed_dir / "track2_future_forecast.csv"
    if fc_path.exists():
        fc_df = pd.read_csv(fc_path)
        col = "selected_forecast" if "selected_forecast" in fc_df.columns else fc_df.columns[-1]
        context["total_hires"] = float(pd.to_numeric(fc_df[col], errors="coerce").fillna(0.0).sum())
        context["forecast_model"] = "fallback_forecast"
    return context


def load_cost_overrides(cost_config_path: Path | None) -> dict[str, float]:
    cph = DEFAULT_BASE_CPH.copy()
    if cost_config_path and cost_config_path.exists():
        custom = json.loads(cost_config_path.read_text(encoding="utf-8"))
        for k, v in custom.items():
            cph[str(k).strip()] = float(v)
    return cph


def build_source_roi(
    source_df: pd.DataFrame,
    base_cph_map: dict[str, float],
    value_factor: float = 0.08,
) -> pd.DataFrame:
    df = source_df.copy()
    df["RecruitmentSource"] = df["RecruitmentSource"].astype(str).str.strip()
    df["hires"] = pd.to_numeric(df["hires"], errors="coerce").fillna(0.0)
    df["termination_share"] = pd.to_numeric(df["termination_share"], errors="coerce").fillna(0.5).clip(0.0, 1.0)
    df["retention_rate"] = (1.0 - df["termination_share"]).clip(0.05, 1.0)
    df["mean_salary"] = pd.to_numeric(df["mean_salary"], errors="coerce").fillna(65000.0)

    df["assumed_base_cph"] = df["RecruitmentSource"].map(base_cph_map).fillna(3800.0)
    salary_index = (df["mean_salary"] / df["mean_salary"].median()).clip(0.75, 1.35)
    df["effective_cph"] = (df["assumed_base_cph"] * (0.85 + 0.15 * salary_index)).round(2)
    df["effective_retention_cph"] = (df["effective_cph"] / df["retention_rate"]).round(2)

    df["expected_value_per_hire"] = (df["mean_salary"] * value_factor * df["retention_rate"]).round(2)
    df["roi_ratio"] = ((df["expected_value_per_hire"] - df["effective_cph"]) / df["effective_cph"]).round(4)
    df["retained_hires_per_10k"] = ((10000.0 / df["effective_retention_cph"]) * df["retention_rate"]).round(3)

    total_hist_hires = max(df["hires"].sum(), 1.0)
    df["historical_hire_share"] = (df["hires"] / total_hist_hires).round(5)
    return df.sort_values("roi_ratio", ascending=False).reset_index(drop=True)


def evaluate_historical_baseline(roi_df: pd.DataFrame, target_hires: float) -> dict[str, float]:
    shares = roi_df["historical_hire_share"].to_numpy(dtype=float)
    shares = shares / max(shares.sum(), 1e-9)
    hires_alloc = shares * target_hires
    spend = float(np.sum(hires_alloc * roi_df["effective_cph"].to_numpy(dtype=float)))
    retained = float(np.sum(hires_alloc * roi_df["retention_rate"].to_numpy(dtype=float)))
    value = float(np.sum(hires_alloc * roi_df["expected_value_per_hire"].to_numpy(dtype=float)))
    return {
        "historical_spend": round(spend, 2),
        "historical_retained_hires": round(retained, 3),
        "historical_net_value": round(value - spend, 2),
        "historical_avg_cph": round(spend / max(target_hires, 1e-9), 2),
    }


def optimize_scenario(
    roi_df: pd.DataFrame,
    scenario_key: str,
    base_demand_hires: float,
    capacity_hours: float,
) -> tuple[pd.DataFrame, dict]:
    cfg = SCENARIO_CONFIG[scenario_key]
    n = len(roi_df)
    target_hires = max(base_demand_hires * float(cfg["demand_multiplier"]), 0.5)
    hist = evaluate_historical_baseline(roi_df, target_hires)

    eff_cph = roi_df["effective_cph"].to_numpy(dtype=float)
    ret_rate = roi_df["retention_rate"].to_numpy(dtype=float)
    val_per_hire = roi_df["expected_value_per_hire"].to_numpy(dtype=float)
    ret_weight = float(cfg["retention_weight"])

    # Optimize hire counts directly to hit exact target_hires
    min_share = float(cfg["min_channel_share"])
    max_share = float(cfg["max_channel_share"])
    if min_share * n > 1.0:
        min_share = 0.0

    bounds = [(min_share * target_hires, max_share * target_hires) for _ in range(n)]
    x0 = np.full(n, target_hires / n, dtype=float)

    def objective(hires: np.ndarray) -> float:
        spend = float(np.sum(hires * eff_cph))
        value = float(np.sum(hires * val_per_hire))
        ret_bonus = float(np.sum(hires * ret_rate)) * (ret_weight * 500.0)
        # Concave penalty to avoid unrealistic all-in-one-channel solutions
        concentration_penalty = 150.0 * float(np.sum((hires / max(target_hires, 1e-9)) ** 2))
        return spend - value - ret_bonus + concentration_penalty

    constraints = [{"type": "eq", "fun": lambda h: float(np.sum(h) - target_hires)}]
    res = minimize(objective, x0=x0, method="SLSQP", bounds=bounds, constraints=constraints)

    hires_opt = res.x if res.success and np.all(np.isfinite(res.x)) else x0
    hires_opt = np.clip(hires_opt, 0.0, target_hires)
    hires_opt = hires_opt * (target_hires / max(hires_opt.sum(), 1e-9))

    spend_opt = hires_opt * eff_cph
    total_spend = float(spend_opt.sum())
    retained_opt = hires_opt * ret_rate
    value_opt = hires_opt * val_per_hire
    net_value_opt = value_opt - spend_opt

    df_out = pd.DataFrame(
        {
            "scenario": scenario_key,
            "scenario_label": cfg["label"],
            "RecruitmentSource": roi_df["RecruitmentSource"],
            "recommended_hires": np.round(hires_opt, 3),
            "hire_share_pct": np.round((hires_opt / target_hires) * 100.0, 2),
            "recommended_budget": np.round(spend_opt, 2),
            "budget_share_pct": np.round((spend_opt / max(total_spend, 1e-9)) * 100.0, 2),
            "effective_cph": np.round(eff_cph, 2),
            "retention_rate": np.round(ret_rate, 4),
            "expected_retained_hires": np.round(retained_opt, 3),
            "expected_value": np.round(value_opt, 2),
            "net_value": np.round(net_value_opt, 2),
            "target_demand_hires": round(target_hires, 3),
            "total_budget": round(total_spend, 2),
        }
    )

    avg_cph_opt = total_spend / max(target_hires, 1e-9)
    summary_row = {
        "scenario": scenario_key,
        "target_demand_hires": round(target_hires, 3),
        "optimized_budget": round(total_spend, 2),
        "historical_budget": hist["historical_spend"],
        "budget_delta_vs_hist": round(total_spend - hist["historical_spend"], 2),
        "avg_cph_optimized": round(avg_cph_opt, 2),
        "avg_cph_historical": hist["historical_avg_cph"],
        "expected_retained_hires": round(float(retained_opt.sum()), 3),
        "historical_retained_hires": hist["historical_retained_hires"],
        "retained_hires_gain": round(float(retained_opt.sum()) - hist["historical_retained_hires"], 3),
        "net_value": round(float(net_value_opt.sum()), 2),
        "estimated_recruiter_hours": round(capacity_hours * float(cfg["demand_multiplier"]), 2),
        "top_channel": str(df_out.sort_values("recommended_budget", ascending=False)["RecruitmentSource"].iloc[0]),
    }

    assert abs(df_out["recommended_hires"].sum() - target_hires) < 0.05, "Hire allocation mismatch!"
    return df_out, summary_row


def generate_charts(roi_df: pd.DataFrame, scenarios_df: pd.DataFrame, summary_df: pd.DataFrame, fig_dir: Path) -> list[str]:
    if not HAS_MPL:
        return []
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Chart 1: Channel CPH vs Retention Rate & ROI
    fig, ax1 = plt.subplots(figsize=(10, 5.2))
    order_df = roi_df.sort_values("roi_ratio", ascending=True)
    colors = ["#2a9d8f" if r >= 0 else "#e76f51" for r in order_df["roi_ratio"]]
    ax1.barh(order_df["RecruitmentSource"], order_df["roi_ratio"] * 100.0, color=colors)
    ax1.axvline(0, color="#333333", linewidth=0.9)
    ax1.set_xlabel("Estimated Channel ROI (%)")
    ax1.set_title("Track 04: Recruitment Channel ROI (Retention & Salary Adjusted)")
    plt.tight_layout()
    c1 = fig_dir / "01_channel_roi_comparison.png"
    fig.savefig(c1, dpi=150)
    plt.close(fig)
    saved.append(str(c1))

    # Chart 2: Budget Allocation by Scenario + Optimized vs Historical Cost
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    piv = scenarios_df.pivot(index="scenario_label", columns="RecruitmentSource", values="recommended_budget").fillna(0.0)
    piv = piv.reindex(["Low Budget", "Baseline", "High Growth"])
    piv.plot(kind="bar", stacked=True, ax=ax_left, colormap="tab20")
    ax_left.set_title("Recommended Budget Mix by Scenario")
    ax_left.set_ylabel("Budget ($)")
    ax_left.set_xlabel("")
    ax_left.tick_params(axis="x", rotation=0)
    ax_left.legend(fontsize=7, bbox_to_anchor=(1.02, 1.0), loc="upper left")

    x = np.arange(len(summary_df))
    w = 0.36
    ax_right.bar(x - w / 2, summary_df["historical_budget"], width=w, label="Historical Mix", color="#8d99ae")
    ax_right.bar(x + w / 2, summary_df["optimized_budget"], width=w, label="Optimized Mix", color="#2a9d8f")
    ax_right.set_xticks(x)
    ax_right.set_xticklabels(summary_df["scenario"])
    ax_right.set_title("Optimized vs. Historical Budget")
    ax_right.set_ylabel("Total Spend ($)")
    ax_right.legend()

    plt.tight_layout()
    c2 = fig_dir / "02_budget_scenarios.png"
    fig.savefig(c2, dpi=150)
    plt.close(fig)
    saved.append(str(c2))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 04 Member 02: Recruitment budget & ROI optimization.")
    parser.add_argument("--value-factor", type=float, default=0.08, help="Conservative salary-to-value multiplier.")
    parser.add_argument("--cost-config", type=Path, default=None, help="Optional JSON file overriding base CPH per channel.")
    parser.add_argument("--no-charts", action="store_true", help="Skip PNG chart generation.")
    args = parser.parse_args()

    repo_root = resolve_repo_root()
    processed_dir = repo_root / "data" / "processed"
    fig_dir = repo_root / "docs" / "figures" / "track04"

    source_path = processed_dir / "track3_source_performance.csv"
    if not source_path.exists():
        raise FileNotFoundError(f"Missing required input: {source_path}")

    source_df = pd.read_csv(source_path)
    cap_ctx = load_capacity_context(processed_dir)
    base_cph_map = load_cost_overrides(args.cost_config)

    roi_df = build_source_roi(source_df, base_cph_map=base_cph_map, value_factor=args.value_factor)
    roi_out_path = processed_dir / "track4_source_roi.csv"
    roi_df.to_csv(roi_out_path, index=False)

    scenario_frames = []
    summary_rows = []
    for key in SCENARIO_CONFIG:
        df_s, row_s = optimize_scenario(
            roi_df=roi_df,
            scenario_key=key,
            base_demand_hires=cap_ctx["total_hires"],
            capacity_hours=cap_ctx["total_recruiter_hours"],
        )
        scenario_frames.append(df_s)
        summary_rows.append(row_s)

    scenarios_df = pd.concat(scenario_frames, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)

    scenarios_out_path = processed_dir / "track4_budget_scenarios.csv"
    scenarios_df.to_csv(scenarios_out_path, index=False)

    charts = [] if args.no_charts else generate_charts(roi_df, scenarios_df, summary_df, fig_dir)

    summary = {
        "capacity_context": cap_ctx,
        "assumptions": {
            "value_factor": args.value_factor,
            "base_cph_map": base_cph_map,
            "note": "Channel base costs are planning assumptions because track3_source_performance.csv has no spend columns.",
        },
        "charts_generated": charts,
        "scenarios": summary_rows,
    }
    summary_out_path = processed_dir / "track4_budget_summary.json"
    summary_out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved: {roi_out_path}")
    print(f"Saved: {scenarios_out_path}")
    print(f"Saved: {summary_out_path}")
    for c in charts:
        print(f"Saved chart: {c}")
    print("\nOptimized vs. Historical Mix Summary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()