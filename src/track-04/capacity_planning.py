import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PROC = REPO / "data" / "processed"
ROLE = ["Department", "Position"]

HOURS_PER_HIRE = {
    "entry/support": 15,
    "professional/technical": 25,
    "specialist/managerial": 35,
    "executive/leadership": 60,
}


def clean_text(df):
    for c in ROLE:
        df[c] = df[c].fillna("Unknown").astype(str).str.split().str.join(" ")
    return df


def role_mix(mix_months):
    """Share of hires per role over the most recent ``mix_months``."""
    hr = clean_text(pd.read_csv(PROC / "hr_clean.csv", parse_dates=["DateofHire"]))
    start = hr["DateofHire"].max() - pd.DateOffset(months=mix_months)
    counts = hr[hr["DateofHire"] > start].groupby(ROLE).size()
    return (counts / counts.sum()).rename("role_share").reset_index()


def build_plan(args):
    forecast = pd.read_csv(PROC / "track2_future_forecast.csv", parse_dates=["month"])
    if args.forecast_col not in forecast:
        raise ValueError(f"Column '{args.forecast_col}' not in forecast file.")
    if args.forecast_col == "selected_forecast":
        model = forecast["selected_model"]
    else:
        model = args.forecast_col
    forecast = forecast.assign(
        forecast_model=model,
        total_hires=forecast[args.forecast_col].clip(lower=0) * args.demand_multiplier,
    )[["month", "forecast_model", "total_hires"]]

    lookup = clean_text(pd.read_csv(PROC / "track3_lead_time_lookup.csv"))
    roles = role_mix(args.mix_months).merge(
        lookup[ROLE + ["role_category", "assumed_lead_time_days"]],
        on=ROLE, how="left", validate="one_to_one",
    )
    missing = roles[roles["assumed_lead_time_days"].isna()]
    if not missing.empty:
        raise ValueError(f"Roles missing from lead-time lookup:\n{missing[ROLE]}")

    plan = forecast.merge(roles, how="cross")
    plan["forecast_hires"] = plan["total_hires"] * plan["role_share"]
    lead = pd.to_timedelta(plan["assumed_lead_time_days"], unit="D")
    as_of = pd.Timestamp(args.as_of) if args.as_of else forecast["month"].min()

    # Hires are assumed to be wanted mid-month.
    plan["target_hire_date"] = plan["month"] + pd.Timedelta(days=14)
    plan["ideal_sourcing_start"] = plan["target_hire_date"] - lead
    plan["sourcing_start"] = plan["ideal_sourcing_start"].clip(lower=as_of)
    plan["expected_hire_date"] = plan["sourcing_start"] + lead
    plan["delay_days"] = (plan["expected_hire_date"] - plan["target_hire_date"]).dt.days
    plan["start_overdue"] = plan["ideal_sourcing_start"] < as_of
    plan["recruiter_hours"] = (
        plan["forecast_hires"] * plan["role_category"].map(HOURS_PER_HIRE)
    )
    if plan["recruiter_hours"].isna().any():
        raise ValueError("A role_category has no entry in HOURS_PER_HIRE.")
    return plan.rename(columns={"month": "hire_month"}).drop(columns="total_hires")


def monthly_capacity(plan, args):
    """Spread each requisition's work evenly over its sourcing window."""
    months = pd.date_range(
        plan["sourcing_start"].min().to_period("M").to_timestamp(),
        plan["expected_hire_date"].max(), freq="MS",
    )
    # First hire date the forecast does not cover: later months miss its workload.
    next_hire = plan["target_hire_date"].max() + pd.DateOffset(months=1)
    max_lead = pd.Timedelta(days=int(plan["assumed_lead_time_days"].max()))
    capacity_hours = args.recruiters * args.hours_per_recruiter

    rows = []
    for start in months:
        end = start + pd.offsets.MonthBegin(1)
        overlap = (
            plan["expected_hire_date"].clip(upper=end)
            - plan["sourcing_start"].clip(lower=start)
        ).dt.days.clip(lower=0)
        reqs = (plan["forecast_hires"] * overlap).sum() / start.days_in_month
        hours = (plan["recruiter_hours"] * overlap / plan["assumed_lead_time_days"]).sum()
        per_recruiter = reqs / args.recruiters
        utilisation = hours / capacity_hours
        rows.append({
            "month": start,
            "hires_wanted": plan.loc[plan["hire_month"] == start, "forecast_hires"].sum(),
            "active_requisitions": reqs,
            "reqs_per_recruiter": per_recruiter,
            "recruiter_hours_needed": hours,
            "recruiter_hours_available": capacity_hours,
            "utilisation_pct": utilisation * 100,
            "over_capacity": utilisation > 1 or per_recruiter > args.max_reqs,
            "demand_complete": end <= next_hire - max_lead,
        })
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--recruiters", type=float, default=1)
    p.add_argument("--hours-per-recruiter", type=float, default=120,
                   help="recruiting hours per recruiter per month")
    p.add_argument("--max-reqs", type=float, default=15,
                   help="max open requisitions per recruiter")
    p.add_argument("--forecast-col", default="selected_forecast")
    p.add_argument("--demand-multiplier", type=float, default=1.0,
                   help="stress test, e.g. 1.5 = 50%% more hiring")
    p.add_argument("--mix-months", type=int, default=36)
    p.add_argument("--as-of", help="planning date; default = first forecast month")
    args = p.parse_args()
    if min(args.recruiters, args.hours_per_recruiter, args.max_reqs) <= 0:
        p.error("team size, hours and requisition limit must be positive")

    plan = build_plan(args)
    monthly = monthly_capacity(plan, args)
    for name, df in (("track4_capacity_plan", plan), ("track4_monthly_capacity", monthly)):
        num = df.select_dtypes("number").columns
        df[num] = df[num].round(3)
        df.to_csv(PROC / f"{name}.csv", index=False, date_format="%Y-%m-%d")

    print(monthly.to_string(index=False, float_format="{:.2f}".format))
    over = monthly.loc[monthly["over_capacity"], "month"].dt.strftime("%Y-%m").tolist()
    print(f"\nMonths over capacity: {', '.join(over) if over else 'none'}")
    late = plan.loc[plan["start_overdue"], "forecast_hires"].sum()
    print(f"Hires whose sourcing should already have started: {late:.1f} "
          f"of {plan['forecast_hires'].sum():.1f}")


if __name__ == "__main__":
    main()