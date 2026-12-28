# Track 4 — Recruiter Capacity and Sourcing Timeline

**Branch:** `feature/capacity-planning`

```powershell
py src\track-04\capacity_planning.py --recruiters 1
```

**Inputs** (`data/processed/`): `track2_future_forecast.csv`, `track3_lead_time_lookup.csv`, `hr_clean.csv`

| Output (`data/processed/`) | Contents |
|---|---|
| `track4_capacity_plan.csv` | Hires, sourcing dates, delay and recruiter hours per month and role |
| `track4_monthly_capacity.csv` | Active requisitions, hours needed and available, over-capacity flag |

**Method**

1. Take monthly company-wide hires from `selected_forecast`.
2. Split them by Department × Position using the last 36 months of hiring.
3. Count back each role's lead time from the 15th of the hire month. Sourcing cannot start before the first forecast month.
4. Spread recruiter hours over the sourcing period and compare them with team capacity.

**Results (Aug 2018 – Jan 2019)**

- About 2.6 expected hires.
- No month over capacity with 1 recruiter; the peak is about 16% (December 2018).

**Assumptions and limits**

- 1 recruiter, 120 hours a month, at most 15 open requisitions, 15–60 hours per hire. These are placeholders, not measured data.
- Lead times are the planning assumptions from Track 3.
- Hires are fractional expected values.
- Months marked `demand_complete = False` may understate workload.