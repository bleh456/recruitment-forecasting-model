# Track 3 — Hiring Funnel & Time-to-Hire Analysis

**Status:** Completed (historical attrition, source performance, and planning lead-time analysis)

## What was done

- Compared annual hiring and termination events to describe replacement capacity, net growth, and contraction proxies by department and position.
- Calculated annual and departmental turnover using terminations divided by average beginning/end headcount.
- Summarized recruitment-source volume, employee tenure, termination share, and salary tiers.
- Created an editable Department × Position planning lead-time lookup. The 30/45/60/90-day values are assumptions, not measured time-to-hire: `HRDataset_v14.csv` has no application or interview stage timestamps.

## Outputs

| Output | Location |
|---|---|
| Analysis notebook | `src/track-03/03_funnel_time_to_hire_analysis.ipynb` |
| Attrition summary | `data/processed/track3_attrition_summary.csv` |
| Lead-time lookup | `data/processed/track3_lead_time_lookup.csv` |
| Recruitment-source summary | `data/processed/track3_source_performance.csv` |
| Charts | `docs/figures/track3/*.png` |
| Findings report | `docs/track3_funnel_findings.md` |

## How to run

Run all cells in `03_funnel_time_to_hire_analysis.ipynb` with the project Python environment. The notebook locates the repository root from either the repository root or its `src/track-03/` directory, reads Track 1's `data/processed/hr_clean.csv`, and writes the outputs listed above.

Replacement and growth figures are count-based proxies, not verified backfills or causal estimates. Active-employee tenure is right-censored at the notebook run date; turnover comparisons are subject to historical coverage and small-group limitations.
