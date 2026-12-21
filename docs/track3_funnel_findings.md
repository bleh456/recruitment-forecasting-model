# Track 3 — Funnel and Hiring Findings

**Data:** `data\processed\hr_clean.csv` (311 employee records), analyzed as of 2026-12-21.

## Attrition and hiring mix

- Most frequent termination reasons: Another position: 20; unhappy: 14; more money: 11; career change: 9; hours: 8. The department with the most terminations is **Production**; the most affected position is **Production Technician I**.
- Annual hire/termination counts imply 82 replacement-capacity proxy events, 229 net-growth proxy events, and 22 net-contraction proxy events. These counts do not match actual backfills or prove causation.
- Turnover is terminations divided by average January 1 / December 31 headcount. Edge-year coverage, missing termination dates, and small departmental groups limit comparisons. See `data/processed/track3_attrition_summary.csv`.

## Recruitment sources

- **Indeed** is the highest-volume source (87 roster employees). Among sources with at least 10 roster employees, Website has the lowest observed termination share (7.7%).
- Tenure, termination share, salary, and salary-tier mix are descriptive, not causal. Role mix, hiring period, right-censored active tenure, and small samples affect comparisons.

## Planning lead-time assumptions

Application/interview/offer timestamps are absent, so actual time-to-hire cannot be calculated. The role lookup contains editable planning assumptions only:

- **entry/support: 30 days**
- **professional/technical: 45 days**
- **specialist/managerial: 60 days**
- **executive/leadership: 90 days**

Role categories use position-title keywords and optional Department x Position overrides; unmatched positions default to professional/technical. Replace assumptions with recruiter or ATS evidence before operational use.

## Outputs

- `data/processed/track3_attrition_summary.csv`
- `data/processed/track3_lead_time_lookup.csv`
- `data/processed/track3_source_performance.csv`
- Charts: `docs/figures/track3/`
