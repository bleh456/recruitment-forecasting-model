# Track 1 — Raw Data Audit Report

Source file: `data\raw\HRDataset_v14.csv`

## 1. Dataset shape

- Rows: **311**
- Columns: **36**

## 2. Missing values

| Column | Missing | Missing % |
|---|---|---|
| DateofTermination | 207 | 66.56% |
| ManagerID | 8 | 2.57% |

## 3. Data quality checks

| Check | Count |
|---|---|
| Duplicate full rows | 0 |
| Duplicate EmpID values | 0 |
| Constant / zero-variance columns | 0 |
| DateofTermination before DateofHire | 0 |
| Salary <= 0 | 0 |
| Department values with whitespace | 209 |
| TermReason = N/A-StillEmployed | 207 |

## 4. Date coverage

| Date column | Min | Max | Non-null | Invalid / unparseable |
|---|---|---|---|---|
| DOB | 1969-02-09 | 2068-10-10 | 311 | 0 |
| DateofHire | 2006-01-09 | 2018-07-09 | 311 | 0 |
| DateofTermination | 2010-08-30 | 2018-11-10 | 104 | 0 |
| LastPerformanceReview_Date | 2010-07-14 | 2019-02-28 | 311 | 0 |

## 5. Target availability

`Termd` distribution: `{'0': 207, '1': 104}`

## 6. Issues to handle in cleaning

- 2 columns have missing values (see table).
- 209 Department values have leading/trailing whitespace.
- 207 active employees use TermReason='N/A-StillEmployed'.

## 7. Column profile

Full column profile is saved to `docs/data_audit_column_profile.csv`.