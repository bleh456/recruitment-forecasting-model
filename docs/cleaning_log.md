# Track 1 — Cleaning Log

Output: `data\processed\hr_clean.csv`

| Step | Detail | Rows affected |
|---|---|---|
| Whitespace | Trimmed leading/trailing whitespace from text columns. | 415 |
| Whitespace | Collapsed repeated internal spaces in Employee_Name. | 18 |
| Termination consistency | Termd=1 but DateofTermination missing; kept and not imputed. | 0 |
| Sentinel values | Mapped TermReason 'N/A-StillEmployed' to 'Not Terminated'. | 207 |
| Remaining missing values | Missing after cleaning: DateofTermination=207, ManagerID=8 | 215 |