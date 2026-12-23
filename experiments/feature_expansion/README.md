# BotPrint Phase 1 — Deep Behavioural Feature Recovery Audit

This is an isolated, read-only feature-recovery investigation. It uses the
repository's supplied historical XLSX, completed V3.1/V4 bot archive, and
existing source-code measurement contracts. It writes only derived outputs in
this directory. It does not retrain a model, alter the dashboard/SDK, or edit
the raw, processed, validation, SQLite, or model artefacts.

## Reproduce

```sh
cd /Users/kavindup/Projects/BotPrint
./.venv/bin/python experiments/feature_expansion/measurement_audit.py
./.venv/bin/python -m unittest discover -s experiments/feature_expansion/tests -v
```

The notebook is `Feature_Recovery_Analysis.ipynb`. Open it from the repository
root after running the audit. The audit uses only pandas, NumPy, matplotlib and
openpyxl; no synthetic observations are generated.

## Source inventory

| Dataset | Collector | Role | Sessions | Event rows |
|---|---|---|---:|---:|
| historical_xlsx_events_v1 | V1 | mixed historical | 140 | 10852 |
| historical_xlsx_events_v2 | V2 | mixed historical | 209 | 19057 |
| zip_v3_1_completed | V3.1 | controlled bot | 60 | 7214 |
| zip_v4_completed | V4 | controlled bot | 240 | 28860 |

## Recovery status counts

| Status | Features |
|---|---:|
| RELIABLE | 26 |
| CONDITIONALLY_RELIABLE | 12 |
| EXPLORATORY_ONLY | 2 |

## Measurement policy

* Recovered mouse speed is `hypot(X[i]-X[i-1], Y[i]-Y[i-1]) / dt_seconds`.
* Recovered acceleration is `(speed[i]-speed[i-1]) / dt_seconds`. Stored
  `speed / dt` values are reported as a legacy formula and are not treated as
  physical acceleration.
* Movement and scroll calculations are session-local and split by page. Mouse
  gaps over 5 seconds, invalid timestamps and page transitions are not bridged.
* V2/V3.1/V4 stored speed and scroll speed are converted from documented
  pixels/millisecond to pixels/second for comparison. V1 units remain unknown.
* Missing values remain missing. A missing feature is never replaced by zero.
* `UserType`, `BotType`, coordination group IDs, collection versions and source
  identifiers are audit metadata only and are excluded from predictive values.

See `FEATURE_RECOVERY_AUDIT.md` for the evidence-based answers and limitations,
`feature_reliability_report.csv` for feature-level decisions,
`measurement_consistency.json` for stored/recovered checks, and `artefact_integrity.json`
for before/after SHA-256 results.
