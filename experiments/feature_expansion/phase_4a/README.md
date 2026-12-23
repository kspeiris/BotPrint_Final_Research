# BotPrint Phase 4A — Post-validation failure analysis

Phase 4A is a read-only retrospective diagnostic of the completed Phase 4
independent validation. It audits the frozen Phase 3 F12 contract, compares
development and fresh-workload distributions, analyses F12/statistical errors,
audits candidate indexing and grouping, consolidates computational evidence,
and records research claims and limitations.

It does not retrain a model, tune a threshold, recalibrate scores, modify the
SDK/backend/dashboard, repair the original validation, or use Phase 4 as a new
model-selection test set. All baseline files are read from Phase 1–4 locations;
all generated files live in this directory.

## Run

From the repository root:

```bash
source .venv/bin/activate
python experiments/feature_expansion/phase_4a/diagnostic_runner.py
python experiments/feature_expansion/phase_4a/execute_notebook.py
python -m unittest discover -s experiments/feature_expansion/phase_4a/tests -v
```

No local service or browser is required for this retrospective pass. The
diagnostics use the genuine Phase 4 event, session-feature, ground-truth and
prediction artefacts already written by the original run.

## Interpretation boundary

The fresh workload contains controlled automated local Playwright sessions, not
genuine human participants. Pair rows share sessions and are not independent
observations. The missing Phase 4 per-page diagnostic arrays remain unavailable
after the original reporting-only JSON serialization error. Similarity is not
proof of malicious coordination, and candidate discovery recall is not detector
recall.

The main report is [`PHASE_4A_FAILURE_ANALYSIS_REPORT.md`](PHASE_4A_FAILURE_ANALYSIS_REPORT.md).
