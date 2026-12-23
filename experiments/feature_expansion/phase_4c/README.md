# BotPrint Phase 4C — Fresh Independent Validation

This directory contains the isolated Phase 4C validation of the frozen Phase 4B candidates. It uses 240 newly collected automated Chromium sessions through the existing SDK and an isolated loopback backend/SQLite database. Phase 4B artefacts, the locked 420-session cohort and earlier Phase 4 observations were not used for fitting, threshold selection or candidate selection.

## Result in one sentence

The experiment executed successfully, but no corrected candidate qualifies under the preregistered acceptance criteria: frozen Candidate B has pair recall/F1 of 0.0000 on the fresh snapshot, while C and the statistical comparator also miss the required recall/group criteria.

## Reproducible commands

From the repository root:

```bash
.venv/bin/python experiments/feature_expansion/phase_4c/frozen_candidate_loader.py
.venv/bin/python experiments/feature_expansion/phase_4c/validation_runner.py --prepare
.venv/bin/python experiments/feature_expansion/phase_4c/validation_runner.py --collect
.venv/bin/python experiments/feature_expansion/phase_4c/validation_evaluation.py
.venv/bin/python experiments/feature_expansion/phase_4c/validation_robustness.py
.venv/bin/python experiments/feature_expansion/phase_4c/validation_benchmark.py
.venv/bin/python -m unittest discover -s experiments/feature_expansion/phase_4c/tests -v
```

The raw event snapshot and controller truth are separate files under `data/` and the phase directory. Do not rerun `--collect` against this completed validation directory unless a new, separately identified validation run is intended.

## Main outputs

- `PHASE_4C_INDEPENDENT_VALIDATION_REPORT.md` — full execution and findings report.
- `final_candidate_decision.json` — machine-readable promotion decision.
- `validation_pair_predictions.csv`, `validation_session_predictions.csv`, `validation_group_predictions.csv` — exact prediction outputs with stable pair/session identifiers.
- `feature_availability.csv` — measured availability of all 12 required F12 session measurements.
- `architecture_comparison.csv`, `common_cohort_comparison.csv`, `indexing_comparison.csv` — effectiveness and indexing comparisons.
- `computational_performance.csv`, `benchmark_repetitions.csv`, `reports/performance_environment.json` — measured runtime and memory evidence.
- `Phase_4C_Independent_Validation.ipynb` and `Phase_4C_Independent_Validation.html` — executed notebook and export.

## Scientific boundary

The frozen protocol did not define a named perturbation set for post-collection stress tests. The robustness runner therefore records `NOT_EXECUTED` rather than inventing perturbations or modifying observations. No candidate is promoted, no model is retrained or tuned, no human-generalisation claim is made, and Phase 5 was not started.
