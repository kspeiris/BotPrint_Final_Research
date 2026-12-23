# BotPrint Phase 2A — Dataset Harmonisation and Experimental Readiness

This directory is an isolated, read-only preparation phase. It does not modify
Phase 1 outputs, raw or processed research data, frozen models, validation
artefacts, the statistical engine, SDK or dashboard. It performs no model
training, imputation, scaling or hyperparameter optimisation.

## Reproduce

```sh
cd /Users/kavindup/Projects/BotPrint
./.venv/bin/python experiments/feature_expansion/phase_2a/dataset_harmonisation.py
./.venv/bin/python -m unittest discover -s experiments/feature_expansion/phase_2a/tests -v
```

The generated notebook is `Experimental_Readiness.ipynb`. All outputs remain
under this directory.

## Observed identity results

* Source-scoped records inspected: **649**.
* Canonical representatives after exact/prefix overlap handling: **497**.
* Eligible development sessions: **359**.
* Previous-validation session records excluded: **0**.
* Exact duplicate/prefix overlap pairs: **151**.
* Conflicting identity pairs excluded: **1**.

The canonical policy prefers a complete, accepted V4/V3.1 export over a
historical duplicate. Strict-prefix exports are retained only through the
complete representation. Non-equivalent records sharing an identifier are
excluded rather than merged.

## Readiness

* Human-versus-bot: **CONDITIONAL GO for exploratory F04/F08/F12 only**. Human
  participant independence is unavailable and collector-label confounding
  remains, so this is not a generalisation claim.
* Independent-versus-coordinated bot: **CONDITIONAL GO within the documented
  V3.1/V4 bot collector scope** with matched-profile/group-preserving splits.
* Pair-level coordination: **design ready, not trained**. Behavioural
  similarity remains separate from statistical temporal evidence.

See `PHASE_2A_READINESS_REPORT.md`, `leakage_audit.json`,
`feature_configuration_coverage.csv` and `experimental_split_manifest.json`.
