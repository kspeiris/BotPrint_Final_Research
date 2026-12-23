# Research Engine V2: source audit and exploratory ML

Use Python 3.12 and install `requirements-research.txt`. The local `BotPrint-Selenium/` checkout supplies the V1 Git commit `f2aadcd` and current V2 tracker. Run in order:

```
python -m research_engine.pipeline --validate
python -m research_engine.detection
python -m research_engine.verification
python -m research_engine.ml
python -m unittest discover -s tests/research_engine -v
```

The verifier reads the tracker source and compares recorded speeds with displacement divided by elapsed milliseconds. Source formulas show V1/V2 mouse and scroll speed in px/ms; multiply by 1000 for px/s. Stored V2 acceleration is `speed/dt` and is excluded. Historical V1 raw formula matches are incomplete, especially scroll speed, so this ML baseline uses only click and inter-key interval means and medians (ms). The source checkout does not prove which commit was deployed for every record. `measurement_verification.json` gives exact match counts; `clock_verification.json` compares actual event timestamps with collector checkpoints per run. Absolute synchronization remains disabled pending full clock and deployment provenance checks.

`research_engine.ml` compares majority, logistic regression, decision tree, random forest and SVM baselines. Preprocessing is fit inside each cross-validation training fold. Bot sessions are grouped by matched experimental pair; human SessionIDs cannot establish independent participants. Pair-level evaluation uses only known matched experimental scopes, and is not an open-world candidate detector. A logistic human/bot model and a matched-pair model are preserved under `models/research_v2/`; their joblib files and metadata are versioned with SHA-256 documentation in [`models/README.md`](models/README.md). Load only these trusted local model files. The inference interface abstains on missing features and cannot assign a bot subtype without validated coordination evidence.

These are internal controlled experiments. Near-perfect human/bot scores may reflect collection interface, storage, workflow or participant overlap. `integrated_detection_evaluation.json` explicitly marks the integrated two-stage evaluation unavailable. No synthetic human data was generated, and no dashboard or external service was changed.
