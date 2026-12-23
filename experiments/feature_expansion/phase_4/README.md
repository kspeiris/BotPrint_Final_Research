# BotPrint Phase 4 — Fresh Independent Validation

This directory is an isolated, frozen-candidate validation study. It contains the preregistered allocation, actual local Playwright SDK event capture, ground truth, frozen inference, evaluation outputs, robustness copies, performance measurements and tests.

No Phase 1–3 dataset, model, engine, SDK, backend or dashboard source was modified. The 240 sessions are controlled automated local sessions; they are not human participant data.

## Reproduction

From the repository root:

```bash
python experiments/feature_expansion/phase_4/validation_runner.py --verify-freeze
python -m research_engine.server --port 8010
# In another terminal, start the existing local demo infrastructure.
npm start
python experiments/feature_expansion/phase_4/validation_runner.py --collect
python experiments/feature_expansion/phase_4/evaluation.py
python experiments/feature_expansion/phase_4/performance_benchmark.py
python experiments/feature_expansion/phase_4/generate_figures.py
python experiments/feature_expansion/phase_4/execute_notebook.py
python experiments/feature_expansion/phase_4/artefact_integrity.py
python -m unittest discover -s experiments/feature_expansion/phase_4/tests -v
```

`--prepare` must be run before a fresh collection when creating a new validation run. It writes the timestamped protocol, exact allocation and separate ground-truth file. The evaluator never uses ground-truth columns as model inputs.

## Result in one sentence

On this controlled fresh workload, the frozen statistical temporal detector outperformed the frozen F12 pair model on the preregistered common cohort; F12 failed both the meaningful-improvement and acceptable-degradation criteria and remains experimental.

See [PHASE_4_INDEPENDENT_VALIDATION_REPORT.md](PHASE_4_INDEPENDENT_VALIDATION_REPORT.md) for the bounded interpretation and limitations.
