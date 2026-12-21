# Reproduction

From the BotPrint root with Python 3.12, requirements.txt, Playwright, Chromium, SDK dist, trusted V2.2 artifact and original processed data available locally, run

    .venv/bin/python -m validation.collect repeat01
    .venv/bin/python -m validation.report repeat01

Use a new directory name for each execution. To rebuild only recorded results use v1 with report. Wall-clock timing and UUIDs vary. Keep local data and model separate from source archives.

Each of 12 blocks has two sequential arms in alternating order, each with five concurrent Chromium contexts. Profiles rotate through Fast, Random and Mimic. Matched seeds reproduce jitter and delays. The fixed task has five button clicks followed by seven fictional key actions. Only the synchronized arm waits at five reusable barriers. The independent arm also starts with random jitter. The five clients share one host. Playwright routes the SDK's requests in process to ResearchService.ingest and returns real receipts. This isolates storage and excludes HTTP server overhead. Only event payloads reach ingestion. Final batch inference uses session UUIDs alone.

The manifest records assignments before execution. SQLite events.payload contains raw SDK observations. features.csv joins predictions and truth after inference. Eligibility requires SDK acknowledgement and matching counts, ordered sequence, start/end, task counts, ISO clock consistent with elapsed milliseconds within 10 ms, valid features and successful synchronized checkpoints. Checkpoints require release after last arrival and observed SDK click spread at most 100 ms with 1 ms timestamp rounding allowance for arrival. This operational cutoff was chosen during implementation. Independent synchrony is descriptive. All assigned sessions stay in the primary denominator. Group metrics use all assignments.

## V3 experimental run

Run the development comparison with

    .venv/bin/python -m validation.v3_experiment

The development outputs are written to `validation/v3_dev`. They use V1 only for group-aware development folds. The provisional artifact is written to `models/research_v3` and has `production_enabled: false`.

Run the fresh held-out workload with

    .venv/bin/python -m validation.v3_fresh_collect
    .venv/bin/python -m validation.v3_fresh_evaluate

The fresh run writes raw observations to `validation/v3_fresh/events.sqlite`, ground truth to `manifest.json`, and aggregate reports to `validation/v3_fresh/reports`. Each workload uses a separate temporary in-process receiver backed by that database. The manifest is never sent to the feature extractor. The V3 engine uses shared SDK ISO timestamps after the same-host clock audit and falls back to `ElapsedMs` only when an ISO value is unavailable.

## V3.1 development run

Run the corrected feature and model diagnostics with

    .venv/bin/python -m validation.v31_experiment

Outputs are written to `validation/v3_1_dev`. V3.1 uses ISO timestamps only for same-workload pairs that pass the clock audit. It has no absolute `ElapsedMs` fallback. The provisional artifact under `models/research_v3_1` remains disabled and the candidate selection report records why it was not selected.

## Hybrid study

Run the ML and statistical fusion comparison with

    .venv/bin/python -m validation.hybrid_study

The study keeps the frozen V2.2 session model as the ML component and uses V3.1 temporal evidence as the statistical component. It writes ML-only, statistical-only, hard-gated hybrid and soft-evidence hybrid results to `validation/hybrid_dev`. The hybrid policy metadata under `models/research_hybrid` is experimental and disabled.

## Final hybrid refinement

Run the development-only refinement comparison with

    .venv/bin/python -m validation.hybrid_refinement

The outputs under `validation/hybrid_refinement` include ML contribution ablations, constant and shuffled-ML controls, graph-policy comparisons, timestamp-index candidate benchmarks, the V2.2 probability-semantics audit and a candidate freeze. The timestamp index is measured against exhaustive pairs only for development recall measurement; labels and group IDs are not used to create candidates. `FINAL_VALIDATION_PROTOCOL.md` is the untouched-data protocol to execute after the candidates and thresholds are frozen. Production remains disabled.

## Final independent validation

Freeze the operating points from development data before collecting the final workload:

    .venv/bin/python -m validation.final_freeze

Collect the new automated browser workload with Chromium and the consent-first SDK:

    .venv/bin/python -m validation.final_collect --output validation/final_independent_01

Evaluate the same observations with exhaustive and timestamp-indexed inference:

    .venv/bin/python -m validation.final_validation --input validation/final_independent_01

The final collector creates 180 sessions (90 Individual Bot and 90 Coordinated Bot) in a new SQLite database. The evaluator writes `FINAL_RESEARCH_EVALUATION.md`, `final_evaluation.json`, `indexed_vs_exhaustive.json`, `performance.json`, `timestamp_shuffled_robustness.json`, predictions, figures and failure analysis. Ground truth remains in the separate manifest and `production_enabled` remains false. No genuine human observations are fabricated; Human-versus-Bot generalization and genuine-human false-alarm rate are unavailable for this final run.
