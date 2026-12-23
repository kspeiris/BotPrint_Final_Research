# Research claims and limitations

## Defensible claims

- The Phase 3 pair transformation pipeline was reproduced on the Phase 3 development audit and the frozen model checksum matched.
- Phase 4A confirmed a four-column aggregate-input semantics discrepancy: Phase 3 pair training built the aggregate fields from the F38 source vector, while Phase 4 inference recomputed them from the F12 source vector. The original validation result is preserved and not repaired here.
- On the preregistered Phase 4 controlled automated workload, the statistical temporal detector outperformed the frozen F12 pair model on the reported pair-level metrics.
- The timestamp index retained all 270 same-group positive pair memberships in this run, but retained only 3 of 1,021 exhaustive F12 accepted edges.
- The local SDK, backend and dashboard are research-prototype components with actual local telemetry separated from fixtures.

## Claims excluded from the thesis

- No claim of genuine-human generalisation.
- No claim of malicious-intent detection.
- No claim that candidate recall equals detector recall or that index reduction is an equivalent detector.
- No claim of production-ready, reliable real-time coordinated-bot detection.
- No claim that the hybrid or statistical architecture is universally superior.
- No claim that the as-run Phase 4 statistical-versus-F12 gap establishes superiority; the F12 contract discrepancy confounds that comparison.
- No causal claim that a measured distribution shift alone caused F12 failure.

## Limitations

The fresh workload contained controlled automated local Playwright sessions only. Pair rows overlap endpoints and cannot be treated as independent observations. Statistical evidence was available for only 510/28,680 pairs under the frozen clock rule. Timestamp stress copies are deterministic perturbations of the same observations. The Phase 4 collection-quality report has `page_errors: null` because a reporting-only tuple-key JSON serialization error happened after event, session-feature and ground-truth artefacts were written; the missing per-page arrays were not reconstructed. No new observations, fitting, threshold selection, calibration, or architecture repair was performed in Phase 4A.
