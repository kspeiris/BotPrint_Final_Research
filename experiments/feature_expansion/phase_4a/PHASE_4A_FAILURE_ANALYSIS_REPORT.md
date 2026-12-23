# Phase 4A Failure Analysis Report

## Executive conclusion

Phase 4A is a retrospective diagnostic of the completed Phase 4 run. It did not retrain, tune, recalibrate, change thresholds, change the SDK/backend/dashboard, or modify any Phase 1–4 artefact. The Phase 3 pair transformation pipeline was reproduced on 44,551 development pair rows with 0 mismatches. However, Phase 4A confirmed a real inference-contract discrepancy: the four aggregate F12 inputs `euclidean_distance`, `manhattan_distance`, `cosine_similarity` and `scroll_similarity` were generated from the F38 source vector in the Phase 3 pair table, while Phase 4 `pair_feature_row()` recomputed them from the F12 source vector. The original Phase 4 result is preserved and is not silently corrected here.

The fresh workload contained 240 actual local Playwright SDK sessions, 11,510 event rows and 28,680 pairs. The frozen statistical detector reported positive pair F1 0.2738 (TP 69, FP 165, FN 201), while F12 reported 0.0046 exhaustive (TP 3, FP 1,018, FN 267) and 0.0220 on the common eligible cohort. These remain the original independent-validation findings. The confirmed contract discrepancy is a supported explanation that must be considered alongside workload/distribution shift; Phase 4A does not estimate how much of the failure each mechanism caused.

## 1. Was the frozen F12 inference contract implemented consistently?

No, not end-to-end. Feature names/order, 42 dimensions, scaler/model shapes, class ordering, positive class and frozen threshold were consistent. Re-running the Phase 3 builder with its actual F38 source configuration reproduced the audit exactly. But Phase 4 inference used the same 42 column names while recomputing four aggregate fields from the F12 source configuration. This is a confirmed discrepancy, not a repaired validation. Missing values remained complete-case unavailable predictions.

## 2. Which measurable distribution shifts occurred?

`feature_distribution_shift.csv` reports session-level interval, CV, frequency, duration, event-count and navigation distributions. `pair_input_distribution_shift.csv` reports the actual 42 inputs used by Phase 4 against the Phase 3 pair audit, with means, medians, quartiles, pooled standardized mean differences, KS statistics and Wasserstein distances where available. Pair rows share endpoints, so their rows are dependent. The pair comparison also inherits the confirmed aggregate-semantics discrepancy; it must not be read as a pure population-shift estimate.

## 3. What evidence explains the F12 generalisation failure?

The supported evidence is: a four-column training/inference semantics mismatch; sharply changed fresh-workload F12 error scores; standardized inputs outside development ranges for some errors; and different profile/group/timing workload composition. `f12_error_analysis.csv` contains all 267 false negatives and 1,018 false positives, while `statistical_error_analysis.csv` contains all 201 false negatives and 165 false positives. The F12 rows include coefficient-weighted contributions and range checks. No single causal feature is identified, and the controlled automated workload cannot establish genuine-human generalisation.

## 4. Why did the statistical detector perform differently across validation workloads?

The previous `validation/final_independent_01` workload had 180 automated sessions, 16,110 pairs, 196 positive pairs and reported direct F1 approximately 0.6403. Phase 4 had 240 sessions, 28,680 pairs, 270 positive pairs and 510 clock-eligible pairs. Group sizes, timing jitter, absolute overlap, event timing, browser workload and collection protocol differed. The F1 change is therefore a workload-level observation, not a causal claim that one factor caused the difference.

## 5. Which failure mechanisms are confirmed and which remain hypotheses?

Confirmed: the statistical detector requires verified clock eligibility; eligible Phase 4 false negatives can still fall below the frozen .85 score; the index retained all 270 positive pair memberships but only 3/1,021 exhaustive F12 accepted edges; timestamp stress copies reduce statistical eligibility by design; and Phase 4 per-page diagnostics are unavailable. Hypotheses requiring new data include the causal roles of profile, task workflow, browser scheduling, timing jitter and distribution range shift.

## 6. Which components provide defensible lightweight computational benefits?

The serialized F12 model is 6,235 bytes, and candidate discovery reduced the Phase 4 pair search space by 98.22%. The corrected Phase 4 benchmark measured 46.63 seconds median end-to-end at 240 sessions, 39.89 seconds pair feature extraction/inference, 4.57 seconds raw feature recovery, 126.44 ms candidate discovery and 69.81 ms group construction. Traced allocation is not RSS. Cross-phase results in `computational_evidence_summary.csv` carry workload/protocol caveats.

## 7. Which research objectives were achieved or partially achieved?

`research_objective_assessment.csv` marks collection as partially achieved, fingerprint generation as partially achieved, coordination-aware similarity as investigated but not established, lightweight ML as partially achieved, and monitoring as partially achieved. The local components exist; reliable coordination detection and genuine-human generalisation do not follow from these experiments.

## 8. Which claims must be excluded from the final thesis?

Exclude production readiness, reliable real-time coordinated-bot detection, malicious-intent detection, genuine-human generalisation, universal statistical/hybrid superiority, and any equivalence between candidate discovery recall and detector recall. The claims file records the complete boundary.

## 9. Is the statistical architecture still the appropriate primary research prototype?

Yes, as the current experimental baseline, pending a corrected F12 revalidation. The statistical prototype remains in place because it is the existing primary architecture and the as-run Phase4 result did not support promoting F12. However, the F12 comparison is confounded by the confirmed four-column training/inference semantics defect, so this phase does not establish statistical superiority. F12 is preserved as an experimental baseline and must be re-evaluated with a corrected, preregistered contract.

## 10. What future research is required?

Use a new development/validation cycle after explicitly resolving and preregistering the aggregate-feature contract. Collect independent genuine-human sessions, varied automated sessions, cross-browser/task conditions and stronger clock provenance. Compare ML-only, statistical-only and hybrid hard/soft fusion on a new untouched validation set, with cluster-aware uncertainty, prevalence-sensitive metrics, independent group labels and same-workload exhaustive/indexed timing. Do not use Phase 4 for future model selection.

## Data-quality audit

The Phase 4 browser run wrote genuine event, ground-truth and session-feature artefacts before a reporting-only pandas tuple-key JSON serialization error. `collection_quality_report.json` records `page_errors: null`; Phase 4A does not reconstruct or fabricate those arrays. The error does not change pair predictions or detection metrics, but prevents a claim that per-page diagnostic arrays were observed.

## Deliverables

All tables, JSON audits, notebook, deterministic SVG figures and tests are under `experiments/feature_expansion/phase_4a/`. `artefact_integrity.json` records baseline hashes and the output manifest. Compatibility status is `REVIEW` because the confirmed four-column discrepancy is reported rather than hidden.
