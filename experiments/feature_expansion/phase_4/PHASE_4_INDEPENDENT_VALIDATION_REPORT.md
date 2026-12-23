# Phase 4 Independent Validation Report

## Executive result

The preregistered fresh validation was executed on 240 new local Playwright browser sessions and 28,680 unordered session pairs. The frozen F12 behavioural pair model did not generalise sufficiently on this controlled workload and does not replace the statistical temporal architecture.

The frozen statistical detector had full-workload positive pair F1 **0.2738** (TP 69, FP 165, FN 201, TN 28,245) with 510/28,680 eligible pairs. Frozen F12 exhaustive inference had positive pair F1 **0.0046** (TP 3, FP 1,018, FN 267, TN 27,392). On the identical 510-pair common eligible cohort, statistical F1 was **0.2738** and F12 F1 was **0.0220**. F12 therefore failed the preregistered meaningful-improvement and acceptable-degradation criteria.

This is evidence about controlled automated local sessions only. It is not evidence of genuine-human generalisation, malicious intent detection or production readiness.

## Freeze and protocol

The Phase 3 freeze verification passed before collection:

- Phase 3 model SHA-256 matched: `c67f2daf3d3bd639f2382bea7fdfadb42b09d6ef3aa6f70c4c54830d3244ebce`.
- F12 had 42 pair inputs, a `StandardScaler` followed by frozen Logistic Regression, and threshold 0.90.
- The exact twelve session features were `click_interval_mean_ms`, `click_interval_median_ms`, `interkey_interval_mean_ms`, `interkey_interval_median_ms`, `click_interval_sd_ms`, `click_interval_cv`, `interkey_interval_sd_ms`, `interkey_interval_cv`, `click_frequency_hz`, `typing_frequency_hz`, `scroll_frequency_hz`, and `session_duration_recovered_ms`.
- Missing F12 measurements were complete-case unavailable predictions; no imputation or retuning was introduced.
- The frozen statistical threshold was 0.85, clock eligibility was required, indexing tolerance was 100 ms, and complete-link was the frozen statistical grouping policy.
- Phase 3 count reconciliation recorded 44,551 unrestricted pairs, 8,791 behavioural and clock-eligible rows, 2,441 statistical baseline rows, 596 combined rows, 300 retained positive pairs, 523 indexed candidates and 0.6797 selected predicted-edge retention. These counts were retained as Phase 3 audit counts and were not treated as identical pair memberships.

The protocol and exact 240-session allocation were written before fresh observations. The allocation contained 40 independent and 40 coordinated sessions for each of Fast, Random and Mimic profiles, with coordinated groups of sizes 3, 5 and 10.

## Fresh collection

| Measure | Result |
|---|---:|
| Intended sessions | 240 |
| Attempted sessions | 240 |
| Accepted sessions | 240 |
| Failed sessions | 0 |
| Actual SDK event rows | 11,510 |
| Unique captured session IDs | 240 |
| Ground-truth session IDs mapped | 240 |
| Unrestricted pairs | 28,680 |
| Positive same-group pairs | 270 |

The browser payloads were captured from actual SDK requests delivered to the loopback Python backend. No event records were fabricated and no human records were substituted. An isolated one-session transport smoke diagnostic was excluded from the manifest and analysis.

The collector completed the browser run and wrote the event and ground-truth files, then encountered a reporting-only pandas tuple-key JSON serialization error. The collection quality report was recovered from the written artefacts. Per-page diagnostic arrays were not persisted before that exception, so `page_errors` is explicitly unavailable rather than assumed to be zero.

## Direct pair comparison

| Architecture | Cohort | Positive F1 | Balanced accuracy | FPR | Coverage |
|---|---|---:|---:|---:|---:|
| Statistical temporal | Full workload | 0.2738 | 0.6249 | 0.0058 | 1.78% |
| Statistical temporal + index | Full workload | 0.2738 | 0.6249 | 0.0058 | 1.78% |
| F12 pair ML | Full workload | 0.0046 | 0.4876 | 0.0358 | 100% |
| F12 pair ML + index | Full workload | 0.0220 | 0.5056 | 0.0000 | 1.78% |

On the identical common eligible cohort of 510 pairs, statistical F1 was 0.2738 and F12 indexed/exhaustive F1 was 0.0220. The common-cohort comparison is separate from the full-workload coverage result; it does not hide F12 abstentions.

The statistical detector’s session-level “any accepted pair edge” F1 was 0.5510. F12 exhaustive session-level F1 was 0.2944; indexed F12 session-level F1 was 0.0800. These are edge-derived coordination indicators, not the separate V2.2 session classifier.

## Indexing

The frozen same-run, no-timestamp-shift index produced 510 candidates from 28,680 pairs, a **98.22%** search-space reduction. It retained all 270 ground-truth positive pairs, giving candidate discovery recall **1.0000**, but it retained only 3 of 1,021 exhaustive F12 accepted edges (**0.29%**). Thus indexing preserved genuine positive pair membership in this run but did not preserve the F12 accepted-edge set. Search-space reduction must not be confused with equivalent detector output.

## Grouping

For the statistical detector, connected components had purity 0.5625, completeness 0.6988, 12 exact recovered groups and 93 false coordination assignments. Complete-link had purity 0.5800, completeness 0.6210, 10 exact recovered groups and 89 false coordination assignments.

For exhaustive F12, connected components had purity 0.1360 and completeness 0.2988; complete-link had purity 0.2823 and completeness 0.1086. No F12 grouping method exactly recovered a truth group. Indexed F12 produced only two small groups and missed 25 of 27 truth groups. Direct accepted edges and inferred group co-membership are reported separately in `group_metrics.csv`.

## Robustness

The pre-registered controlled copies were evaluated without retuning:

| Perturbation | Statistical F1 | F12 F1 |
|---|---:|---:|
| Remove 10% non-lifecycle events | 0.2811 | 0.0042 |
| ±50 ms timestamp jitter | 0.0000 | 0.0031 |
| Invalidate 10% timestamps | 0.0000 | 0.0046 |

Timestamp disruption makes the statistical detector unavailable by design because it requires verified absolute clocks. F12 remained weak on all copies. These are stress-test copies, not new observations.

## Computational performance

The corrected benchmark measured feature recovery, candidate discovery, model loading, pair feature extraction/inference, group construction and end-to-end processing with three repetitions per workload. At 240 sessions, median end-to-end time was **46.63 s**, pair feature extraction/inference was **39.89 s**, raw feature recovery was **4.57 s**, candidate discovery was **126.44 ms**, group construction was **69.81 ms**, and the traced Python peak for end-to-end processing was **3.03 MB**. Traced allocation is not total process RSS. The serialized F12 model was **6,235 bytes**. Hardware and software details are in `reports/performance_environment.json` and all rows are in `computational_performance.csv`.

## Final decision and limitations

The preregistered meaningful-improvement rule was not met: F12 common-cohort F1 was 0.0220 versus 0.2738 for statistical temporal, a difference of -0.2518. The acceptable-degradation rule was also not met. The statistical temporal architecture remains primary for this experimental framework. F12 is retained as a documented experimental baseline, not removed and not promoted.

Remaining limitations include the controlled automated workload, no genuine-human validation, limited statistical clock-eligible coverage, no prevalence estimate, no malicious-intent ground truth, and the missing per-page diagnostics noted above. A later model change or hybrid integration requires a new independent validation dataset and must not be justified by this run alone.
