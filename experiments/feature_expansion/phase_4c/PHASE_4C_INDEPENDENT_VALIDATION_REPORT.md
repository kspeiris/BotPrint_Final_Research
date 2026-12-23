# BotPrint Phase 4C — Fresh Independent Validation Report

## Final status

**Experimental execution complete; no candidate promoted.** The frozen validation protocol was operationalised, 240 new automated browser sessions were collected through the real SDK, all 240 were eligible, the full 28,680-pair universe was evaluated, repeated computational measurements were recorded, the notebook was executed, and regression/integrity checks passed.

Candidate B does **not** satisfy the frozen independent-validation gates. Candidate C and the statistical temporal comparator are descriptive alternatives only. Candidate A is reported as the restored original-semantics reference. No model was retrained, recalibrated or retuned, and no new hybrid detector was introduced.

## Scope and controls

The authoritative Phase 4B.4 freeze was checked before collection. The freeze status was `frozen_for_fresh_independent_validation_not_for_deployment`. Candidate B and C contract hashes, model hashes, thresholds, class ordering, golden predictions, scalar/batch parity, missing-value abstention, pair symmetry, source hashes, statistical settings and the 100 ms timestamp index were verified in `reports/pre_collection_verification.json` and `reports/feature_contract_verification.json`.

The fresh snapshot is isolated under this directory. Controller assignments are in `validation_ground_truth.csv` and `data/controller_assignments.json`; raw SDK events are in `data/raw_sdk_events.jsonl`. Ground-truth fields are not present in the raw event records or inference inputs. The locked 420-session cohort and Phase 4 observations were not opened. The original artefact checksum report is unchanged (`reports/artefact_integrity.json`).

## Fresh collection

| Quantity | Measured value |
| --- | ---: |
| Planned sessions | 240 |
| Attempted sessions | 240 |
| Completed browser sessions | 240 |
| Eligible sessions | 240 |
| Excluded sessions | 0 |
| Accepted SDK events | 15,057 |
| Unique event IDs | 15,057 |
| Lifecycle-valid sessions | 240 |
| Timestamp-valid sessions | 240 |

The allocation was balanced across Fast, Random and Mimic profiles: 40 independent and 40 coordinated sessions per profile. Each profile used five groups of size 3, one group of size 5 and two groups of size 10, with synchronous and 120 ms jittered schedules. Independent controls included behaviourally similar, accidental-overlap and mixed-profile hard-negative conditions.

## Pair universe

The 240 completed sessions produce `240 × 239 / 2 = 28,680` unordered pairs. Controller truth contains 345 positive same-group pairs and 28,335 negative pairs. All pair-level metrics below use the full universe for exhaustive evaluation; indexed exclusions remain explicit misses in the full-universe rows.

## Pair-level results

The frozen thresholds were B = 0.85, C = 0.95 and A = 0.90. The statistical detector used its existing 0.85 threshold and clock policy.

| Architecture | Mode | TP | FP | TN | FN | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A restored F38 | Exhaustive | 0 | 0 | 28,335 | 345 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.6948 | 0.0308 |
| B genuine F12 | Exhaustive | 0 | 0 | 28,335 | 345 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5812 | 0.0266 |
| B genuine F12 | Indexed | 0 | 0 | 28,335 | 345 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | n/a |
| C minimal F12 | Exhaustive | 43 | 1,136 | 27,199 | 302 | 0.0365 | 0.1246 | 0.0564 | 0.0401 | 0.8166 | 0.0343 |
| C minimal F12 | Indexed | 43 | 77 | 28,258 | 302 | 0.3583 | 0.1246 | 0.1849 | 0.0027 | n/a | n/a |
| Statistical temporal | Exhaustive | 33 | 12 | 28,323 | 312 | 0.7333 | 0.0957 | 0.1692 | 0.0004 | 0.9560 | 0.4260 |
| Statistical temporal | Indexed | 33 | 12 | 28,323 | 312 | 0.7333 | 0.0957 | 0.1692 | 0.0004 | n/a | n/a |

Indexed ranking metrics are intentionally unavailable because excluded pairs do not receive fabricated probability scores. Candidate C's indexed precision/F1 improvement is accompanied by the same low full-universe recall and a reduction in retained accepted edges; it is not evidence of a promoted detector.

## Candidate B acceptance gates

The thresholds were frozen before collection and were not changed after the results were opened.

| Gate | Required | Actual | Result |
| --- | ---: | ---: | --- |
| Positive recall | ≥ 0.80 | 0.0000 | FAIL |
| Positive F1 | ≥ 0.70 | 0.0000 | FAIL |
| FPR | ≤ 0.05 | 0.0000 | PASS |
| Eligible coverage | ≥ 0.90 | 1.0000 | PASS |
| Indexed recall retention | ≥ 0.95 | 0.0000 conservatively | FAIL |
| Indexed absolute F1 loss | ≤ 0.05 | 0.0000 | PASS |
| Complete-link group completeness | ≥ 0.80 | 0.0000 | FAIL |
| Mean complete-link group purity | ≥ 0.80 | 0.0000 | FAIL |

The indexed B candidate discovery index retained all 345 genuine positive pairs (`positive_candidate_recall = 1.0`) and reduced the candidate set from 28,680 to 885 pairs. However, exhaustive B accepted no edges, so the protocol's retention comparison has no positive accepted-edge denominator; the implementation records the conservative failed retention value rather than presenting a trivial pass.

## Session-level results

Session-level coordination evidence is separate from the V2.2 human-versus-bot classifier. On the automated validation sessions, exhaustive results were:

| Architecture | Precision | Recall | F1 | Session FPR | Session FNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| A restored F38 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| B genuine F12 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| C minimal F12 | 0.4868 | 0.9250 | 0.6379 | 0.9750 | 0.0750 |
| Statistical temporal | 0.5000 | 0.1750 | 0.2593 | 0.1750 | 0.8250 |

These values must not be interpreted as human-versus-bot or human-generalisation results.

## Coordination groups

Complete-link grouping was retained as the primary declared grouping policy; connected-components results are also stored in `group_level_results.csv`. Exhaustive complete-link results were:

| Architecture | True groups | Predicted groups | Purity | Completeness | False merges | False splits | Pairwise group F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A restored F38 | 24 | 0 | 0.0000 | 0.0000 | 0 | 24 | 0.0000 |
| B genuine F12 | 24 | 0 | 0.0000 | 0.0000 | 0 | 24 | 0.0000 |
| C minimal F12 | 24 | 54 | 0.3388 | 0.3708 | 24 | 24 | 0.0603 |
| Statistical temporal | 24 | 16 | 0.3750 | 0.1681 | 0 | 22 | 0.1654 |

No unrecovered group was removed from these calculations.

## Profile, timing and negative categories

The exact diagnostic breakdowns are in `profile_level_results.csv`, `timing_condition_results.csv` and `negative_pair_category_results.csv`. They preserve profile pairs, synchronous/jittered timing conditions and the three negative categories. For example, B produced zero false-positive edges in every exhaustive negative category because it produced zero accepted edges overall. C produced 1,136 exhaustive false positives: 263 across different coordination groups, 611 in independent–coordinated pairs and 262 in independent–independent pairs. Statistical temporal produced 12 exhaustive false positives, all in the independent–independent category.

## Computational benchmark

The same 240-session raw snapshot and frozen artefacts were used for all runs. Each condition used one warm-up and three measured repetitions. Stage timings were measured separately; stage medians were not summed as an end-to-end claim.

| Candidate | Mode | Candidate pairs | Median observed end-to-end | P95 observed end-to-end |
| --- | --- | ---: | ---: | ---: |
| B genuine F12 | Exhaustive | 28,680 | 1,792.36 ms | 1,810.79 ms |
| B genuine F12 | Indexed | 885 | 1,436.76 ms | 1,439.17 ms |
| C minimal F12 | Exhaustive | 28,680 | 1,814.01 ms | 1,815.03 ms |
| C minimal F12 | Indexed | 885 | 1,441.42 ms | 1,441.78 ms |

The indexed candidate set is 96.9142% smaller. That search-space reduction is not itself claimed as a runtime speedup; the whole-pipeline measurements above are the reported runtime evidence. Median peak traced Python allocation was approximately 72.93 MB for B exhaustive, 30.09 MB for B indexed, 57.75 MB for C exhaustive and 29.63 MB for C indexed. Serialized model sizes were 7,339 bytes for B and 3,979 bytes for C.

Stage-level rows, individual repetitions, environment and RSS values are in `computational_performance.csv`, `benchmark_repetitions.csv` and `reports/performance_environment.json`.

The full indexing comparison was:

| Architecture | Indexed pairs | Search reduction | Positive candidate recall | Accepted-edge retention | Positive pairs excluded |
| --- | ---: | ---: | ---: | ---: | ---: |
| B genuine F12 | 885 | 0.9691 | 1.0000 | 1.0000* | 0 |
| C minimal F12 | 885 | 0.9691 | 1.0000 | 0.1018 | 0 |
| Statistical temporal | 885 | 0.9691 | 1.0000 | 1.0000 | 0 |

`*` B's accepted-edge retention is mathematically trivial because exhaustive B accepted zero edges; it is not evidence that indexed B retained useful detections.

## Robustness

`validation_robustness.py` executed and wrote `robustness_results.csv`. Its result is explicitly `NOT_EXECUTED`: the authoritative frozen Phase 4B.4 protocol defines collection-quality handling but does not define a named event-loss, timestamp-jitter, invalid-timestamp or missing-measurement perturbation set. No artificial stress copies, post-hoc timestamp shifts or new browser sessions were invented. This is the exact incomplete component/boundary:

- Incomplete/not applicable component: protocol-defined perturbation robustness experiments.
- Blocker: no named perturbation conditions or acceptance treatment exists in the frozen protocol.
- Required next action: if robustness stress testing is required, preregister a separate protocol before a separate phase; do not alter this validation or tune on its results.

## Integrity and regression verification

| Verification | Result |
| --- | --- |
| Phase 4C tests | 8/8 PASS |
| Phase 4B tests | 37/37 PASS |
| Phase 2A + 2B + 3 + 4 + 4A + feature recovery | 47/47 PASS |
| Research Engine suite | 54/54 PASS |
| Pre-collection contract/model verification | PASS |
| Dataset quality and leakage audit | PASS |
| Original artefact checksum before/after | PASS, unchanged |
| Notebook execution | PASS, 20 cells / 10 code cells, zero errors |
| HTML export and actual figures | PASS |

The full command record is in `reports/validation_execution.json`. The executed notebook is `Phase_4C_Independent_Validation.ipynb`, with the HTML export next to it and measured figures under `figures/`.

## Final decision and limitations

The correct frozen-protocol decision is **no corrected candidate qualifies under the Phase 4C acceptance rules**. B satisfies only the FPR and coverage gates. C is a comparative baseline, not a qualifying replacement. The statistical detector has the strongest precision and ROC-AUC among the evaluated comparators but has low recall and is not substituted for ML. A remains a zero-positive reference on this fresh workload.

The result is restricted to automated-session coordination discrimination. No genuine-human sessions were collected, so there is no human generalisation claim. The models are not deployment artefacts, the local measurements are not production scalability evidence, and no SDK/backend/dashboard integration was changed. Phase 5 was not started automatically.
