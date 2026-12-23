# BotPrint Phase 4B.3 — Computational Benchmarking and Cross-Batch Verification

## Result

**Phase 4B.3 status: PASS.** The measurements below are executed development-cohort measurements. They do not promote a model, open the locked validation cohort, or complete Phase 4C.

The Phase 4B.2 OOF evaluation is mathematically equivalent to leave-one-batch-out for this approved cohort: each of the five outer folds holds out exactly one complete `run_id`/`batch_id` collection unit. The existing OOF predictions were reused for batch results; the predictive experiment was not rerun and is not claimed as independent evidence.

## Execution and integrity

- Approved sessions: **299**; unrestricted pairs: **44,551**.
- Phase 4 observations used: **no**.
- Locked 420-session validation cohort opened: **no**.
- Cross-fold pairs not scored by Phase 4B.2: **35,760**.
- Raw-event-to-session parity: **PASS**, 299/299 sessions, zero F12/F38 mismatch rows at the declared tolerance.
- Original-artifact SHA-256 before/after: **PASS**, unchanged.
- New automated regression suite plus Phase 4B.1/4B.2 tests: **29/29 passed**.
- Full orchestrator runtime: **106.3 seconds** on the recorded local environment.

Commands executed:

```text
.venv/bin/python experiments/feature_expansion/phase_4b/computational_benchmark.py
.venv/bin/python experiments/feature_expansion/phase_4b/cross_batch_verification.py
.venv/bin/python experiments/feature_expansion/phase_4b/feature_extraction_benchmark.py
.venv/bin/python experiments/feature_expansion/phase_4b/indexing_compatibility_benchmark.py
.venv/bin/python experiments/feature_expansion/phase_4b/grouping_benchmark.py
.venv/bin/python -m unittest discover -s experiments/feature_expansion/phase_4b/tests -v
```

The protocol was written before timing. Standard stages used three warm-ups and five measured repetitions. The full 299-session Python pair stages used one warm-up and three measured repetitions because five repetitions were not practical; this exception is recorded in the protocol and each result carries `measurement_class=heavy_full_cohort`.

## Cross-batch results

The per-batch rows are in `phase_4b_3_cross_batch_results.csv`. B and C used the same 1,711/1,770-pair fold cohorts.

| Candidate | Batch-level F1 mean ± SD | Range | Recall mean | FPR mean |
| --- | ---: | ---: | ---: | ---: |
| B genuine F12 | **0.7928 ± 0.0559** | 0.6982–0.8387 | 0.8733 | 0.0123 |
| C minimal F12 | **0.6858 ± 0.0908** | 0.5455–0.7925 | 0.7833 | 0.0178 |

All five held-out batches had zero train/test session overlap. The B2 outer-fold structure therefore satisfies leave-one-batch-out semantics for this cohort, but it remains development-only grouped OOF evidence, not fresh independent validation.

## Feature dependencies and extraction cost

The dependency registry is recorded in `phase_4b_3_feature_dependency_registry.csv` and `reports/phase_4b_3_feature_parity.json`; the existing canonical contracts remain unchanged:

- Candidate A: 38 raw/session source features; 42 pair inputs. The measured A extractor is the shared `recover_session` implementation, which computes the complete recovered feature set before F38 selection.
- Candidate B: isolated F12 raw extractor; 12 source features and 42 pair inputs.
- Candidate C: the same isolated F12 raw extractor; 12 source features and exactly 12 absolute-difference pair inputs.

For the full 299-session workload, median session extraction was:

| Extractor | Median ms |
| --- | ---: |
| A shared F38 recovery | 6,973.4 |
| B isolated F12 recovery | 1,698.9 |
| C isolated F12 recovery | 1,772.9 |

Thus B is approximately **4.10× faster** than the shared A extraction boundary in this run. B and C have the same raw extraction dependency; C is not claimed to be cheaper at raw event extraction merely because its pair representation is smaller.

## Computational performance

Full 299-session median timings are in `phase_4b_3_computational_performance.csv` and use the Phase 4B.3 batch implementation of the unchanged scalar contract formulas. Representative values:

| Candidate | Pair construction/transform | Exhaustive batch end-to-end | Raw-event end-to-end |
| --- | ---: | ---: | ---: |
| A F38 restored | 158.9 ms | 165.2 ms | 7,237.2 ms |
| B genuine F12 | 98.4 ms | 104.5 ms | 1,815.5 ms |
| C minimal abs | 90.1 ms | 93.2 ms | 1,797.4 ms |

B’s full pair transformation cost was about **9.2%** higher than C’s in this benchmark, while B had the better Phase 4B.2 positive F1 (**0.7856 vs 0.6851**). The B model artifacts were 6,955 bytes per fold; C artifacts were 3,595 bytes per fold; A’s frozen model was 6,235 bytes. The model-size table contains all five B and five C fold files.

The dominant end-to-end stage is raw event/session recovery, not logistic probability or threshold application. This result is specific to the measured local Python implementation and workload; it is not a production throughput claim.

## Timestamp indexing compatibility

The existing timestamp candidate discovery algorithm was benchmarked with the frozen **100 ms** tolerance and no clock shifts. It produced **523 indexed candidates** from 44,551 exhaustive pairs, a **98.826% search-space reduction**. All 300 labelled positive OOF pairs were retained, giving **1.000 positive candidate recall**.

For the already scored within-fold OOF cohort, indexed membership retained 263/367 B accepted edges and 276/386 C accepted edges. These are membership-retention results, not a new predictive evaluation; cross-fold endpoint pairs were intentionally not scored. The frozen statistical temporal audit retained 117/117 accepted edges under the same indexed membership check.

The current Python indexed implementation was slower than the set-based exhaustive constructor in this microbenchmark: exhaustive median **22.96 ms**, indexed median **142.33 ms**, measured speed ratio **0.161×**. Therefore indexing reduces the pair search space but has not yet demonstrated runtime speedup in this implementation. A production claim would require a separately optimized index and a larger repeated workload.

## Grouping performance

The existing grouping policies were measured on already accepted edge sets, without changing thresholds or creating new predictions. For B, connected components took **2.99 ms** and complete-link grouping **34.85 ms**. For C, connected components took **3.82 ms** and complete-link grouping **75.73 ms**. The frozen statistical edge set took **2.04 ms** for connected components and **10.76 ms** for complete-link. Complete-link is materially more expensive and its cost rose with the larger C accepted edge set in this run.

## Interpretation and limitations

1. The corrected B candidate remains the better development candidate on the identical Phase 4B.2 OOF cohort, while C has smaller serialized models and slightly lower pair-transform cost.
2. The largest cost is feature recovery from raw events. Isolated F12 extraction substantially reduces that cost for B/C; pair-representation reduction alone does not change the raw dependency.
3. Timestamp indexing is compatible with the frozen 100 ms rule and retained all labelled positives in the scored OOF cohort, but the current implementation did not produce a runtime speedup.
4. B/C grouping and indexing comparisons are development/OOF diagnostics. They do not establish generalization to new participants, new browsers, or unseen collection conditions.
5. No final candidate freeze was created. No model was retrained in Phase 4B.3, no historical dataset was modified, and no dashboard/backend integration was performed.

## Deliverables

Implemented runners: `computational_benchmark.py`, `feature_extraction_benchmark.py`, `cross_batch_verification.py`, `indexing_compatibility_benchmark.py`, `grouping_benchmark.py`, and shared `phase4b3_common.py`.

Generated reports and tables:

- `reports/phase_4b_3_benchmark_protocol.json`
- `reports/phase_4b_3_performance_environment.json`
- `reports/phase_4b_3_batch_equivalence.json`
- `reports/phase_4b_3_feature_parity.json`
- `reports/phase_4b_3_execution.json`
- `reports/phase_4b_3_artefact_integrity.json`
- all `phase_4b_3_*.csv` tables and `figures/phase_4b_3/`
- new tests under `tests/`

Phase 4B.3 is complete. Phase 4B.4/fresh independent validation remains separately scoped and was not started automatically.
