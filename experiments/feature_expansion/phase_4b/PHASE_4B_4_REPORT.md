# BotPrint Phase 4B.4 — Final Development Verification and Candidate Freeze

## Result

**Phase 4B.4 status: PASS.** The final development verification gates passed and a freeze was created for fresh independent validation only. This is not a deployment release and it is not independent validation. Phase 4C was not run.

The work is isolated to `experiments/feature_expansion/phase_4b/`. Phase 1–4A artefacts, the Phase 3 frozen model, original datasets, SDK, backend and dashboard were preserved.

## Cohort and integrity boundary

- Approved development cohort: **299 sessions**, **44,551 unrestricted unordered pairs**.
- Pair labels: **300 coordinated positives**, **44,251 negatives**.
- Existing grouped OOF cohort: **8,791 pairs**; **35,760 cross-fold endpoint pairs excluded**.
- Five complete run/batch collection units were used as outer folds; the existing OOF design is leave-one-batch-out equivalent for this cohort.
- Locked 420-session validation cohort: **not opened**.
- Phase 4 observations: **not used**.
- Fresh browser sessions: **not collected**.
- Original artefact SHA-256 before/after: **unchanged; PASS**.

The evidence audit has 15/15 checks passing. Pooled OOF and mean batch summaries remain separate; batch means are not presented as independent validation.

## Candidate decision

| Role | Candidate | Decision | Scope |
| --- | --- | --- | --- |
| Primary development candidate | B — genuine F12 | Selected | Fresh independent validation only |
| Compact baseline | C — minimal symmetric F12 | Retained | Comparative baseline |
| Original reference | A — restored F38-dependent semantics | Preserved | Numerical restoration/parity reference |
| Statistical temporal detector | Existing frozen detector | Preserved | Separate comparison in future validation |
| Hybrid ML/statistical detector | Not frozen | Exploratory/unavailable | No compatible fusion contract was selected automatically |

This selection is based on executed development evidence, not a claim that B generalizes to new participants, browsers or collection conditions.

## Development predictive evidence

The B2 grouped nested OOF results were reused; they were not relabelled as final-fit performance. Both candidates used the same 8,791 eligible pair IDs.

| Candidate | TP | FP | TN | FN | Precision | Recall | Positive F1 | Balanced accuracy | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B genuine F12 | 262 | 105 | 8,386 | 38 | 0.7139 | 0.8733 | **0.7856** | 0.9305 | **0.0124** |
| C minimal F12 | 235 | 151 | 8,340 | 65 | 0.6088 | 0.7833 | 0.6851 | 0.8828 | 0.0178 |

Five held-out batch F1 values were summarized as development stability evidence:

- B: mean **0.7928**, SD **0.0559**, range **0.6982–0.8387**.
- C: mean **0.6858**, SD **0.0908**, range **0.5455–0.7925**.

## Final development refit

B and C were refit on all 299 approved development sessions and 44,551 pairs after the predeclared grouped-search selection. The final fits are not independently evaluated.

| Candidate | C | Class weight | Frozen threshold | Model bytes | Contract hash |
| --- | ---: | --- | ---: | ---: | --- |
| B genuine F12 | 10.0 | balanced | 0.85 | 7,339 | `65d02bc88af12d65cf5c614733736b0e51193e0650345a4391b3937e53937eb3` |
| C minimal F12 | 10.0 | balanced | 0.95 | 3,979 | `6bfbe4d2acbd761ccc6a4826e2c06d287a6f3e6492b0525e72868731499987b1` |

The full-fit positive prevalence is **0.006734**, versus **0.034126** in the within-fold OOF selection cohort, a difference of **−0.027392**. Class weighting and this prevalence shift can affect probability calibration; thresholds are therefore frozen operating points, not recalibrated validation estimates.

## Indexed OOF verification

The timestamp index used the frozen 100 ms tolerance, no clock shift and exact pair-ID joins against OOF rows. It produced **523 candidate pairs** from 44,551 unrestricted pairs and retained all **300 labelled positive pairs**.

| Candidate/mode | TP | FP | TN | FN | F1 | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B exhaustive | 262 | 105 | 8,386 | 38 | 0.7856 | 0.0124 |
| B indexed | 262 | 1 | 8,490 | 38 | 0.9307 | 0.0001 |
| C exhaustive | 235 | 151 | 8,340 | 65 | 0.6851 | 0.0178 |
| C indexed | 235 | 41 | 8,450 | 65 | 0.8160 | 0.0048 |

These indexed values are a membership-restricted reconstruction of the existing OOF predictions. They are not a new predictive experiment: cross-fold pairs remain unscored, and the apparent precision/F1 change is a consequence of restricting scored predictions to timestamp-indexed pairs.

## Same-workload end-to-end benchmark

The benchmark used the same 299-session workload, the same final model and threshold per candidate, and three observed end-to-end repetitions. Stage medians were not summed to claim end-to-end performance.

| Candidate | Mode | Pair count | Observed median end-to-end |
| --- | --- | ---: | ---: |
| B | Exhaustive | 44,551 | 3,359.252 ms |
| B | Indexed | 523 | 3,111.508 ms |
| C | Exhaustive | 44,551 | 3,348.834 ms |
| C | Indexed | 523 | 3,104.570 ms |

Observed indexed/exhaustive ratios were **0.9263× for B** and **0.9271× for C**, corresponding to savings of **247.745 ms** and **244.264 ms** in this local workload. This is a measured prototype result, not a production throughput claim.

## Mandatory correctness gates

All gates passed:

- Canonical feature names, ordering and hashes: PASS.
- Aggregate source dependency membership: PASS.
- Original F38-to-F12 mismatch regression: PASS; all four affected aggregates reproduce the mismatch.
- Candidate A numerical restoration: PASS; maximum absolute difference `7.275957614183426e-12` against the Phase 3 audit, with zero mask mismatches.
- Scalar/batch transformation parity: PASS for 120 B and 120 C sample pairs; maximum B difference `1.8189894035458565e-12`, C difference `0.0`.
- Pair symmetry: PASS.
- Missing and nonfinite required inputs: rejected as unavailable; no imputation.
- Incompatible feature contract: rejected.
- Model class ordering: `[0, 1]` for B and C.
- Serialization parity: zero probability and prediction mismatches.
- Threshold application: frozen `>=` operator verified.
- Original artefact integrity: PASS.
- Automated Phase 4B tests: **37/37 PASS**.

## Fresh Phase 4C protocol

`phase_4b_4/fresh_validation_protocol.md` and `.json` are frozen before new collection. The protocol targets up to **240 new automated sessions** across Fast, Random and Mimic profiles, independent and coordinated assignments, group sizes 3/5/10, synchronous/jittered schedules and hard negatives. Ground truth must come from the experimental controller. Human-generalization claims are prohibited if genuine-human observations are unavailable.

Frozen B acceptance gates are positive recall >= 0.80, positive F1 >= 0.70, FPR <= 0.05, eligible coverage >= 0.90, group completeness >= 0.80 and mean group purity >= 0.80. B indexed must retain >= 0.95 of exhaustive positive recall and lose no more than 0.05 absolute F1. These criteria are preregistered research gates, not production guarantees.

## Deliverables

- `phase_4b_4_candidate_freeze.json`
- `phase_4b_4/fresh_validation_protocol.md` and `.json`
- `models/phase_4b_4/B_genuine_F12.joblib`
- `models/phase_4b_4/C_minimal_abs.joblib`
- `phase_4b_4_indexed_oof_comparison.csv`
- `phase_4b_4_end_to_end_comparison.csv` and repetitions
- `phase_4b_4_final_parity.json`
- `reports/phase_4b_4_artefact_integrity.json`
- `reports/phase_4b_4_evidence_audit.json`
- `reports/phase_4b_4_leakage_audit.json`
- `Phase_4B_Contract_Correction.ipynb` and executed HTML
- `PHASE_4B_4_REPORT.md` and `PHASE_4B_FINAL_REPORT.md`
- automated tests under `tests/`

Phase 4B.4 is complete. Phase 4C/fresh independent validation remains separately scoped and was not started automatically.
