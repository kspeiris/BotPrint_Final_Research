# BotPrint Phase 4B — Consolidated Final Development Report

## Final status

**Phase 4B.1, 4B.2, 4B.3 and 4B.4: PASS.** Phase 4B now has a verified canonical contract, corrected development experiments, measured computational benchmarks, final development-only B/C artefacts and a preregistered fresh-validation protocol.

This report does not claim independent validation, human generalization, production readiness or dashboard/backend integration.

## Phase summary

| Phase | Completed result |
| --- | --- |
| 4B.1 | Reproduced the F38-to-F12 aggregate mismatch; restored A with original F38 semantics; verified contract hashes and numerical equivalence. |
| 4B.2 | Executed grouped nested OOF comparison of genuine F12 B and minimal symmetric F12 C on an identical common cohort. |
| 4B.3 | Executed leave-one-batch-out-equivalent reporting, feature/dependency audit, extraction benchmark, indexing compatibility and grouping benchmark. |
| 4B.4 | Verified exact indexed OOF joins, measured observed end-to-end indexing, refit B/C on development data, passed parity/integrity gates, froze validation artefacts and preregistered Phase 4C. |

## Final architecture decision for future validation

- **B genuine F12** is the primary development candidate.
- **C minimal symmetric F12** is the compact comparison baseline.
- **A restored F38-dependent** remains the original-semantics reference and is not assigned a new comparable OOF score in this phase.
- The existing statistical temporal detector remains a separate method.
- No hybrid ML/statistical fusion was frozen; it remains exploratory because no compatible fusion contract was selected automatically.

The decision is evidence-based within the approved development cohort and must be revisited after fresh independent data.

## Key numerical evidence

On the identical 8,791-pair grouped OOF cohort:

| Candidate | Positive F1 | Recall | FPR | Batch F1 mean ± SD |
| --- | ---: | ---: | ---: | ---: |
| B genuine F12 | **0.7856** | **0.8733** | **0.0124** | **0.7928 ± 0.0559** |
| C minimal F12 | 0.6851 | 0.7833 | 0.0178 | 0.6858 ± 0.0908 |

B is therefore the better development candidate on the executed common-cohort evidence. This does not guarantee future performance.

## Correctness and scientific controls

The feature contracts are hash-bound and include source membership, input ordering, pair representation and missing-value policy. B and C both use an isolated F12 extractor; C uses exactly 12 absolute-difference inputs. A uses restored Phase 3 F38-dependent semantics and the unchanged Phase 3 model.

No locked validation sessions or Phase 4 observations were used for fitting, threshold selection or candidate selection. No fresh validation data was collected. The original artefact checksum snapshot is unchanged. Final refits are explicitly labelled not independently evaluated, and class-weighted probabilities are accompanied by a prevalence/calibration caveat.

## Performance evidence

On the same 299-session workload, observed end-to-end medians were:

- B exhaustive: 3,359.252 ms; B indexed: 3,111.508 ms.
- C exhaustive: 3,348.834 ms; C indexed: 3,104.570 ms.

The index reduced the candidate pair set from 44,551 to 523 and measured savings of about 247.745 ms for B and 244.264 ms for C in this implementation. Stage medians were not added together to form these end-to-end values.

## Verification and regression results

- Phase 4B tests: **37/37 PASS**.
- Phase 2A, 2B, 3, 4, 4A and feature-recovery tests: **47/47 PASS**.
- Research Engine regression suite: **54/54 PASS**, including loopback HTTP service tests.
- Notebook executed successfully and HTML generated.
- Final evidence audit: **15/15 checks PASS**.
- Final parity and freeze verification: **PASS**.
- Original artefact integrity before/after: **PASS**.

## Boundary of this report

The final freeze is `frozen_for_fresh_independent_validation_not_for_deployment`. It is not a deployment model and it must not be used to infer labels for the old validation cohort. Phase 4C must use new run/session IDs, controller-generated ground truth and the frozen protocol without post-opening threshold or architecture changes. If the planned human observations are unavailable, the conclusions must remain restricted to automated-session coordination discrimination.

Phase 4C was not run automatically.
