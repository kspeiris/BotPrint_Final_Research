# Phase 4B completion audit (resume checkpoint)

## Initial state inspected

Only `README.md`, `canonical_feature_transform.py`, and `phase_4b_runner.py` existed. No tests, notebook, golden fixtures, parity report, benchmark table, complete dependency registry, or completion report existed. The runner had a `pass` in its C search loop, did not tune C, did not implement leave-one-batch-out, duplicated candidate comparison as “common cohort”, omitted A numerical/prediction parity, and wrote a model freeze before mandatory checks. Its F12 transform was a separate implementation rather than an enforced shared contract. Therefore its generated outputs are provisional and must not be interpreted as verified.

## Experiments actually executed before this audit

The partial runner was executed once against the development-only Phase 2A cohort. It produced 299 sessions, 44,551 pairs and 10 fold rows, but the above protocol defects make its candidate results and freeze unverified. Those outputs are not accepted as Phase 4B results.

## Source-level finding

Phase 3 forms the pair table from the F38 feature membership, then selects 42 F12-named columns. Euclidean distance, Manhattan distance, cosine similarity and scroll similarity therefore use F38 source values. Phase 4 inference rebuilt these columns using F12 values. Candidate A must use the F38 source vector to restore the frozen feature semantics. Candidate B must build every derived value from the twelve F12 session measurements; Candidate C uses only their symmetric absolute differences.

## Remaining gates

Canonical train/serve parity; A exact input and model-score comparison; real grouped inner C selection and threshold selection; common eligibility cohort; leave-one-batch-out where estimable; dependency and coverage report; repeated timing/RSS-traced benchmark; golden fixture and serialization tests; executed notebook and relevant suites; checksum before/after; freeze only after all required gates pass.
