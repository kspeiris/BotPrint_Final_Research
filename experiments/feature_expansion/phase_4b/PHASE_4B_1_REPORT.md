# BotPrint Phase 4B.1 — Canonical Feature Contract and Candidate A Restoration

## Result

**Phase 4B.1 completion gates: PASS.** This result covers contract correction and restoration of Candidate A only. Candidate B/C were not trained, selected, frozen, or validated in this task.

The approved development cohort contained 299 sessions and 44,551 pairs. The locked 420-session validation cohort was not opened, and no fresh validation data was collected.

## Corrective implementation

`canonical_feature_transform.py` now contains one explicit, hashable transformation implementation for all three planned representations:

| Candidate | Session source | Representation | Pair inputs |
| --- | --- | --- | ---: |
| A — `A_F38_restored` | F38 (38 measurements) | Phase 3 semantics: transform F38, then select the frozen F12-labelled columns | 42 |
| B — `B_genuine_F12` | F12 (12 measurements) | Full symmetric F12 transforms and F12-derived aggregates | 42 |
| C — `C_minimal_abs` | F12 (12 measurements) | Symmetric absolute differences only | 12 |

The Candidate A aggregate dependencies are explicitly recorded. Its Euclidean distance, Manhattan distance, cosine similarity and scroll similarity use their original F38 source membership. Candidate B derives all of its values from F12 only. Missing values are never imputed; absent source columns or incompatible contracts are rejected.

The generated contract hashes are:

- A: `1140d3bbf000c5cdf6a347e1d7404f4db8a9b453ef71f87653b6944bd65518a3`
- B: `65d02bc88af12d65cf5c614733736b0e51193e0650345a4391b3937e53937eb3`
- C: `6bfbe4d2acbd761ccc6a4826e2c06d287a6f3e6492b0525e72868731499987b1`

## Candidate A numerical restoration

The unchanged Phase 3 pair audit was compared against the canonical Candidate A transform for all 42 model inputs across all 44,551 pairs:

- Comparable values: 1,871,142
- Unavailable reference values: 0
- Missing-mask mismatches: 0
- Values outside `absolute <= 1e-9` and `relative <= 1e-12`: 0
- Maximum absolute difference: `7.275957614183426e-12`
- Maximum relative difference: `9.410958878636906e-13`

Rebuilding the pair table directly from the original Phase 3 F38 source also matched the audit under the same tolerances. This verifies that Candidate A restores the actual Phase 3 training semantics; it is not a new predictive evaluation.

## Frozen model parity

The unchanged serialized Phase 3 model was loaded from `phase_3/models/selected_pair_candidate.joblib`. Its SHA-256 remained:

`c67f2daf3d3bd639f2382bea7fdfadb42b09d6ef3aa6f70c4c54830d3244ebce`

Feature order, class order `[0, 1]`, and the original threshold `0.90` were verified. Running the frozen scaler and model on the canonical Candidate A matrix produced:

- Scaler mismatch values: 0; maximum absolute difference `1.9984014443252818e-15`
- Decision-score mismatch values: 0; maximum absolute difference `1.4210854715202004e-13`
- Class-1 probability mismatch values: 0; maximum absolute difference `2.842170943040401e-14`
- Threshold prediction mismatches: 0
- Positive predictions in both paths: 744

## Regression reproduction of the defect

The genuine F12 transform was compared with restored Candidate A on the same 44,551 approved pairs. The original F38-to-F12 mismatch is reproduced in all four affected aggregates:

| Aggregate | Mismatching pairs | Maximum absolute difference |
| --- | ---: | ---: |
| Euclidean distance | 44,551 | 14,665.295125647286 |
| Manhattan distance | 44,551 | 26,508.927715842576 |
| Cosine similarity | 44,551 | 0.4288171651465341 |
| Scroll similarity | 44,551 | 0.11248783893832515 |

This confirms the Phase 4A diagnosis. It does not imply that the corrected F12-only representation will perform better; that requires the later controlled B/C experiments.

## Tests and integrity

Executed:

```text
.venv/bin/python experiments/feature_expansion/phase_4b/restored_original_inference.py
.venv/bin/python -m unittest discover -s experiments/feature_expansion/phase_4b/tests -v
```

The Phase 4B.1 suite passed **12/12 tests**. It covers ordering, dependency membership, pair symmetry, missing-value propagation, hash rejection, class ordering, threshold application, serialization order, F38-to-F12 mismatch reproduction, golden fixtures and the full Candidate A parity report.

The SHA-256 values of the original Phase 2A/2B inputs, Phase 3 pair audit, Phase 3 freeze and Phase 3 model were identical before and after execution. The detailed before/after values are in `artefact_integrity_phase_4b_1.json`.

There is no approved development observation with a missing F38 measurement: all 299 sessions are complete for F38. Therefore the `missing` golden-fixture category is explicitly marked unavailable rather than fabricated. Missing behavior is tested with a clearly non-observed mutation in the regression suite.

## Provisional artefacts and next action

The earlier partial Phase 4B runner generated Candidate B/C metrics, a candidate freeze and related files before this contract correction. Those files remain untouched but are explicitly **invalid for promotion** because the earlier runner had known protocol defects. No Candidate B/C numerical result is reported here.

Phase 4B.1 is complete. The next action, only when authorized, is the separate controlled Candidate B/C experiment; this task does not proceed to Phase 4C or model integration.
