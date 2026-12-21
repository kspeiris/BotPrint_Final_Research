# BotPrint Final Research Evaluation

This report evaluates frozen BotPrint candidates on the new automated browser workload. It does not include genuine human observations and therefore does not claim independent Human-versus-Bot generalization or a complete three-class validation.

## Validation integrity

- Assigned sessions: 180; finished: 180; events: 3599
- Primary evaluation ready: True
- Candidate freeze: final-candidate-freeze-v1; production enabled: False
- Ground truth was kept in the manifest and was not sent to the SDK, feature extractor or detector.
- Final methods used fixed development thresholds; no final-test tuning was performed.

## Method comparison

| Method | Direct pair F1 | Connected session F1 | Candidate reduction |
|---|---:|---:|---:|
| statistical_temporal | 0.6403 | 0.7190 | 84.15% |
| hard_hybrid | 0.5523 | 0.6419 | 84.15% |
| soft_hybrid | 0.5561 | 0.6556 | 84.15% |

The indexed path assigns zero score to non-candidate pairs during evaluation, so candidate misses are retained as false negatives. The exhaustive path is the reference implementation.

Indexed inference considered 2,554 of 16,110 pairs (84.15% reduction), retained 100% of final ground-truth coordinated pairs as candidates, and produced identical thresholded detection metrics to exhaustive inference for all three primary methods. No exhaustive non-candidate edge exceeded its frozen operating threshold.

The median complete pair-processing pipeline was 28,270 ms exhaustive versus 5,066 ms indexed (5.58× lower). Median traced peak memory was 24.26 MB versus 4.94 MB. Candidate discovery itself took 37.86 ms median in the indexed path; this cost is included in the complete indexed pipeline measurement.

Connected graph session F1 was 0.7190 for statistical-only, 0.6419 for hard hybrid and 0.6556 for soft hybrid. The conservative density policy reduced session F1 to 0.4308, 0.3529 and 0.3968 respectively, while complete-link gave 0.7411, 0.6700 and 0.6554. These are not three-class human validation results.

## Human-data limitation

The final workload contains independent and coordinated automated browser sessions only. Existing historical genuine-human results remain separate development/historical evidence. Genuine-human false-alarm rate and unseen-human Human-versus-Bot generalization are unavailable here.

The frozen V2.2 session baseline predicted 131 sessions as `Individual Bot` and 49 as `Human`, with zero `Coordinated Bot` predictions. Its coordinated-session recall on this workload was 0.0. This is reported as a limitation of the session-level ML baseline, not as evidence that the model is a coordination detector.

## Lightweight performance

The complete pipeline measurements are in `performance.json`. They separate candidate discovery, V3.1 feature extraction, statistical scoring, graph construction and total processing. SDK/browser collection delivery is reported in `collection_summary.json`; it is not conflated with backend coordination latency.

## Research decision

No automatic production decision is made. The final architecture must be selected from the untouched results, failure cases and resource measurements. Production remains disabled.
