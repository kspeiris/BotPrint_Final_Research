# Phase 2B Experimental Report

## Execution status

Completed from actual Phase 2A canonical features using grouped outer CV and grouped inner tuning. All outputs are experimental and isolated; no frozen model, SDK, dashboard, backend or coordination engine was changed.

## Pre-training verification

- Source-scoped records: 649; canonical records: 497; eligible development sessions: 359.
- Eligible roles: {'coordinated_bot': 160, 'human': 23, 'independent_bot': 176}.
- Processed accepted bot inventory: 300; Phase 2A source-scoped eligible bots: 336; Track B V3.1/V4 rows used: 299.
- Overlap reconciliation: 70 exact + 80 prefix = 150 non-conflicting duplicate relations; 1 conflict gives 151 total reported relations.
- Validation lock: 420 session IDs and 420 event digests; matched source records: 0.
- No identifier, metadata or quality indicator entered predictive inputs; missing observations remained missing and were handled by complete-case cohorts.

## Evaluated cohorts

- Track A common cohort: 356 sessions; configuration-specific rows are also recorded for all F04/F08/F12 configurations.
- Track B common cohort: 299 sessions; configuration-specific rows are also recorded for all eight approved configurations.
- Model comparison rows: 176 (88 common-cohort and 88 configuration-specific); pooled OOF rows: 55360.

## Main common-cohort results

track configuration              algorithm  balanced_accuracy  macro_f1  positive_recall  false_positive_rate  complete_case_sessions
    A           F04          decision_tree             1.0000   1.00000         1.000000             0.000000                     356
    B           F38 hist_gradient_boosting             0.9466   0.94644         0.913333             0.020134                     299

## Feature-group answers

- Best Track B result: F38 + hist_gradient_boosting balanced accuracy 0.9466, coordinated-bot recall 0.9133, FPR 0.0201.
- Logistic common-cohort baseline-to-expanded comparison: F04 balanced accuracy 0.8796, recall 0.8800, FPR 0.1208; F38 balanced accuracy 0.9465, recall 0.9400, FPR 0.0470.
- Mouse speed: F04+mouse-speed balanced accuracy 0.8996; F38-minus-mouse-speed 0.9532, versus F38 0.9465. This does not show a necessary independent gain.
- Corrected acceleration: F04+acceleration balanced accuracy 0.8795; F38-minus-acceleration 0.9633. Removing it increased the matched-cohort score, so it is not supported as a standalone improvement.
- Scroll speed: F04+scroll-speed balanced accuracy 0.9130; F38-minus-scrolling 0.9465. It helps the small F04 addition experiment but is redundant within F38 on this cohort.
- Leave-one-batch-out mean/min/max balanced accuracy: F04 0.7864/0.7333/0.8489; F38 0.8866/0.7667/0.9661. Batch performance is not uniform.
- All group conclusions remain exploratory and are not based on importance alone.

## Computational evaluation

`computational_performance.csv` reports candidate training duration, peak traced Python allocation, serialized size, save/load time, warm single-session latency and 5/20/50/100-session batch latency. The read-only frozen V2.2 reference benchmark has 362323 serialized bytes and median single-session latency 4.1431 ms if available. `feature_extraction_benchmark.csv` separates actual raw V3.1/V4 recovery timing from feature-matrix materialisation and model inference.

## Recommendation

The expanded features provide an exploratory signal for the independent-versus-coordinated bot development cohort, but the available data do not justify replacing the frozen V2.2 model. Keep F04 as the compact baseline and retain F38/selected expanded candidates as Phase 3 experimental candidates only after fresh independent validation. Track A remains non-generalising because participant-wise human independence is unavailable. Session-level classification and similarity do not establish cross-session coordination.

All preserved-artifact checks passed: `True`; frozen model modified: `False`.
