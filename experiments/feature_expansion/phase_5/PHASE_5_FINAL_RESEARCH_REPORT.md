# BotPrint Phase 5 — Final Research Consolidation and Prototype Finalisation

## Final decision

Phase 5 consolidates the completed research record and local prototype. The final decision is **no corrected coordination candidate is promoted**. Candidate B genuine F12, Candidate C minimal F12, Candidate A restored F38, and the statistical temporal detector remain explicitly scoped research artefacts or comparators. No model was retrained, retuned, recalibrated, or selected using Phase 4C results, and no new validation data was collected in Phase 5.

The final architecture is a functional local prototype: consent-first standalone SDK → loopback Python backend with SQLite persistence → behavioural fingerprint generation and existing V2.2 session-level ML evidence, alongside a separate timestamp-indexed statistical temporal coordination analysis and complete-link grouping → provenance-aware dashboard. ML was not removed, and the statistical detector was not silently substituted for ML.

## Consolidated evidence

Phase 4B produced a corrected, hash-bound feature contract and grouped development evidence. On its common 8,791-pair grouped OOF cohort, B had positive F1 **0.7856**, recall **0.8733**, and FPR **0.0124**; C had F1 **0.6851**, recall **0.7833**, and FPR **0.0178**. These are development-only results.

Phase 4C then evaluated frozen artefacts on 240 fresh automated browser sessions: 15,057 accepted SDK events, 28,680 unordered pairs, 345 positive and 28,335 negative pairs, and 24 controller-labelled groups. B exhaustive produced TP=0, FP=0, FN=345, recall=0, F1=0 and FPR=0. C exhaustive produced TP=43, FP=1,136, recall=0.1246, F1=0.0564 and FPR=0.0401. The statistical temporal comparator produced TP=33, FP=12, recall=0.0957, F1=0.1692 and FPR=0.0004. None satisfied the frozen promotion decision.

The indexed C comparison retained recall 0.1246 while reporting precision 0.3583, F1 0.1849 and FPR 0.0027 within its retained candidate set; this is a descriptive indexed comparison, not a promoted detector. The timestamp index reduced the search space from 28,680 to 885 pairs (96.91%) and retained all positive candidate pairs on this workload. Candidate discovery recall is distinct from final detector recall.

The B zero-FPR result is not a successful detector result because it accepted no positive edges. The statistical comparator's stronger precision/ROC-AUC on this workload does not establish universal superiority or replace ML.

The measured computational evidence is also bounded. Phase 4B reports selective F12 extraction at approximately 4.10× the measured shared F38 recovery implementation, with final B and C model sizes of 7,339 and 3,979 bytes. In Phase 4C, B exhaustive/indexed medians were 1,792.36/1,436.76 ms and C exhaustive/indexed medians were 1,814.01/1,441.42 ms. The corresponding observed whole-pipeline reductions were 19.84% for B and 20.54% for C; median peak traced-allocation reductions were approximately 58.73% for B and 48.70% for C. These are local repeated measurements, not universal scalability or production throughput.

## Architecture and prototype status

The local implementation is operationally verified: npm tests passed 15/15, the SDK and dashboard build passed, the 9 live dashboard routes rendered with zero page errors and zero request failures, the real Chromium SDK-to-backend-to-dashboard integration passed, and a three-session Chromium coordination demonstration delivered 34 events per session and produced a local candidate group. The coordination demonstration is a wiring demonstration, not an independent accuracy experiment.

Dashboard saved evaluation and performance pages now use the Phase 4C consolidated reports. Live telemetry, historical fixture/demo data, development reports, and unavailable states are labelled separately. No dashboard label is treated as malicious ground truth.

## Contributions

1. A consent-first local behavioural telemetry path with bounded batching, acknowledgements, duplicate protection and explicit completion.
2. A canonical feature-contract correction that exposed and repaired the F38-to-F12 aggregate mismatch.
3. A separate temporal candidate-discovery and grouping component, with explicit ML/statistical separation.
4. An end-to-end local monitoring prototype with provenance-aware reporting.
5. A reproducible negative independent-validation result rather than an unsupported promotion claim.

## Limitations

- Phase 4C contains no genuine-human sessions; human generalisation is unavailable.
- The validation workload is controlled automated browser behaviour, not production traffic.
- Pair rows are dependent within sessions and groups; pair counts are not independent participant counts.
- Thresholds and contracts were frozen before Phase 4C and were not tuned after results were opened.
- Robustness perturbations were not executed because the frozen protocol did not define named perturbation conditions.
- Local benchmark timings and memory measurements do not establish production scalability.
- Class scores are not calibrated probabilities of malicious intent, and no ground truth is inferred from predictions.
- Plausible explanations for the development-to-independent drop (operating point, distribution shift, prevalence, calibration, pair dependence) remain hypotheses, not confirmed causes.

## Reproducibility and integrity

The evidence inventory, consolidated results, claim registry, model registry, objective traceability, reports, notebook and figures in this directory point to the original phase artefacts. Original checksum verification is PASS and the Phase 1–4C artefacts remain preserved. This phase does not start Phase 6 or modify external services.
