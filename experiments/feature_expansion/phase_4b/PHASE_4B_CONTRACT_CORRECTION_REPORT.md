# Phase 4B Contract Correction Report

The original mismatch was reproduced over 44,551 development pairs. The four aggregate fields exactly match the Phase 3 F38 build; Phase4-style F12 recomputation differs. The original F12-labelled model therefore requires F38 raw-derived session measurements for these aggregates and is not a 12-feature-only pipeline.

Candidate A restoration is feature-level auditable, but comparable predictive performance is unavailable because fold-specific frozen models were not retained. No final-model training score is presented as generalisation. Candidates B and C use grouped development-only OOF evaluation; Phase4 data was not read for fitting, tuning, threshold selection or selection. Candidate B is selected provisionally only for a new independent validation protocol, not as a validated detector.

The original Phase4 measurements remain historical results for the as-run pipeline. This correction does not establish that consistent semantics will improve generalisation. See CSV/JSON outputs for fold results, dependencies, costs and freeze details.
