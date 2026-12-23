# Phase 2A Readiness Report

## Decision

Phase 2A is complete as a dataset-preparation and leakage-audit phase. No new
model was trained and no existing artefact was overwritten. Critical SHA-256
checksums are unchanged: **True**.

## Numerical results

| Measure | Result |
|---|---:|
| Source-scoped records inspected | 649 |
| Canonical representatives | 497 |
| Eligible development sessions | 359 |
| Eligible humans | 23 |
| Eligible independent bots | 176 |
| Eligible coordinated bots | 160 |
| Validation records excluded | 0 |
| Exact/prefix overlap pairs | 151 |
| Conflicting identity pairs | 1 |

The 649 Phase 1 rows were source-scoped, not independent. Exact duplicates and
prefix exports were retained once, with the complete/accepted source preferred.
Ambiguous non-equivalent records were excluded, not merged. Previous V1,
Fresh and final-independent validation manifests and SQLite event stores were
indexed by identifier and canonical event digest. No validation identifier or
digest matched the Phase 1 source rows: the exclusion count is therefore an
observed result, not an assumption that validation data is safe to train on.

## Feature eligibility

`timestamp_valid_ratio` and `event_sequence_contiguous` are quality indicators
only and are excluded from all predictive configurations. Missing observations
remain missing; zero is retained only when it is an observed mathematical
value. The 38 remaining candidates are classified separately by
recoverability, comparability scope and track eligibility in
`feature_eligibility_registry.csv`.

Human-versus-bot experiments are restricted to exploratory F04, F08 and F12.
F16/F20/F26 remain conditional because mouse sampling and workflow confounding
are unresolved. F22 and F38 are not approved for that track because scroll
speed and full-candidate complete-case coverage are not defensible with the
available human data. Bot-only independent-versus-coordinated experiments may
investigate F04 through F38 within V3.1/V4, with configuration-specific
complete-case counts reported rather than silently changing cohorts.

## Split and leakage protocol

Grouped folds preserve matched pairs and coordination groups for bot tracks.
Leave-one-batch-out manifests are included for batch-shift diagnostics. Pair
records must be generated after session-group assignment, so a session cannot
appear in pairs from different partitions. Participant-wise independence for
human observations cannot be guaranteed because participant IDs are absent.

## Remaining risks and next gate

Collector-label confounding, absent genuine-human independent validation,
unknown V1 scroll units, viewport/sampling differences, workflow differences
and incomplete historical sessions remain unresolved. Phase 2B is ready only
as a controlled exploratory study under the approved track/configuration
policies; it is not a production or final-generalisation claim.

Approved configuration-track combinations recorded by the implementation:
`[{'track': 'human_vs_bot', 'configuration': 'F04'}, {'track': 'human_vs_bot', 'configuration': 'F08'}, {'track': 'human_vs_bot', 'configuration': 'F12'}, {'track': 'independent_vs_coordinated_bot', 'configuration': 'F04'}, {'track': 'independent_vs_coordinated_bot', 'configuration': 'F08'}, {'track': 'independent_vs_coordinated_bot', 'configuration': 'F12'}, {'track': 'independent_vs_coordinated_bot', 'configuration': 'F16'}, {'track': 'independent_vs_coordinated_bot', 'configuration': 'F20'}, {'track': 'independent_vs_coordinated_bot', 'configuration': 'F22'}, {'track': 'independent_vs_coordinated_bot', 'configuration': 'F26'}, {'track': 'independent_vs_coordinated_bot', 'configuration': 'F38'}]`.
