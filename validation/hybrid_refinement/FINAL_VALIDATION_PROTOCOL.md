# BotPrint final hybrid validation protocol

Status: protocol prepared, not executed. All candidate implementations remain experimental and `production_enabled` must remain `false` until this protocol and an independent review are complete.

## Purpose

Evaluate three pre-registered architectures without removing the frozen ML baseline:

1. V2.2 session-level ML-only evidence.
2. V3.1 statistical temporal-only coordination evidence.
3. Hybrid ML plus statistical temporal evidence, including the frozen hard-gate and soft-evidence candidates.

The final run must use new, untouched observations. The V1 and V3 Fresh workloads are development data and must not be reused for threshold fitting or final claims.

## Data collection

- Use the consent-first standalone SDK and a new run directory with a new SQLite database.
- Keep raw SDK observations, assignment manifest and evaluation labels in separate artifacts. Never send the manifest or labels to the feature extractor or detector.
- Include coordinated groups of sizes 2, 3, 5 and 8, with multiple independent groups per run.
- Vary task sequences, event timing profiles, clock/jitter conditions, delayed actions and start offsets. Include coordinated sessions with realistic small delays.
- Include similar-paced independent sessions, unrelated concurrent groups and timestamp-shuffled negative controls.
- Collect a separate genuine-human workload under the same consent and data-minimisation rules. Do not infer its label from any model output.
- Record SDK acknowledgement, event counts, session boundaries, ISO timestamps, feature validity and clock-audit status before calculating eligibility.

## Pre-registration and scoring

- Freeze the candidate names, feature definitions, eligibility rule, graph policies and thresholds from the development freeze before opening the final test data.
- Do not retune thresholds, weights or graph policies on final observations. Any failed or unavailable candidate is reported as failed or abstaining; it is not silently replaced.
- Report all assigned sessions in the primary denominator and also report eligible and non-abstaining denominators.
- Report pair precision, recall and F1; group co-membership precision, recall and F1; session-level candidate precision, recall and F1; false-alarm rate on genuine humans and independent sessions; coverage/abstention; and confusion matrices.
- Report latency per session and pair, peak memory, candidate count, exhaustive-pair count, indexed-pair reduction and scaling over increasing session counts.
- Report results separately for coordinated group sizes, timing profiles, human observations and negative controls. Include bootstrap confidence intervals or an explicitly documented alternative.

## Integrity and interpretation

- Features may use observations only; no truth labels, experimental group IDs, seeds or task assignments may enter inference.
- Preserve the original V2.2, V3 and V3.1 artifacts and record their SHA-256 checksums in the final report.
- Audit that `human_bot_score` is derived from the frozen V2.2 stage-1 Human probability and that coordination evidence is not substituted for session-level ML evidence.
- Treat ML-only, statistical-only and hybrid results as separate research conditions. Do not claim that hybrid is superior unless the untouched final results support it across the pre-registered metrics and operating conditions.
- A hard ML gate must be reported with its excluded-session count. A soft hybrid must not produce positive evidence when temporal evidence is unavailable.
- Keep dashboard and backend production behaviour unchanged during this study. No candidate is promoted automatically.

## Stop and release criteria

Stop and investigate if raw-event loss, acknowledgement mismatch, timestamp corruption, label leakage or cross-workload contamination is detected. Do not repair the final dataset by deleting inconvenient sessions.

The final report may recommend a candidate for a later implementation review only if it includes reproducible artifacts, exact environment information, failure cases, false alarms and resource measurements. A recommendation is not a production enablement decision; production remains disabled until a separately authorized release.
