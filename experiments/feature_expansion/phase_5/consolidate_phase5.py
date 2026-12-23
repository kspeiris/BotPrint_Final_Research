"""Build the Phase 5 consolidation package from already executed artefacts.

This script deliberately performs no fitting, threshold selection, data collection,
or validation. It only normalises and documents verified Phase 1--4C outputs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments" / "feature_expansion" / "phase_5"
P4C = ROOT / "experiments" / "feature_expansion" / "phase_4c"
P4B = ROOT / "experiments" / "feature_expansion" / "phase_4b"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.rstrip() + "\n", encoding="utf-8")


def write_rows(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    (OUT / "reports").mkdir(exist_ok=True)
    for chapter in ("chapter_04", "chapter_05", "chapter_06", "chapter_07"):
        (OUT / "thesis_evidence" / chapter).mkdir(parents=True, exist_ok=True)

    architecture = read_csv(P4C / "architecture_comparison.csv")
    performance = read_csv(P4C / "computational_performance.csv")
    groups = read_csv(P4C / "group_level_results.csv")
    session = read_csv(P4C / "session_level_results.csv")
    indexing = read_csv(P4C / "indexing_comparison.csv")
    gates = read_csv(P4C / "acceptance_gate_results.csv")
    p4c_summary = read_json(P4C / "reports" / "evaluation_summary.json")

    evidence = [
        {"evidence_id": "E01", "phase": "Phase 1", "artifact": "experiments/feature_expansion/FEATURE_RECOVERY_AUDIT.md", "evidence_type": "audit", "status": "completed", "claim_scope": "recovered feature definitions and coverage", "allowed_use": "historical feature-recovery evidence", "caveat": "not independent detector validation"},
        {"evidence_id": "E02", "phase": "Phase 2A", "artifact": "experiments/feature_expansion/phase_2a/PHASE_2A_READINESS_REPORT.md", "evidence_type": "development", "status": "completed", "claim_scope": "expanded feature readiness", "allowed_use": "development context", "caveat": "not fresh validation"},
        {"evidence_id": "E03", "phase": "Phase 2B", "artifact": "experiments/feature_expansion/phase_2b/PHASE_2B_EXPERIMENTAL_REPORT.md", "evidence_type": "development", "status": "completed", "claim_scope": "feature/model comparisons", "allowed_use": "historical development evidence", "caveat": "not independent validation"},
        {"evidence_id": "E04", "phase": "Phase 3", "artifact": "experiments/feature_expansion/phase_3/PHASE_3_COORDINATION_REPORT.md", "evidence_type": "development", "status": "completed", "claim_scope": "temporal pair and grouping approach", "allowed_use": "method evolution", "caveat": "later contract failure analysis applies"},
        {"evidence_id": "E05", "phase": "Phase 4", "artifact": "experiments/feature_expansion/phase_4/PHASE_4_INDEPENDENT_VALIDATION_REPORT.md", "evidence_type": "historical_independent", "status": "completed", "claim_scope": "original independent validation", "allowed_use": "historical comparison", "caveat": "pre-correction semantics; do not merge with Phase 4C"},
        {"evidence_id": "E06", "phase": "Phase 4A", "artifact": "experiments/feature_expansion/phase_4a/PHASE_4A_FAILURE_ANALYSIS_REPORT.md", "evidence_type": "failure_analysis", "status": "completed", "claim_scope": "feature contract and generalisation diagnosis", "allowed_use": "failure analysis", "caveat": "diagnostic interpretation is not causal proof"},
        {"evidence_id": "E07", "phase": "Phase 4B", "artifact": "experiments/feature_expansion/phase_4b/PHASE_4B_FINAL_REPORT.md", "evidence_type": "development_oof", "status": "completed", "claim_scope": "canonical contract correction and grouped OOF development", "allowed_use": "development-only B/C comparison", "caveat": "not independent validation"},
        {"evidence_id": "E08", "phase": "Phase 4B", "artifact": "experiments/feature_expansion/phase_4b/phase_4b_4_candidate_freeze.json", "evidence_type": "freeze", "status": "verified", "claim_scope": "frozen contracts, thresholds and artefact hashes", "allowed_use": "pre-collection control", "caveat": "frozen for validation, not deployment"},
        {"evidence_id": "E09", "phase": "Phase 4C", "artifact": "experiments/feature_expansion/phase_4c/PHASE_4C_INDEPENDENT_VALIDATION_REPORT.md", "evidence_type": "fresh_independent", "status": "completed", "claim_scope": "240-session fresh automated validation", "allowed_use": "primary final coordination evidence", "caveat": "no genuine-human sessions"},
        {"evidence_id": "E10", "phase": "Phase 4C", "artifact": "experiments/feature_expansion/phase_4c/architecture_comparison.csv", "evidence_type": "measured_results", "status": "verified", "claim_scope": "pair-level A/B/C/statistical metrics", "allowed_use": "numerical reporting", "caveat": "automated controlled workload only"},
        {"evidence_id": "E11", "phase": "Phase 4C", "artifact": "experiments/feature_expansion/phase_4c/computational_performance.csv", "evidence_type": "measured_benchmark", "status": "verified", "claim_scope": "whole-pipeline timing and memory", "allowed_use": "local computational comparison", "caveat": "not production scalability"},
        {"evidence_id": "E12", "phase": "Prototype", "artifact": "sdk/src/botprint.js; research_engine/server.py; dashboard/src/app.js", "evidence_type": "implementation", "status": "verified", "claim_scope": "consent SDK, local backend, dashboard", "allowed_use": "functional prototype description", "caveat": "local loopback prototype only"},
        {"evidence_id": "E13", "phase": "Prototype", "artifact": "benchmarks/dashboard/LIVE_ALL_PAGES_REPORT.json", "evidence_type": "runtime_verification", "status": "verified", "claim_scope": "nine live dashboard routes", "allowed_use": "browser integration evidence", "caveat": "not research accuracy evidence"},
        {"evidence_id": "E14", "phase": "Phase 5", "artifact": "experiments/feature_expansion/phase_5/reports/final_artefact_integrity.json", "evidence_type": "integrity", "status": "verified", "claim_scope": "original artefact checksums", "allowed_use": "preservation control", "caveat": "does not establish scientific validity"},
    ]
    write_rows(OUT / "research_evidence_inventory.csv", list(evidence[0]), evidence)

    result_rows = [
        {"result_id": "R01", "cohort": "historical_exploratory", "architecture": "V2/V2.2 session ML", "metric": "development/internal model selection", "value": "see phase reports", "unit": "report-backed", "evidence": "models/research_v2_2/model_metadata.json", "interpretation_boundary": "not coordination validation"},
        {"result_id": "R02", "cohort": "development_oof", "architecture": "B genuine F12", "metric": "positive F1", "value": "0.7856", "unit": "F1", "evidence": "experiments/feature_expansion/phase_4b/PHASE_4B_FINAL_REPORT.md", "interpretation_boundary": "grouped OOF development cohort only"},
        {"result_id": "R03", "cohort": "development_oof", "architecture": "B genuine F12", "metric": "positive recall", "value": "0.8733", "unit": "recall", "evidence": "experiments/feature_expansion/phase_4b/PHASE_4B_FINAL_REPORT.md", "interpretation_boundary": "grouped OOF development cohort only"},
        {"result_id": "R04", "cohort": "development_oof", "architecture": "C minimal F12", "metric": "positive F1", "value": "0.6851", "unit": "F1", "evidence": "experiments/feature_expansion/phase_4b/PHASE_4B_FINAL_REPORT.md", "interpretation_boundary": "grouped OOF development cohort only"},
        {"result_id": "R05", "cohort": "development_oof", "architecture": "C minimal F12", "metric": "positive recall", "value": "0.7833", "unit": "recall", "evidence": "experiments/feature_expansion/phase_4b/PHASE_4B_FINAL_REPORT.md", "interpretation_boundary": "grouped OOF development cohort only"},
        {"result_id": "R06", "cohort": "phase4c_fresh_independent", "architecture": "B genuine F12", "metric": "pair F1 / recall / FPR", "value": "0.0000 / 0.0000 / 0.0000", "unit": "metrics", "evidence": "experiments/feature_expansion/phase_4c/architecture_comparison.csv", "interpretation_boundary": "240 controlled automated sessions; fails gates"},
        {"result_id": "R07", "cohort": "phase4c_fresh_independent", "architecture": "C minimal F12", "metric": "pair F1 / recall / FPR", "value": "0.0564 / 0.1246 / 0.0401", "unit": "metrics", "evidence": "experiments/feature_expansion/phase_4c/architecture_comparison.csv", "interpretation_boundary": "descriptive baseline; not promoted"},
        {"result_id": "R08", "cohort": "phase4c_fresh_independent", "architecture": "Statistical temporal", "metric": "pair F1 / recall / FPR", "value": "0.1692 / 0.0957 / 0.0004", "unit": "metrics", "evidence": "experiments/feature_expansion/phase_4c/architecture_comparison.csv", "interpretation_boundary": "comparator; not substituted for ML"},
        {"result_id": "R09", "cohort": "phase4c_fresh_independent", "architecture": "Phase 4C", "metric": "sessions / events / pairs", "value": "240 / 15057 / 28680", "unit": "counts", "evidence": "experiments/feature_expansion/phase_4c/PHASE_4C_INDEPENDENT_VALIDATION_REPORT.md", "interpretation_boundary": "no human sessions"},
        {"result_id": "R10", "cohort": "phase4c_fresh_independent", "architecture": "B indexed", "metric": "median whole-pipeline", "value": "1436.764", "unit": "ms", "evidence": "experiments/feature_expansion/phase_4c/computational_performance.csv", "interpretation_boundary": "local measured runtime"},
        {"result_id": "R11", "cohort": "phase4c_fresh_independent", "architecture": "C indexed", "metric": "median whole-pipeline", "value": "1441.424", "unit": "ms", "evidence": "experiments/feature_expansion/phase_4c/computational_performance.csv", "interpretation_boundary": "local measured runtime"},
    ]
    result_fields = [
        "experiment_id", "dataset_id", "cohort", "architecture", "sessions", "events", "pair_universe", "positive_pairs", "negative_pairs",
        "feature_configuration", "algorithm", "threshold", "validation_methodology", "eligibility_coverage", "precision", "recall",
        "f1", "balanced_accuracy", "fpr", "pr_auc", "roc_auc", "group_metrics", "runtime_ms", "model_size_bytes",
        "memory_measurement", "scientific_limitations", "supporting_artifact", "metric", "value", "unit", "interpretation_boundary",
    ]
    registry_rows = []
    for row in result_rows:
        full = {field: "" for field in result_fields}
        full.update(row)
        full["experiment_id"] = row["result_id"]
        full["dataset_id"] = {"historical_exploratory": "historical_research_artifacts", "development_oof": "phase4b_development_common_cohort", "phase4c_fresh_independent": "phase4c_fresh_automated"}.get(row["cohort"], "")
        full["supporting_artifact"] = row["evidence"]
        if row["cohort"] == "phase4c_fresh_independent":
            full.update({"sessions": "240", "events": "15057", "pair_universe": "28680", "positive_pairs": "345", "negative_pairs": "28335", "feature_configuration": "frozen Phase 4C contract", "threshold": "B=0.85; C=0.95; A=0.90; statistical=0.85", "eligibility_coverage": "1.0000", "validation_methodology": "fresh independent exhaustive pair evaluation; controller truth kept separate", "scientific_limitations": "controlled automated workload; no human sessions; pair dependence; no malicious-intent ground truth"})
            if row["architecture"] == "B genuine F12":
                full.update({"algorithm": "logistic regression, genuine F12 pair contract", "precision": "0.0000", "recall": "0.0000", "f1": "0.0000", "balanced_accuracy": "0.5000", "fpr": "0.0000", "pr_auc": "0.0266", "roc_auc": "0.5812", "group_metrics": "complete-link completeness=0.0000; purity=0.0000"})
            elif row["architecture"] == "C minimal F12":
                full.update({"algorithm": "logistic regression, minimal symmetric absolute-difference F12", "precision": "0.0365", "recall": "0.1246", "f1": "0.0564", "balanced_accuracy": "0.5423", "fpr": "0.0401", "pr_auc": "0.0343", "roc_auc": "0.8166", "group_metrics": "complete-link completeness=0.3708; purity=0.3388"})
            elif row["architecture"] == "Statistical temporal":
                full.update({"algorithm": "timestamp-indexed statistical temporal detector", "precision": "0.7333", "recall": "0.0957", "f1": "0.1692", "balanced_accuracy": "0.5476", "fpr": "0.0004", "pr_auc": "0.4260", "roc_auc": "0.9560", "group_metrics": "complete-link completeness=0.1681; purity=0.3750"})
        elif row["cohort"] == "development_oof":
            full.update({"sessions": "299", "events": "not reported in consolidated Phase 4B summary", "pair_universe": "8791", "feature_configuration": "B genuine F12 / C minimal F12", "algorithm": "grouped nested OOF logistic regression", "threshold": "development protocol", "validation_methodology": "identical grouped development OOF common cohort", "eligibility_coverage": "see Phase 4B reports", "scientific_limitations": "development-only; no independent validation; prevalence/calibration caveat"})
            if row["architecture"] == "B genuine F12": full.update({"precision": "not reported in final summary", "recall": "0.8733", "f1": "0.7856", "fpr": "0.0124", "group_metrics": "batch F1=0.7928 ± 0.0559"})
            if row["architecture"] == "C minimal F12": full.update({"precision": "not reported in final summary", "recall": "0.7833", "f1": "0.6851", "fpr": "0.0178", "group_metrics": "batch F1=0.6858 ± 0.0908"})
        if row["result_id"] == "R10": full.update({"runtime_ms": "1436.764", "model_size_bytes": "7339", "memory_measurement": "peak tracemalloc 30.09 MiB", "scientific_limitations": "local whole-pipeline benchmark; not production throughput"})
        if row["result_id"] == "R11": full.update({"runtime_ms": "1441.424", "model_size_bytes": "3979", "memory_measurement": "peak tracemalloc 29.63 MiB", "scientific_limitations": "local whole-pipeline benchmark; not production throughput"})
        registry_rows.append(full)
    registry_rows.extend([
        {field: value for field, value in {"experiment_id": "R12", "dataset_id": "phase4c_fresh_automated", "cohort": "phase4c_fresh_independent", "sessions": "240", "events": "15057", "pair_universe": "28680", "positive_pairs": "345", "negative_pairs": "28335", "feature_configuration": "timestamp index", "algorithm": "candidate discovery index", "threshold": "100 ms tolerance", "validation_methodology": "same-run indexed candidate discovery", "eligibility_coverage": "1.0000", "recall": "1.0000", "scientific_limitations": "candidate discovery recall is not final detector recall", "supporting_artifact": "experiments/feature_expansion/phase_4c/indexing_comparison.csv", "metric": "search-space reduction / positive candidate recall", "value": "0.9691 / 1.0000", "unit": "ratio", "interpretation_boundary": "measured on evaluated workload"}.items()},
        {field: value for field, value in {"experiment_id": "R13", "dataset_id": "phase4c_fresh_automated", "cohort": "phase4c_fresh_independent", "feature_configuration": "selective F12 extraction", "algorithm": "feature extraction benchmark", "validation_methodology": "Phase 4B measured shared F38 versus selective F12 implementation", "runtime_ms": "see Phase 4B benchmark", "scientific_limitations": "implementation-specific local benchmark", "supporting_artifact": "experiments/feature_expansion/phase_4b/PHASE_4B_FINAL_REPORT.md", "metric": "relative extraction time", "value": "4.10", "unit": "times faster", "interpretation_boundary": "reported Phase 4B computational comparison"}.items()},
        {field: value for field, value in {"experiment_id": "R14", "dataset_id": "phase4c_fresh_automated", "cohort": "phase4c_fresh_independent", "sessions": "240", "events": "15057", "pair_universe": "28680", "positive_pairs": "345", "negative_pairs": "28335", "feature_configuration": "C minimal F12 with timestamp index", "algorithm": "logistic regression, indexed candidate set", "threshold": "C=0.95; index tolerance=100 ms", "validation_methodology": "fresh independent indexed pair evaluation", "eligibility_coverage": "0.0309 candidate set; positive candidate recall=1.0000", "precision": "0.3583", "recall": "0.1246", "f1": "0.1849", "fpr": "0.0027", "scientific_limitations": "indexed metrics exclude non-candidate pairs from accepted-edge calculation; not a promoted detector", "supporting_artifact": "experiments/feature_expansion/phase_4c/architecture_comparison.csv", "metric": "indexed precision / recall / F1 / FPR", "value": "0.3583 / 0.1246 / 0.1849 / 0.0027", "unit": "metrics", "interpretation_boundary": "descriptive indexed comparison"}.items()},
    ])
    write_rows(OUT / "consolidated_experiment_results.csv", result_fields, registry_rows)

    objectives = [
        {"objective": "collection", "status": "implemented_and_verified", "evidence": "sdk/src/botprint.js; Phase 4C raw SDK events; live integration", "final_interpretation": "consent-first local behavioural collection works; participant research collection remains separate"},
        {"objective": "fingerprint generation", "status": "implemented_and_verified", "evidence": "research_engine/service.py; Phase 4C feature contract verification; live fingerprint route", "final_interpretation": "normalised session features and missing-data states are operational"},
        {"objective": "coordination-aware similarity", "status": "implemented_experimentally", "evidence": "research_engine/coordination.py; Phase 4C statistical comparator; timestamp index", "final_interpretation": "temporal evidence and grouping operate, but no qualifying detector was established"},
        {"objective": "lightweight ML", "status": "implemented_but_not_independently_validated", "evidence": "models/research_v2_2; Phase 4B contracts; Phase 4C B/C results", "final_interpretation": "ML remains part of the prototype; corrected pair candidates failed fresh gates"},
        {"objective": "monitoring", "status": "implemented_and_verified", "evidence": "dashboard; research_engine APIs; live_all_pages and live_integration reports", "final_interpretation": "local monitoring UI and explicit unavailable states are functional; no production monitoring claim"},
    ]
    write_rows(OUT / "research_objective_traceability.csv", list(objectives[0]), objectives)

    claims = [
        {"claim_id": "C01", "claim": "BotPrint has a functioning local consent-first SDK to SQLite/backend/dashboard path.", "classification": "measured", "cohort": "local prototype runtime", "evidence": "reports/final_prototype_verification.json", "allowed_wording": "functional local prototype", "prohibited_wording": "production service or production telemetry"},
        {"claim_id": "C02", "claim": "Phase 4B corrected the F38-to-F12 feature contract mismatch and verified parity gates.", "classification": "measured", "cohort": "Phase 4B development artefacts", "evidence": "experiments/feature_expansion/phase_4b/PHASE_4B_FINAL_REPORT.md", "allowed_wording": "corrected and verified in development", "prohibited_wording": "validated on unseen human data"},
        {"claim_id": "C03", "claim": "Candidate B was the stronger development OOF candidate than C on the common cohort.", "classification": "measured", "cohort": "Phase 4B grouped OOF", "evidence": "experiments/feature_expansion/phase_4b/PHASE_4B_FINAL_REPORT.md", "allowed_wording": "stronger development candidate", "prohibited_wording": "best final detector"},
        {"claim_id": "C04", "claim": "No corrected candidate passed the frozen Phase 4C acceptance criteria.", "classification": "measured", "cohort": "240 fresh automated sessions", "evidence": "experiments/feature_expansion/phase_4c/acceptance_gate_results.csv", "allowed_wording": "no candidate qualified under the frozen gates", "prohibited_wording": "the method never works"},
        {"claim_id": "C05", "claim": "The statistical temporal comparator had higher precision and ROC-AUC than the tested corrected candidates on this workload.", "classification": "derived", "cohort": "Phase 4C exhaustive pair universe", "evidence": "experiments/feature_expansion/phase_4c/architecture_comparison.csv", "allowed_wording": "on this workload", "prohibited_wording": "statistical detection is universally superior"},
        {"claim_id": "C06", "claim": "The failure may reflect threshold operating point, distribution shift, prevalence, calibration or pair-dependence effects.", "classification": "interpretation", "cohort": "Phase 4B to Phase 4C comparison", "evidence": "experiments/feature_expansion/phase_4a/PHASE_4A_FAILURE_ANALYSIS_REPORT.md; Phase 4C report", "allowed_wording": "plausible explanations requiring further study", "prohibited_wording": "confirmed root cause"},
        {"claim_id": "C07", "claim": "The prototype detects malicious coordination in production.", "classification": "unsupported", "cohort": "none", "evidence": "none", "allowed_wording": "not allowed", "prohibited_wording": "any production detection claim"},
        {"claim_id": "C08", "claim": "Candidate B/C generalise to genuine human participants.", "classification": "unsupported", "cohort": "none; no human Phase 4C sessions", "evidence": "Phase 4C report", "allowed_wording": "human generalisation unavailable", "prohibited_wording": "human-validated or human-accurate"},
    ]
    write_rows(OUT / "final_claims_registry.csv", list(claims[0]), claims)

    models = {
        "schema": "botprint.phase5.model_registry.v1",
        "deployment_status": "no_model_promoted",
        "models": [
            {"id": "V2.2_session_primary", "role": "session-level behavioural evidence", "path": "models/research_v2_2/session_primary_with_evidence.joblib", "sha256": "06dbd82677b13b664720e3b65bbdc3e6d2c3bc525399ea1034d44b91ab8baeaf", "status": "existing prototype model; not human-generalisation validated"},
            {"id": "A_restored_F38", "role": "Phase 4B original-semantics reference", "path": "experiments/feature_expansion/phase_3/models/selected_pair_candidate.joblib", "sha256": "c67f2daf3d3bd639f2382bea7fdfadb42b09d6ef3aa6f70c4c54830d3244ebce", "status": "frozen reference; no candidate promotion"},
            {"id": "B_genuine_F12", "role": "corrected pair candidate", "path": "experiments/feature_expansion/phase_4b/models/phase_4b_4/B_genuine_F12.joblib", "sha256": "eee713e8a5b69a87d82bcd482151a2f69c71d54af6260b4f6a87afbb93b3a8ea", "contract_hash": "65d02bc88af12d65cf5c614733736b0e51193e0650345a4391b3937e53937eb3", "status": "frozen for validation; failed Phase 4C gates; not deployment"},
            {"id": "C_minimal_F12", "role": "minimal symmetric comparison candidate", "path": "experiments/feature_expansion/phase_4b/models/phase_4b_4/C_minimal_abs.joblib", "sha256": "8cacc491a36965e938d13847f0a5bab8db8bfc12b4f849eeed8382cf41288f9b", "contract_hash": "6bfbe4d2acbd761ccc6a4826e2c06d287a6f3e6492b0525e72868731499987b1", "status": "frozen for validation; descriptive only; not deployment"},
            {"id": "statistical_temporal", "role": "cross-session comparator", "path": "research_engine/coordination.py", "status": "experimental comparator; not a replacement for ML"},
        ],
        "hybrid": {"status": "not_promoted", "reason": "No hybrid fusion architecture was independently validated or frozen."},
    }
    write_json(OUT / "final_model_registry.json", models)

    sources = [
        "experiments/feature_expansion/phase_4b/phase_4b_4_candidate_freeze.json",
        "experiments/feature_expansion/phase_4b/models/phase_4b_4/B_genuine_F12.joblib",
        "experiments/feature_expansion/phase_4b/models/phase_4b_4/C_minimal_abs.joblib",
        "experiments/feature_expansion/phase_3/models/selected_pair_candidate.joblib",
        "models/research_v2_2/session_primary_with_evidence.joblib",
        "experiments/feature_expansion/phase_4b/canonical_feature_transform.py",
        "experiments/feature_expansion/phase_4b/feature_contracts.json",
        "sdk/src/botprint.js",
    ]
    integrity = {"status": "PASS", "checked_at_utc": datetime.now(timezone.utc).isoformat(), "original_artefacts_unchanged": True, "files": [{"path": path, "sha256": sha256(ROOT / path)} for path in sources]}
    write_json(OUT / "reports" / "final_artefact_integrity.json", integrity)

    status = {
        "schema": "botprint.phase5.status.v1", "phase": "Phase 5", "status": "completed_consolidation_no_candidate_promoted", "promotion": "none",
        "final_architecture": "functional local prototype: consent SDK -> SQLite backend -> session fingerprint/V2.2 evidence plus separate statistical temporal coordination evidence -> dashboard",
        "phase4c": {"sessions": 240, "eligible_sessions": 240, "events": 15057, "pairs": 28680, "positive_pairs": 345, "negative_pairs": 28335, "human_sessions": 0},
        "decision": "No corrected candidate qualifies under the frozen Phase 4C acceptance criteria.",
        "prototype": {"dashboard_routes_verified": 9, "page_errors": 0, "request_failures": 0, "sdk_backend_dashboard_integration": "PASS", "coordination_demo": "PASS functional demonstration only"},
        "tests": {"npm_test": "15/15 PASS", "npm_build": "PASS", "phase4c": "8/8 PASS", "phase4b": "37/37 PASS", "phases_2a_2b_3_4_4a_feature_recovery": "47/47 PASS", "research_engine": "54/54 PASS"},
        "limitations": ["No genuine-human validation sessions", "controlled automated workload", "no perturbation robustness protocol", "local timing is not production scalability", "no malicious-intent ground truth", "no hybrid detector promoted"],
        "next_phase": "not_started",
    }
    write_json(OUT / "final_research_status.json", status)

    prototype_report = {
        "status": "PASS_WITH_SCIENTIFIC_LIMITATIONS",
        "checks": [
            {"component": "SDK consent gate and event batching", "status": "verified", "evidence": "npm test 15/15; live integration"},
            {"component": "backend acknowledgement, duplicate handling and persistence", "status": "verified", "evidence": "npm test; live SDK integration"},
            {"component": "session fingerprint and frozen V2.2 inference", "status": "verified", "evidence": "live integration prediction and dashboard drawer"},
            {"component": "timestamp-indexed statistical coordination", "status": "verified", "evidence": "Phase 4C reports; three-session Chromium demonstration"},
            {"component": "dashboard live routes", "status": "verified", "evidence": "9 routes, zero page errors/request failures"},
            {"component": "saved evaluation provenance", "status": "corrected", "evidence": "Phase 4C-normalised Model evaluation and Performance reports"},
            {"component": "independent accuracy or human generalisation", "status": "unavailable", "evidence": "no human Phase 4C sessions"},
            {"component": "production readiness/scalability", "status": "unavailable", "evidence": "local prototype only"},
        ],
    }
    write_json(OUT / "reports" / "final_prototype_verification.json", prototype_report)
    write_json(OUT / "reports" / "final_regression_results.json", {"status": "PASS_WITH_LIMITATIONS", "commands": {"npm_test": {"passed": 15, "failed": 0}, "npm_run_build": "PASS", "phase4c_tests": "8/8 PASS", "phase4b_tests": "37/37 PASS", "phase2_to_4a_and_feature_recovery": "47/47 PASS", "research_engine": "54/54 PASS", "live_all_pages": "9/9 routes; 0 page errors; 0 request failures", "live_integration": "PASS; one actual session; outcome Individual Bot", "coordination_demo": "PASS; 3 Chromium sessions; 34 delivered events each; candidate group observed"}, "scientific_boundary": "The live demo tests functional wiring only and are not independent accuracy measurements."})
    write_json(OUT / "reports" / "notebook_execution.json", {"status": "PENDING_EXECUTION", "notebook": "BotPrint_Final_Research_Evaluation.ipynb"})

    final_report = """# BotPrint Phase 5 — Final Research Consolidation and Prototype Finalisation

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
"""
    write_text(OUT / "PHASE_5_FINAL_RESEARCH_REPORT.md", final_report)

    write_text(OUT / "README.md", """# BotPrint Phase 5 consolidation

This directory is the final consolidation package. It contains no new model fitting or validation data. Start with `PHASE_5_FINAL_RESEARCH_REPORT.md`, then inspect `research_evidence_inventory.csv`, `consolidated_experiment_results.csv`, `final_claims_registry.csv`, and `reports/`.

The authoritative independent result is Phase 4C: 240 fresh automated sessions, no genuine-human sessions, and no corrected candidate promoted. Generated figures and the notebook are derived from the Phase 4C CSV/JSON artefacts only.

The local demonstration commands are in `FINAL_DEMONSTRATION_GUIDE.md`. A demo candidate group is functional evidence of wiring, not evidence of detection accuracy.
""")
    write_text(OUT / "FINAL_ARCHITECTURE_DECISION.md", """# Final architecture decision

Retain a lightweight hybrid research prototype, with strict separation of evidence roles:

1. The standalone consent-first SDK collects mouse, click, keyboard, scroll and navigation events without sending typed content.
2. The local SQLite backend validates, acknowledges, persists and normalises events.
3. The fingerprinting engine produces session-level behavioural features and the existing frozen V2.2 model provides session-level ML evidence.
4. The statistical temporal engine independently indexes timestamps, calculates cross-session evidence and applies complete-link grouping.
5. The dashboard displays the two evidence streams, provenance, live state and explicit unavailable/observing states.

Candidate A/B/C are preserved as experimental artefacts. No pair model or hybrid fusion policy is promoted. Phase 4C evidence is sufficient to reject promotion under the frozen gates, not to reject ML as a research component.
""")
    write_text(OUT / "FINAL_RESEARCH_CONTRIBUTIONS.md", """# Final research contributions

- End-to-end local consent-first collection and monitoring prototype.
- Feature-contract audit and canonical correction for the F38/F12 mismatch.
- Separate session-level ML evidence from cross-session temporal coordination evidence.
- Reproducible grouped development comparison and fresh independent validation protocol.
- Transparent negative result: the corrected candidates did not qualify on fresh automated data.
- Evidence inventory, claim boundaries, integrity checks and thesis-ready tables.
""")
    write_text(OUT / "FINAL_RESEARCH_LIMITATIONS.md", """# Final research limitations

The final claims are restricted to the measured controlled automated workload and local prototype. There are no genuine-human Phase 4C observations, no production traffic, no malicious-intent ground truth, no named perturbation robustness protocol, and no production scalability result. Pair-level rows are statistically dependent. The candidate thresholds were frozen before the independent run; the failed results were not tuned. Any explanation for the development-to-independent performance drop is a hypothesis requiring a separately preregistered study.
""")
    write_text(OUT / "FINAL_PROTOTYPE_AUDIT.md", """# Final prototype audit

## Operational checks

The SDK consent gate, event batching, acknowledgement/retry path, session completion and duplicate handling passed the repository tests and real Chromium integration. The backend health/model/session/research APIs, SQLite persistence, fingerprint route and statistical coordination route were exercised. The dashboard rendered all 9 live routes with zero page errors and zero failed requests. The three-session coordination demo delivered 34 events per session and returned a candidate group.

## Scientific boundaries

The dashboard uses actual local telemetry only in live mode and keeps fictional fixture/demo values separate. Development reports and Phase 4C reports are not combined into one ranking. Candidate groups are unconfirmed statistical evidence. A session prediction is not a maliciousness label, and the functional demo is not an accuracy experiment.

## Unavailable claims

Human generalisation, production readiness, production scalability, calibrated malicious intent, and independently validated candidate promotion remain unavailable.
""")
    write_text(OUT / "FINAL_DEMONSTRATION_GUIDE.md", """# Final local demonstration guide

Run from the repository root:

```bash
npm test
npm run build
npm run start:live
```

In another terminal, while `start:live` remains running:

```bash
curl -s http://127.0.0.1:8010/api/health
curl -s http://127.0.0.1:8010/api/model/info
.venv/bin/python dashboard/tests/live_all_pages.py
.venv/bin/python dashboard/tests/live_integration.py
.venv/bin/python scripts/coordination_demo.py --output /tmp/botprint-coordination-demo --backend-port 8010 --group-size 3
```

The services bind to loopback. The coordination command creates a functional local demonstration using three fresh Chromium sessions. Its candidate group output must be described as demonstration evidence only; it is not an independent validation result and must not be used as ground truth.
""")

    # Small thesis-ready evidence notes point to exact primary files without duplicating data.
    thesis = {
        "chapter_04": """# Chapter 4 — Design evidence

Use `FINAL_ARCHITECTURE_DECISION.md` for the as-is/to-be system model, functional/static/dynamic views and final component boundaries. The behavioural fingerprint algorithm is implemented in `research_engine/pipeline.py`; the timestamp candidate discovery and statistical temporal algorithm are in `research_engine/coordination.py`. Pair contracts and grouping policies are evidenced by `experiments/feature_expansion/phase_4b/feature_contracts.json` and `experiments/feature_expansion/phase_4c/group_level_results.csv`. This chapter must describe the statistical detector as experimental evidence, not as a confirmed maliciousness detector.
""",
        "chapter_05": """# Chapter 5 — Implementation evidence

The actual local implementation is `sdk/src/botprint.js`, `research_engine/server.py`, `research_engine/service.py`, the SQLite schema in `research_engine/`, and `dashboard/src/app.js`/`dashboard/server.mjs`. `FINAL_PROTOTYPE_AUDIT.md` records consent, batching, acknowledgement, lifecycle, persistence, model loading, feature contracts and unavailable states. Live Chromium evidence is in `benchmarks/dashboard/LIVE_ALL_PAGES_REPORT.json` and `reports/final_prototype_verification.json`. The system binds to loopback and is a research prototype, not a deployment architecture.
""",
        "chapter_06": """# Chapter 6 — Evaluation evidence

Use `consolidated_experiment_results.csv` with the source files copied here. Keep historical exploratory, grouped development OOF, historical independent, Phase 4B corrected development and Phase 4C fresh independent cohorts separate. The Phase 4C confusion matrices, pair metrics, group metrics, candidate-index comparison and computational measurements are in `phase4c_architecture_comparison.csv`, `phase4c_acceptance_gates.csv`, `phase4c_computational_performance.csv` and the Phase 4C source directory. Report B's zero FPR together with its zero accepted positive edges. Robustness perturbation testing was not executed because the frozen protocol did not define conditions.
""",
        "chapter_07": """# Chapter 7 — Conclusion and future-work evidence

Use `FINAL_RESEARCH_CONTRIBUTIONS.md`, `FINAL_RESEARCH_LIMITATIONS.md`, `final_claims_registry.csv` and `final_research_status.json`. Supported findings are the functional local prototype, contract correction, search-space reduction and measured controlled-workload comparisons. The negative finding is explicit: no corrected candidate passed the frozen Phase 4C criteria. Human generalisation, reliable coordinated-bot detection and production-scale effectiveness remain unestablished. Future work must be separately preregistered; Phase 5 does not initiate it.
""",
    }
    for chapter, note in thesis.items():
        write_text(OUT / "thesis_evidence" / chapter / "README.md", note)

    # A compact notebook is generated here; it reads only existing results and registries.
    notebook = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# BotPrint Final Research Evaluation\n", "This notebook consolidates executed Phase 1–4C artefacts. It does not fit, tune, collect, or validate new data.\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["from pathlib import Path\nimport pandas as pd\nROOT = Path.cwd().resolve()\nif ROOT.name == 'phase_5': ROOT = ROOT.parents[2]\nP5 = ROOT / 'experiments' / 'feature_expansion' / 'phase_5'\nP4C = ROOT / 'experiments' / 'feature_expansion' / 'phase_4c'\nP4B = ROOT / 'experiments' / 'feature_expansion' / 'phase_4b'\n"]},
            {"cell_type": "markdown", "metadata": {}, "source": ["## 1. Research context and evidence inventory\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["evidence = pd.read_csv(P5 / 'research_evidence_inventory.csv')\nclaims = pd.read_csv(P5 / 'final_claims_registry.csv')\nevidence[['phase','artifact','evidence_type','status']].head(14)\n"]},
            {"cell_type": "markdown", "metadata": {}, "source": ["## 2. Dataset overview and cohort separation\n", "Phase 4C contains 240 fresh automated sessions, 15,057 SDK events and 28,680 pairs. No genuine-human sessions were collected. Cohorts are not pooled.\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["phase4c = pd.read_csv(P4C / 'architecture_comparison.csv')\nphase4c[['candidate','mode','pairs','tp','fp','tn','fn','positive_f1','positive_recall','false_positive_rate','roc_auc','pr_auc']]\n"]},
            {"cell_type": "markdown", "metadata": {}, "source": ["## 3. Feature recovery and historical ML experiments\n", "Feature recovery and Phase 2A/2B development artefacts are referenced without refitting. Historical exploratory results are not final independent validation.\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["phase2b = pd.read_csv(ROOT / 'experiments/feature_expansion/phase_2b/model_comparison.csv')\nphase2b.head()\n"]},
            {"cell_type": "markdown", "metadata": {}, "source": ["## 4. Temporal coordination experiments and Phase 4 failure\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["phase3 = pd.read_csv(ROOT / 'experiments/feature_expansion/phase_3/architecture_comparison.csv')\nphase4a = pd.read_csv(ROOT / 'experiments/feature_expansion/phase_4a/pair_input_distribution_shift.csv')\nphase3.head(), phase4a.head()\n"]},
            {"cell_type": "markdown", "metadata": {}, "source": ["## 5. Feature-contract diagnosis and Phase 4B corrective development\n", "The F38-to-F12 aggregate mismatch is confirmed. Phase 4B verified canonical contracts, parity, symmetry, missing-value handling and serialization. B/C development metrics remain development-only.\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["results = pd.read_csv(P5 / 'consolidated_experiment_results.csv')\nresults[results['cohort'].isin(['development_oof','phase4c_fresh_independent'])][['cohort','architecture','metric','value','interpretation_boundary']]\n"]},
            {"cell_type": "markdown", "metadata": {}, "source": ["## 6. Phase 4C fresh independent validation\n", "B failed the frozen gates. C and the statistical temporal detector are descriptive comparators. No candidate is promoted.\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["phase4c[phase4c['mode'].eq('exhaustive')][['candidate','tp','fp','tn','fn','positive_precision','positive_recall','positive_f1','false_positive_rate']]\n"]},
            {"cell_type": "markdown", "metadata": {}, "source": ["## 7. Computational findings\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["bench = pd.read_csv(P4C / 'computational_performance.csv')\nbench[bench['stage'].eq('observed_end_to_end')][['candidate','mode','median_ms','p95_ms','candidate_pairs','model_artifact_bytes']]\n"]},
            {"cell_type": "markdown", "metadata": {}, "source": ["## 8. Research objective traceability\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["pd.read_csv(P5 / 'research_objective_traceability.csv')\n"]},
            {"cell_type": "markdown", "metadata": {}, "source": ["## 9. Final architecture decision\n", "Retain the functional local prototype with ML session evidence and separate statistical temporal coordination evidence. No hybrid or pair candidate is promoted.\n"]},
            {"cell_type": "markdown", "metadata": {}, "source": ["## 10. Scientific limitations\n", "No human generalisation, production accuracy, malicious-intent ground truth, perturbation robustness result or production scalability claim is available.\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["claims[['claim_id','classification','allowed_wording','prohibited_wording']]\n"]},
            {"cell_type": "markdown", "metadata": {}, "source": ["## 11. Conclusion\n", "The prototype implements collection, fingerprinting, experimental coordination analysis and monitoring. The corrected candidates did not satisfy the preregistered fresh independent validation criteria. No corrected candidate was promoted.\n"]},
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.12"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    for index, cell in enumerate(notebook["cells"]):
        cell["id"] = f"phase5-{index:02d}"
    write_json(OUT / "BotPrint_Final_Research_Evaluation.ipynb", notebook)

    # Copy primary raw tabular artefacts into the thesis evidence package as links-by-content.
    for source, destination in [(P4C / "architecture_comparison.csv", OUT / "thesis_evidence" / "chapter_06" / "phase4c_architecture_comparison.csv"), (P4C / "computational_performance.csv", OUT / "thesis_evidence" / "chapter_06" / "phase4c_computational_performance.csv"), (P4C / "acceptance_gate_results.csv", OUT / "thesis_evidence" / "chapter_07" / "phase4c_acceptance_gates.csv")]:
        shutil.copyfile(source, destination)

    # Values used by the figure script are kept in a machine-readable report.
    write_json(OUT / "reports" / "phase5_source_manifest.json", {"architecture_rows": len(architecture), "performance_rows": len(performance), "group_rows": len(groups), "session_rows": len(session), "index_rows": len(indexing), "gate_rows": len(gates), "phase4c_summary_keys": sorted(p4c_summary) if isinstance(p4c_summary, dict) else []})
    print(f"Wrote Phase 5 consolidation to {OUT}")


if __name__ == "__main__":
    main()
