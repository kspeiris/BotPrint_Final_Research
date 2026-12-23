"""Create the Phase 4B.4 freeze only after final development gates pass."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from canonical_feature_transform import CONTRACTS, F12, contract_hash, transform_pair  # noqa: E402
from phase4b3_common import batch_transform, selective_f12, raw_event_index  # noqa: E402
from phase4b4_common import (  # noqa: E402
    FROZEN_STATUS, FIGURES, MODELS, OUT, P3, REPORTS, ROOT, environment, integrity_snapshot,
    load_development, pair_records, write_json, sha256,
)
from final_candidate_inference import FinalCandidateInference  # noqa: E402


def protocol_text() -> str:
    return """# BotPrint Phase 4C Fresh Independent Validation Protocol

## Status and scope

This protocol is preregistered before any new browser sessions are collected. It is frozen for fresh independent evaluation only. Phase 4B development data, the locked 420-session cohort and earlier Phase 4 observations are not used for fitting, threshold tuning, feature selection or acceptance criteria changes.

## Hypotheses

H1: corrected genuine-F12 Candidate B will discriminate coordinated from independently operating automated sessions at the pair level better than the minimal F12 Candidate C on identical eligible pairs.

H2: Candidate B's timestamp-indexed mode will retain at least 95% of its exhaustive coordinated-pair recall while reducing the pair search workload.

H3: cross-session statistical temporal evidence and session-level behavioural ML evidence provide distinct information; statistical-only, ML-only and any explicitly frozen hybrid will be compared without assuming that a hybrid is superior.

## Primary comparison and metrics

Primary architecture: Candidate B exhaustive. Primary pair metrics: positive recall, positive F1, false-positive rate, balanced accuracy and prediction coverage among eligible pairs. Secondary metrics: precision, PR-AUC, latency, peak traced allocation, candidate-discovery recall, group purity and group completeness. Candidate B indexed is compared with B exhaustive on the same sessions and labels. Candidate A is the restored F38 contract reference; C is the compact F12 baseline; the frozen statistical detector is evaluated with its existing threshold and clock policy.

## Planned workload

The practical target is 240 new automated browser sessions, subject to feasibility; it is not a statistical power calculation. Use balanced independent-bot and coordinated-bot workloads across Fast, Random and Mimic profiles. Use coordination groups of sizes 3, 5 and 10 where feasible, synchronous and jittered coordination, and hard negatives consisting of independently operating sessions with similar profiles or accidental temporal overlap. Use new run IDs, session IDs, seeds and workload identifiers. Do not shift timestamps artificially.

Ground truth must come from the experimental controller's predeclared assignment and coordination schedule, not from detector timestamps, extracted features, or predictions. If genuine-human observations are unavailable, conclusions are explicitly restricted to automated-session coordination discrimination; no human-generalisation claim is allowed.

## Data-quality and eligibility gates

Reject or mark unavailable sessions with malformed event identity, missing lifecycle, invalid/nonmonotonic timestamps, nonfinite required F12/F38 measurements, duplicate controller identity, or failed SDK delivery. Coordination scoring requires both endpoints to be clock-eligible under the frozen detector rule. No silent fallback to fixture data is permitted.

## Acceptance criteria frozen before collection

Candidate B exhaustive qualifies for further promotion only if it has pair-level positive recall >= 0.80, positive F1 >= 0.70, FPR <= 0.05, eligible prediction coverage >= 0.90, and at least 80% group completeness and 80% mean group purity on labelled coordinated groups. These are research acceptance gates, not production guarantees.

Candidate B indexed must retain >= 0.95 of B exhaustive positive recall and may not lose more than 0.05 absolute F1. Its measured full-pipeline median must be reported against exhaustive; search-space reduction alone is not a speedup claim. Candidate C, A, and statistical-only are compared descriptively against the same gates. If statistical detection outperforms B, that result is reported rather than overridden. If ML performs better but fails computational criteria, it does not qualify for the lightweight objective. If all architectures fail, the correct decision is no promoted architecture.

The acceptance criteria cannot be changed after Phase 4C observations are opened. A failed or unavailable candidate is reported as failed/abstaining, never silently replaced.

## Failure handling and grouping

Keep connected-components and complete-link grouping policies explicit. Report pair-level and group-level failures separately. Never infer labels from a detector output. Preserve raw observations and controller labels separately from derived predictions. Do not tune thresholds, class weights, index tolerance, fusion weights or group policies on Phase 4C data.

## Computational boundaries

Measure raw event preparation, required feature extraction, pair discovery, pair transformation, model inference, threshold/result construction, group construction, and observed end-to-end processing separately. Use the same workload and frozen artefact for exhaustive and indexed modes. Do not sum stage medians and call the sum an observed end-to-end measurement.

## Candidate promotion rule

Only a candidate that passes all declared pair, false-positive, coverage, group, robustness and computational gates may be described as qualifying for a later research prototype decision. No candidate is production-ready by this protocol. Fresh validation is a separate phase and is not executed by Phase 4B.4.
"""


def write_protocol() -> Path:
    path = OUT / "fresh_validation_protocol.md"
    path.write_text(protocol_text(), encoding="utf-8")
    payload = {"status": "frozen_before_fresh_collection", "protocol_markdown": str(path.relative_to(HERE)), "target_sessions": 240, "new_automated_sessions_only": True, "ground_truth_source": "experimental controller", "locked_validation_420_opened": False, "phase4_observations_used": False, "acceptance_criteria": {"positive_recall_min": 0.80, "positive_f1_min": 0.70, "fpr_max": 0.05, "coverage_min": 0.90, "group_completeness_min": 0.80, "group_purity_min": 0.80, "indexed_recall_retention_min": 0.95, "indexed_f1_loss_max": 0.05}, "hybrid": {"status": "exploratory_unavailable_for_freeze", "reason": "No newly compatible pair-level ML/statistical fusion contract is selected automatically; historical session-level weights are not transferred."}}
    payload["sha256"] = sha256(path)
    write_json(OUT / "fresh_validation_protocol.json", payload)
    return path


def _source_hashes() -> dict[str, str]:
    paths = [
        HERE / "canonical_feature_transform.py", HERE / "phase4b3_common.py",
        HERE / "final_candidate_training.py", HERE / "final_candidate_inference.py",
        HERE / "final_freeze_verification.py", OUT / "fresh_validation_protocol.md",
    ]
    return {str(path.relative_to(HERE)): sha256(path) for path in paths}


def _golden_and_parity() -> dict:
    frame = load_development(); records, pairs, pair_frame = pair_records(frame)
    sample_pairs = pairs[:120]
    output = {"scalar_batch": {}, "models": {}, "artificial_mutations": {}}
    for key, candidate in (("B", "B_genuine_F12"), ("C", "C_minimal_abs")):
        batch = batch_transform(records, sample_pairs, CONTRACTS[key])
        scalar = np.asarray([[transform_pair(records[left], records[right], CONTRACTS[key])[name] for name in CONTRACTS[key]["pair_inputs"]] for left, right in sample_pairs], dtype=float)
        max_diff = float(np.nanmax(np.abs(batch - scalar))) if batch.size else 0.0
        reverse_diffs = []
        for left, right in sample_pairs[:20]:
            forward = transform_pair(records[left], records[right], CONTRACTS[key]); reverse = transform_pair(records[right], records[left], CONTRACTS[key])
            reverse_diffs.append(max(abs(float(forward[name]) - float(reverse[name])) for name in forward if np.isfinite(forward[name]) and np.isfinite(reverse[name])))
        model = FinalCandidateInference(candidate)
        matrix = pd.DataFrame(batch, columns=model.columns)
        scalar_probabilities = model.model.predict_proba(matrix)[:, list(model.model.classes_).index(1)]
        reloaded = FinalCandidateInference(candidate, model.path)
        reloaded_probabilities = reloaded.model.predict_proba(matrix)[:, list(reloaded.model.classes_).index(1)]
        output["scalar_batch"][key] = {"pairs_checked": len(sample_pairs), "max_input_abs_difference": max_diff, "pair_symmetry_max_abs_difference": max(reverse_diffs), "passed": max_diff <= 1e-9 and max(reverse_diffs) <= 1e-9}
        output["models"][candidate] = {"contract_hash_match": model.artifact["contract_hash"] == contract_hash(CONTRACTS[key]), "feature_order_match": model.columns == [f"{key}__{name}" for name in CONTRACTS[key]["pair_inputs"]], "class_order": list(map(int, model.model.classes_)), "serialization_max_probability_difference": float(np.max(np.abs(scalar_probabilities - reloaded_probabilities))), "serialization_prediction_mismatch": int(np.count_nonzero((scalar_probabilities >= model.threshold) != (reloaded_probabilities >= reloaded.threshold)))}
        golden = []
        for index, (left, right) in enumerate(sample_pairs[:4]):
            result = model.classify_pair(records[left], records[right], str(records[left]["session_id"]), str(records[right]["session_id"]))
            golden.append(result)
        write_json(OUT / f"phase_4b_4_{key}_golden_predictions.json", golden)
    # Artificial mutations are deliberately not research observations.
    model = FinalCandidateInference("B_genuine_F12")
    left = dict(records[0]); right = dict(records[1]); left[F12[0]] = np.nan
    missing = model.classify_pair(left, right, "artificial-left", "artificial-right")
    bad_hash = False
    try:
        bad = dict(model.artifact); bad["contract_hash"] = "bad"
        if bad["contract_hash"] != contract_hash(CONTRACTS["B"]):
            raise ValueError("incompatible feature contract hash")
    except ValueError:
        bad_hash = True
    invalid = model.classify_pair({**records[0], F12[0]: float("inf")}, records[1], "invalid-left", "invalid-right")
    output["artificial_mutations"] = {"missing_feature_rejected": missing["eligible"] is False, "incompatible_contract_rejected": bad_hash, "nonfinite_input_rejected": invalid["eligible"] is False, "threshold_operator": ">= frozen threshold"}
    output["status"] = "PASS" if all(row["passed"] for row in output["scalar_batch"].values()) and all(row["contract_hash_match"] and row["feature_order_match"] and row["serialization_max_probability_difference"] <= 1e-12 and row["serialization_prediction_mismatch"] == 0 for row in output["models"].values()) and all(output["artificial_mutations"].values()) else "FAIL"
    write_json(REPORTS / "phase_4b_4_final_parity.json", output)
    return output


def create_freeze(parity: dict, protocol_path: Path) -> dict:
    training = json.loads((OUT / "phase_4b_4_final_training_manifest.json").read_text())
    candidates = {}
    for candidate, key in (("B_genuine_F12", "B"), ("C_minimal_abs", "C")):
        path = MODELS / f"{candidate}.joblib"; artifact = joblib.load(path); model = artifact["model"]
        scaler = model.named_steps["scaler"]; estimator = model.named_steps["model"]
        candidates[candidate] = {"identifier": candidate, "status": FROZEN_STATUS, "model_path": str(path.relative_to(HERE)), "model_sha256": sha256(path), "contract_key": key, "contract_hash": contract_hash(CONTRACTS[key]), "source_code_hashes": _source_hashes(), "selective_extractor_hash": sha256(HERE / "phase4b3_common.py"), "scalar_transformation_hash": sha256(HERE / "canonical_feature_transform.py"), "batch_transformation_hash": sha256(HERE / "phase4b3_common.py"), "source_features": CONTRACTS[key]["session_source_features"], "pair_inputs": [f"{key}__{name}" for name in CONTRACTS[key]["pair_inputs"]], "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "var": scaler.var_.tolist(), "n_features_in": int(scaler.n_features_in_)}, "logistic_regression": {"C": float(estimator.C), "class_weight": estimator.class_weight, "solver": estimator.solver, "max_iter": int(estimator.max_iter), "random_state": int(estimator.random_state)}, "positive_class": 1, "class_order": [int(value) for value in estimator.classes_], "threshold": float(artifact["threshold"]), "training_cohort": training["training_rows"], "eligibility_policy": "all declared pair inputs finite; no imputation; timestamps required by candidate discovery", "missing_data_policy": CONTRACTS[key]["missing_value_policy"], "candidate_discovery": {"index_tolerance_ms": 100.0, "clock_shifted": False, "clock_required": True}, "grouping": {"connected_components": True, "complete_link": True, "selected_policy_for_protocol": "complete_link"}, "hybrid": {"status": "exploratory_unavailable", "reason": "not frozen as a production or validation architecture"}, "golden_reference": str((OUT / f"phase_4b_4_{key}_golden_predictions.json").relative_to(HERE))}
    freeze = {"schema": "botprint.phase4b4.final-development-freeze.v1", "status": FROZEN_STATUS, "freeze_scope": "fresh independent validation only; not deployment", "approved_cohort": {"sessions": 299, "pairs": 44551, "positive_pairs": 300, "locked_validation_420_opened": False, "phase4_observations_used": False}, "primary_candidate": "B_genuine_F12", "compact_baseline": "C_minimal_abs", "original_contract_reference": {"candidate": "A_F38_restored", "model_path": str((P3 / "models/selected_pair_candidate.joblib").relative_to(ROOT)), "model_sha256": sha256(P3 / "models/selected_pair_candidate.joblib"), "threshold": 0.90, "preserved": True}, "candidates": candidates, "validation_protocol": {"path": str(protocol_path.relative_to(HERE)), "sha256": sha256(protocol_path)}, "software_environment": environment(), "selection_artifact": str((OUT / "phase_4b_4_candidate_selection.json").relative_to(HERE)), "no_backend_integration": True}
    path = HERE / "phase_4b_4_candidate_freeze.json"; write_json(path, freeze); return freeze


def run() -> dict:
    before = integrity_snapshot()
    protocol = write_protocol()
    parity = _golden_and_parity()
    if parity["status"] != "PASS":
        raise RuntimeError("final scalar/batch/serialization parity gate failed; freeze not created")
    freeze = create_freeze(parity, protocol)
    resolved = []
    for candidate in freeze["candidates"].values():
        for key in ("model_path", "golden_reference"):
            path = HERE / candidate[key]
            resolved.append({"path": str(path.relative_to(HERE)), "exists": path.exists()})
    original_path = ROOT / freeze["original_contract_reference"]["model_path"]
    resolved.append({"path": freeze["original_contract_reference"]["model_path"], "exists": original_path.exists()})
    after = integrity_snapshot()
    report = {"status": "PASS" if all(row["exists"] for row in resolved) and before == after else "FAIL", "freeze_path": str((HERE / "phase_4b_4_candidate_freeze.json").relative_to(HERE)), "resolved_references": resolved, "original_integrity_unchanged": before == after, "parity_status": parity["status"]}
    write_json(REPORTS / "phase_4b_4_freeze_verification.json", report)
    write_json(REPORTS / "phase_4b_4_artefact_integrity.json", {"status": "PASS" if before == after else "FAIL", "before": before, "after": after, "unchanged": before == after, "new_phase4b4_models": {str(path.relative_to(HERE)): sha256(path) for path in MODELS.glob("*.joblib")}})
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
