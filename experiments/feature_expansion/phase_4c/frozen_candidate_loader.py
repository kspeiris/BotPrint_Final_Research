"""Pre-collection verification for the Phase 4B.4 frozen candidates.

This module is deliberately read-only with respect to Phase 4B.  It verifies
the validation-only freeze, contract/source hashes, golden outputs and the
frozen statistical detector before Phase 4C collection is allowed to start.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P4B = ROOT / "experiments/feature_expansion/phase_4b"
P4B4 = P4B / "phase_4b_4"
REPORTS = HERE / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(P4B))

from canonical_feature_transform import CONTRACTS, F12, contract_hash, transform_pair  # noqa: E402
from final_candidate_inference import FinalCandidateInference  # noqa: E402
from phase4b4_common import load_development, pair_records  # noqa: E402


EXPECTED = {
    "B_genuine_F12": {
        "contract_key": "B",
        "contract_hash": "65d02bc88af12d65cf5c614733736b0e51193e0650345a4391b3937e53937eb3",
        "threshold": 0.85,
        "feature_count": 42,
        "bytes": 7339,
    },
    "C_minimal_abs": {
        "contract_key": "C",
        "contract_hash": "6bfbe4d2acbd761ccc6a4826e2c06d287a6f3e6492b0525e72868731499987b1",
        "threshold": 0.95,
        "feature_count": 12,
        "bytes": 3979,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(name: str, actual: Any, expected: Any, checks: dict[str, bool], details: dict[str, Any]) -> None:
    passed = actual == expected
    checks[name] = bool(passed)
    details[name] = {"actual": actual, "expected": expected, "passed": bool(passed)}


def _golden_checks(checks: dict[str, bool], details: dict[str, Any]) -> None:
    frame = load_development()
    records, pairs, _ = pair_records(frame)
    for candidate, key in (("B_genuine_F12", "B"), ("C_minimal_abs", "C")):
        inference = FinalCandidateInference(candidate)
        golden_path = P4B4 / f"phase_4b_4_{key}_golden_predictions.json"
        golden = json.loads(golden_path.read_text())
        observed = [
            inference.classify_pair(records[left], records[right], str(records[left]["session_id"]), str(records[right]["session_id"]))
            for left, right in pairs[:4]
        ]
        probability_diffs = [
            abs(float(left["probability_class_1"]) - float(right["probability_class_1"]))
            for left, right in zip(observed, golden)
        ]
        passed = len(observed) == len(golden) and max(probability_diffs or [0.0]) <= 1e-12 and all(
            left["prediction"] == right["prediction"] for left, right in zip(observed, golden)
        )
        checks[f"{candidate}_golden_predictions"] = passed
        details[f"{candidate}_golden_predictions"] = {
            "pairs_checked": len(observed),
            "max_probability_difference": max(probability_diffs or [0.0]),
            "passed": passed,
        }

    for candidate, key in (("B_genuine_F12", "B"), ("C_minimal_abs", "C")):
        inference = FinalCandidateInference(candidate)
        sample = pairs[:20]
        batch = inference.classify_batch(records, sample)
        scalar = [
            inference.classify_pair(records[left], records[right], str(left), str(right))
            for left, right in sample
        ]
        differences = [
            abs(float(a["probability_class_1"]) - float(b["probability_class_1"]))
            for a, b in zip(batch, scalar)
        ]
        checks[f"{candidate}_scalar_batch_parity"] = max(differences or [0.0]) <= 1e-12
        details[f"{candidate}_scalar_batch_parity"] = {
            "pairs_checked": len(sample),
            "max_probability_difference": max(differences or [0.0]),
            "passed": checks[f"{candidate}_scalar_batch_parity"],
        }

    inference = FinalCandidateInference("B_genuine_F12")
    left, right = dict(records[0]), dict(records[1])
    reversed_left = inference.classify_pair(right, left)
    forward = inference.classify_pair(left, right)
    missing = dict(left); missing[F12[0]] = np.nan
    nonfinite = dict(left); nonfinite[F12[0]] = np.inf
    checks["pair_symmetry"] = abs(float(forward["probability_class_1"]) - float(reversed_left["probability_class_1"])) <= 1e-12
    checks["missing_input_abstention"] = not inference.classify_pair(missing, right)["eligible"]
    checks["nonfinite_input_abstention"] = not inference.classify_pair(nonfinite, right)["eligible"]
    details["input_policy"] = {
        "pair_symmetry": checks["pair_symmetry"],
        "missing_input_abstention": checks["missing_input_abstention"],
        "nonfinite_input_abstention": checks["nonfinite_input_abstention"],
    }


def verify() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    blockers: list[str] = []
    freeze_path = P4B / "phase_4b_4_candidate_freeze.json"
    protocol_json = P4B4 / "fresh_validation_protocol.json"
    protocol_md = P4B4 / "fresh_validation_protocol.md"
    required = [freeze_path, protocol_json, protocol_md, P4B / "canonical_feature_transform.py", P4B / "phase4b3_common.py"]
    for path in required:
        checks[f"file:{path.relative_to(ROOT)}"] = path.is_file()
        if not path.is_file(): blockers.append(f"missing required file: {path}")
    if blockers:
        result = {"status": "BLOCKED", "checks": checks, "details": details, "blockers": blockers}
        (REPORTS / "pre_collection_verification.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return result

    freeze = json.loads(freeze_path.read_text())
    protocol = json.loads(protocol_json.read_text())
    _check("freeze_status", freeze.get("status"), "frozen_for_fresh_independent_validation_not_for_deployment", checks, details)
    _check("freeze_scope", freeze.get("freeze_scope"), "fresh independent validation only; not deployment", checks, details)
    _check("locked_validation_420_opened", freeze["approved_cohort"].get("locked_validation_420_opened"), False, checks, details)
    _check("phase4_observations_used", freeze["approved_cohort"].get("phase4_observations_used"), False, checks, details)
    _check("protocol_status", protocol.get("status"), "frozen_before_fresh_collection", checks, details)
    _check("protocol_hash", sha256(protocol_md), freeze["validation_protocol"].get("sha256"), checks, details)
    _check("protocol_target", protocol.get("target_sessions"), 240, checks, details)
    _check("protocol_acceptance_recall", protocol["acceptance_criteria"].get("positive_recall_min"), 0.80, checks, details)
    _check("protocol_acceptance_f1", protocol["acceptance_criteria"].get("positive_f1_min"), 0.70, checks, details)
    _check("protocol_acceptance_fpr", protocol["acceptance_criteria"].get("fpr_max"), 0.05, checks, details)
    _check("protocol_index_tolerance", protocol["acceptance_criteria"].get("indexed_recall_retention_min"), 0.95, checks, details)

    for candidate, expected in EXPECTED.items():
        artifact_path = P4B / "models/phase_4b_4" / f"{candidate}.joblib"
        artifact = joblib.load(artifact_path) if artifact_path.is_file() else {}
        model = artifact.get("model")
        candidate_freeze = freeze["candidates"].get(candidate, {})
        _check(f"{candidate}_model_exists", artifact_path.is_file(), True, checks, details)
        if artifact_path.is_file():
            _check(f"{candidate}_model_sha256", sha256(artifact_path), candidate_freeze.get("model_sha256"), checks, details)
            _check(f"{candidate}_model_size", artifact_path.stat().st_size, expected["bytes"], checks, details)
            _check(f"{candidate}_contract_hash", artifact.get("contract_hash"), expected["contract_hash"], checks, details)
            _check(f"{candidate}_freeze_contract_hash", candidate_freeze.get("contract_hash"), expected["contract_hash"], checks, details)
            _check(f"{candidate}_threshold", float(artifact.get("threshold")), expected["threshold"], checks, details)
            _check(f"{candidate}_class_order", list(map(int, model.classes_)), [0, 1], checks, details)
            _check(f"{candidate}_feature_count", len(artifact.get("feature_columns", [])), expected["feature_count"], checks, details)
            _check(f"{candidate}_canonical_contract_hash", contract_hash(CONTRACTS[expected["contract_key"]]), expected["contract_hash"], checks, details)
            source_hashes = candidate_freeze.get("source_code_hashes", {})
            for relative, expected_hash in source_hashes.items():
                path = P4B / relative
                key = f"{candidate}_source:{relative}"
                actual_hash = sha256(path) if path.is_file() else None
                _check(key, actual_hash, expected_hash, checks, details)

    original = freeze["original_contract_reference"]
    original_path = ROOT / original["model_path"]
    _check("candidate_A_original_model_exists", original_path.is_file(), True, checks, details)
    if original_path.is_file(): _check("candidate_A_original_model_sha256", sha256(original_path), original["model_sha256"], checks, details)

    stat_metadata_path = ROOT / "models/research_hybrid/hybrid_policy_metadata.json"
    stat_freeze_path = ROOT / "validation/hybrid_refinement/candidate_freeze.json"
    stat_metadata = json.loads(stat_metadata_path.read_text()) if stat_metadata_path.is_file() else {}
    stat_freeze = json.loads(stat_freeze_path.read_text()) if stat_freeze_path.is_file() else {}
    _check("statistical_metadata_exists", stat_metadata_path.is_file(), True, checks, details)
    _check("statistical_freeze_exists", stat_freeze_path.is_file(), True, checks, details)
    _check("statistical_threshold", stat_metadata.get("operating_thresholds", {}).get("statistical_temporal"), 0.85, checks, details)
    _check("statistical_index_tolerance", stat_metadata.get("index_tolerance_ms"), 100.0, checks, details)
    _check("statistical_clock_required", stat_freeze.get("eligibility", {}).get("required"), "both sessions pass V3.1 clock_audit and have matching workload identifiers", checks, details)
    _check("statistical_group_policy", stat_freeze.get("frozen_candidates", {}).get("statistical_temporal", {}).get("index_tolerance_ms"), 100.0, checks, details)

    try:
        _golden_checks(checks, details)
    except Exception as error:
        checks["golden_and_parity_execution"] = False
        details["golden_and_parity_execution"] = {"error": repr(error), "passed": False}
        blockers.append(f"golden/parity verification error: {error}")

    for name, passed in checks.items():
        if not passed: blockers.append(name)
    result = {
        "status": "PASS" if not blockers else "BLOCKED",
        "checked_files": [str(path.relative_to(ROOT)) for path in required],
        "checks": checks,
        "details": details,
        "blockers": sorted(set(blockers)),
        "phase4c_data_present_before_collection": False,
    }
    (REPORTS / "pre_collection_verification.json").write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
