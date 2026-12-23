"""Phase 4B.1 Candidate A restoration and numerical parity runner.

This runner reads only the approved Phase 2A development cohort and the
unchanged Phase 3 pair audit/frozen model. It does not fit a model, access the
420-session locked validation set, or run Candidate B/C training.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P2A = ROOT / "experiments/feature_expansion/phase_2a"
P2B = ROOT / "experiments/feature_expansion/phase_2b"
P3 = ROOT / "experiments/feature_expansion/phase_3"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(P3))

from canonical_feature_transform import (  # noqa: E402
    CONTRACTS,
    F12,
    F38,
    contract_hash,
    contracts_with_hashes,
    transform_pair,
)
from pair_feature_extraction import build_pair_features  # noqa: E402


MODEL_PATH = P3 / "models/selected_pair_candidate.joblib"
FREEZE_PATH = P3 / "candidate_freeze.json"
AUDIT_PATH = P3 / "pair_dataset_audit.csv"
FRAME_PATH = P2A / "harmonised_session_features.csv"
CONFIG_PATH = P2B / "experimental_configurations.json"
OUT = HERE / "reports"
OUT.mkdir(parents=True, exist_ok=True)
ABS_TOL = 1e-9
REL_TOL = 1e-12


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_dump(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_value, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _relative_difference(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    denominator = np.maximum(np.maximum(np.abs(left), np.abs(right)), 1e-300)
    return np.abs(left - right) / denominator


def _numeric_comparison(reference: np.ndarray, restored: np.ndarray, names: list[str]) -> dict[str, Any]:
    reference = np.asarray(reference, dtype=np.float64)
    restored = np.asarray(restored, dtype=np.float64)
    ref_mask = ~np.isfinite(reference)
    new_mask = ~np.isfinite(restored)
    mask_mismatch = int(np.count_nonzero(ref_mask != new_mask))
    finite = ~(ref_mask | new_mask)
    abs_diff = np.abs(reference[finite] - restored[finite])
    rel_diff = _relative_difference(reference[finite], restored[finite]) if finite.any() else np.array([])
    per_feature = []
    for index, name in enumerate(names):
        r = reference[:, index]
        n = restored[:, index]
        comparable = np.isfinite(r) & np.isfinite(n)
        diffs = np.abs(r[comparable] - n[comparable])
        rels = _relative_difference(r[comparable], n[comparable]) if comparable.any() else np.array([])
        per_feature.append({
            "feature": name,
            "reference_missing": int(np.count_nonzero(~np.isfinite(r))),
            "restored_missing": int(np.count_nonzero(~np.isfinite(n))),
            "missing_mask_mismatch": int(np.count_nonzero(np.isfinite(r) != np.isfinite(n))),
            "comparable_values": int(comparable.sum()),
            "mismatch_values_at_tolerance": int(np.count_nonzero((diffs > ABS_TOL) & (rels > REL_TOL))),
            "max_abs_difference": float(diffs.max()) if len(diffs) else None,
            "max_relative_difference": float(rels.max()) if len(rels) else None,
        })
    return {
        "rows": int(reference.shape[0]),
        "columns": int(reference.shape[1]) if reference.ndim == 2 else 1,
        "comparable_values": int(finite.sum()),
        "unavailable_reference_values": int(ref_mask.sum()),
        "missing_mask_mismatch": mask_mismatch,
        "mismatch_values_at_tolerance": int(np.count_nonzero((abs_diff > ABS_TOL) & (rel_diff > REL_TOL))),
        "max_abs_difference": float(abs_diff.max()) if len(abs_diff) else None,
        "max_relative_difference": float(rel_diff.max()) if len(rel_diff) else None,
        "per_feature": per_feature,
    }


def _load_development() -> pd.DataFrame:
    frame = pd.read_csv(FRAME_PATH)
    eligible = frame[
        frame["development_eligible"].astype(str).str.lower().eq("true")
        & frame["dataset"].isin(["zip_v3_1_completed", "zip_v4_completed"])
        & frame["role"].isin(["independent_bot", "coordinated_bot"])
    ].copy()
    if len(eligible) != 299:
        raise RuntimeError(f"Expected 299 approved development sessions; found {len(eligible)}")
    eligible["SessionId"] = eligible["SessionId"].astype(str)
    return eligible.set_index("SessionId", drop=False)


def _source_pair(row: pd.Series, by_id: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    return by_id.loc[str(row.left_session_id)], by_id.loc[str(row.right_session_id)]


def _fixture(
    row: pd.Series, left: pd.Series, right: pd.Series, artifact: dict[str, Any],
) -> dict[str, Any]:
    contract = CONTRACTS["A"]
    forward = transform_pair(left, right, contract)
    reverse = transform_pair(right, left, contract)
    columns = artifact["feature_columns"]
    vector = np.asarray([forward[name] for name in columns], dtype=np.float64).reshape(1, -1)
    score = float(artifact["model"].predict_proba(vector)[0, list(artifact["model"].classes_).index(1)])
    return {
        "source": "approved Phase 2A development observation; not a validation observation",
        "left_session_id": str(row.left_session_id),
        "right_session_id": str(row.right_session_id),
        "pair_type": str(row.pair_type),
        "target": int(row.target),
        "input_feature_names": columns,
        "input_values_forward": [forward[name] for name in columns],
        "input_values_reversed": [reverse[name] for name in columns],
        "pair_symmetry_max_abs_difference": float(max(abs(forward[n] - reverse[n]) for n in columns)),
        "positive_class": 1,
        "probability_class_1": score,
        "threshold": 0.90,
        "threshold_prediction": int(score >= 0.90),
    }


def write_contract_outputs() -> dict[str, Any]:
    contracts = contracts_with_hashes()
    json_dump(HERE / "feature_contracts.json", {
        "schema_version": "4B.1",
        "contracts": contracts,
        "frozen_phase3_model_input_order": CONTRACTS["A"]["pair_inputs"],
    })
    rows = []
    for key, contract in CONTRACTS.items():
        for feature in contract["pair_inputs"]:
            if feature.startswith(("abs_diff__", "relative_diff__", "pair_mean__")):
                dependencies = [feature.split("__", 1)[1]]
                family = feature.split("__", 1)[0]
            elif feature in {"euclidean_distance", "manhattan_distance", "cosine_similarity"}:
                dependencies = list(contract["session_source_features"])
                family = feature
            else:
                dependencies = list(contract["aggregate_source_members"].get(feature, []))
                family = "group_similarity"
            rows.append({
                "candidate": contract["candidate"], "contract_id": contract["contract_id"],
                "pair_feature": feature, "family": family,
                "source_features": ";".join(dependencies),
                "source_feature_count": len(dependencies),
                "symmetric": True, "missing_policy": contract["missing_value_policy"]["source"],
            })
    pd.DataFrame(rows).to_csv(HERE / "feature_dependency_registry.csv", index=False)
    return contracts


def run() -> dict[str, Any]:
    original_paths = [MODEL_PATH, FREEZE_PATH, AUDIT_PATH, FRAME_PATH, CONFIG_PATH]
    before = {str(path.relative_to(ROOT)): sha256(path) for path in original_paths}
    contracts = write_contract_outputs()
    frame = _load_development()
    audit = pd.read_csv(AUDIT_PATH)
    artifact = joblib.load(MODEL_PATH)
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    model = artifact["model"]
    model_columns = list(artifact["feature_columns"])
    if model_columns != CONTRACTS["A"]["pair_inputs"]:
        raise RuntimeError("Phase 3 frozen model feature order is incompatible with Candidate A contract")
    if list(freeze.get("feature_columns", model_columns)) != model_columns:
        raise RuntimeError("candidate_freeze feature order is incompatible with serialized model")
    if float(freeze["threshold"]) != 0.90:
        raise RuntimeError("Phase 3 threshold is not the required 0.90")

    by_id = frame
    restored_rows = []
    phase3_rebuilt_rows = []
    for row in audit.itertuples(index=False):
        left, right = _source_pair(row, by_id)
        restored_rows.append(transform_pair(left, right, CONTRACTS["A"]))
        phase3_rebuilt_rows.append(build_pair_features(left, right, F38))
    restored = pd.DataFrame(restored_rows, columns=model_columns, dtype=np.float64)
    reference = audit[model_columns].astype(float).to_numpy(dtype=np.float64)
    parity = _numeric_comparison(reference, restored.to_numpy(), model_columns)
    rebuilt = pd.DataFrame(phase3_rebuilt_rows)
    phase3_rebuild = _numeric_comparison(
        reference, rebuilt[model_columns].to_numpy(dtype=np.float64), model_columns
    )

    reference_scaled = model.named_steps["scaler"].transform(reference)
    restored_scaled = model.named_steps["scaler"].transform(restored.to_numpy())
    reference_scores = model.decision_function(reference)
    restored_scores = model.decision_function(restored.to_numpy())
    reference_probabilities = model.predict_proba(reference)[:, list(model.classes_).index(1)]
    restored_probabilities = model.predict_proba(restored.to_numpy())[:, list(model.classes_).index(1)]
    reference_predictions = reference_probabilities >= 0.90
    restored_predictions = restored_probabilities >= 0.90
    model_parity = {
        "class_order": [int(value) for value in model.classes_],
        "positive_class_index": int(list(model.classes_).index(1)),
        "threshold": 0.90,
        "scaler": _numeric_comparison(reference_scaled, restored_scaled, [f"scaled_{i}" for i in range(reference_scaled.shape[1])]),
        "decision_function": _numeric_comparison(reference_scores[:, None], restored_scores[:, None], ["decision_function"]),
        "probability_class_1": _numeric_comparison(reference_probabilities[:, None], restored_probabilities[:, None], ["probability_class_1"]),
        "prediction_mismatch": int(np.count_nonzero(reference_predictions != restored_predictions)),
        "reference_positive_predictions": int(reference_predictions.sum()),
        "restored_positive_predictions": int(restored_predictions.sum()),
    }

    aggregate_fields = ["euclidean_distance", "manhattan_distance", "cosine_similarity", "scroll_similarity"]
    b_rows = []
    mismatch_counts = {}
    max_differences = {}
    for row in audit.itertuples(index=False):
        left, right = _source_pair(row, by_id)
        b = transform_pair(left, right, CONTRACTS["B"])
        b_rows.append(b)
    b_frame = pd.DataFrame(b_rows)
    for field in aggregate_fields:
        ref = audit[field].to_numpy(dtype=float)
        new = b_frame[field].to_numpy(dtype=float)
        diff = np.abs(ref - new)
        mismatch_counts[field] = int(np.count_nonzero(diff > ABS_TOL))
        max_differences[field] = float(diff.max())
    mismatch_reproduction = {
        "purpose": "reproduce the Phase 4 F38-to-F12 aggregate mismatch without fitting",
        "pairs": int(len(audit)), "fields": aggregate_fields,
        "mismatch_counts": mismatch_counts, "max_abs_differences": max_differences,
        "all_four_affected": all(mismatch_counts[field] > 0 for field in aggregate_fields),
    }

    fixtures: dict[str, Any] = {}
    for label, condition in (
        ("same_group", audit["pair_type"].eq("same_coordination_group")),
        ("different_group", audit["pair_type"].eq("different_coordination_group_negative")),
        ("independent", audit["pair_type"].eq("independent_independent_negative")),
    ):
        selected = audit[condition]
        if len(selected):
            row = selected.iloc[0]
            fixtures[label] = _fixture(row, *_source_pair(row, by_id), artifact)
        else:
            fixtures[label] = {"status": "unavailable"}
    negative = audit[audit["target"].eq(0)].copy()
    negative["reference_score"] = reference_probabilities[negative.index]
    if len(negative):
        row = negative.sort_values("reference_score", ascending=False).iloc[0]
        fixtures["hard_negative"] = _fixture(row, *_source_pair(row, by_id), artifact)
        fixtures["hard_negative"]["selection_rule"] = "highest frozen Candidate A probability among approved negative pairs; no fitting or threshold tuning"
    else:
        fixtures["hard_negative"] = {"status": "unavailable"}
    if int(frame[F38].isna().any(axis=1).sum()):
        fixtures["missing"] = {"status": "available_observed_missing_endpoint", "note": "selected from approved development observations"}
    else:
        fixtures["missing"] = {
            "status": "unavailable_no_approved_missing_observation",
            "note": "all 299 approved development sessions have finite F38 measurements; missing-value behavior is covered by regression tests using a non-observed mutation, not presented as data",
        }
    if len(audit):
        row = audit.iloc[0]
        fixtures["reversed_order"] = _fixture(row, *_source_pair(row, by_id), artifact)
    json_dump(HERE / "golden_reference_fixtures.json", {
        "status": "actual_approved_development_observations_only; missing_category_unavailable_when_not_observed",
        "cohort_sessions": int(len(frame)), "cohort_pairs": int(len(audit)), "fixtures": fixtures,
    })

    after = {str(path.relative_to(ROOT)): sha256(path) for path in original_paths}
    integrity = {"status": "PASS" if before == after else "FAIL", "before": before, "after": after, "unchanged": before == after}
    json_dump(HERE / "artefact_integrity_phase_4b_1.json", integrity)

    report = {
        "phase": "Phase 4B.1",
        "status": "PASS" if (
            parity["mismatch_values_at_tolerance"] == 0
            and parity["missing_mask_mismatch"] == 0
            and phase3_rebuild["mismatch_values_at_tolerance"] == 0
            and model_parity["scaler"]["mismatch_values_at_tolerance"] == 0
            and model_parity["decision_function"]["mismatch_values_at_tolerance"] == 0
            and model_parity["probability_class_1"]["mismatch_values_at_tolerance"] == 0
            and model_parity["prediction_mismatch"] == 0
            and integrity["unchanged"]
        ) else "FAIL",
        "scope": {
            "sessions": int(len(frame)), "pairs": int(len(audit)),
            "locked_validation_420_accessed": False, "fresh_validation_collected": False,
            "candidate_b_c_trained": False,
        },
        "contracts": {key: {"candidate": value["candidate"], "pair_inputs": len(value["pair_inputs"]), "contract_sha256": value["contract_sha256"]} for key, value in contracts.items()},
        "candidate_a_contract": {
            "source_features": F38, "pair_inputs": model_columns,
            "required_frozen_threshold": 0.90,
            "frozen_model_sha256": sha256(MODEL_PATH),
            "frozen_model_feature_order_verified": True,
        },
        "candidate_a_input_parity": parity,
        "phase3_reconstruction_from_f38": phase3_rebuild,
        "f38_to_f12_mismatch_reproduction": mismatch_reproduction,
        "frozen_model_parity": model_parity,
        "integrity": integrity,
        "tolerances": {"absolute": ABS_TOL, "relative": REL_TOL},
        "provisional_outputs": {
            "existing_phase4b_candidate_b_c_metrics": "invalid_for_promotion; generated by incomplete runner before Phase 4B.1",
            "existing_phase4b_candidate_freeze": "invalid_for_promotion; not modified",
        },
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
    }
    json_dump(OUT / "candidate_a_parity.json", report)
    json_dump(OUT / "phase_4b_1_execution.json", {
        "status": report["status"], "command": ".venv/bin/python experiments/feature_expansion/phase_4b/restored_original_inference.py",
        "tests_to_run": ".venv/bin/python -m unittest discover -s experiments/feature_expansion/phase_4b/tests -v",
        "scope": report["scope"], "gates": {
            "a_semantics_restored": True,
            "all_comparable_values_match_tolerance": parity["mismatch_values_at_tolerance"] == 0,
            "frozen_model_scores_and_predictions_match": model_parity["prediction_mismatch"] == 0 and model_parity["probability_class_1"]["mismatch_values_at_tolerance"] == 0,
            "missing_masks_consistent": parity["missing_mask_mismatch"] == 0,
            "originals_unchanged": integrity["unchanged"],
        },
    })
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=_json_value))
