"""Execute Phase 4B.2 corrected B/C grouped nested evaluation.

The session grouping is constructed before pair construction. Only pairs whose
two endpoints are in the same outer test fold are evaluated as OOF test pairs;
cross-fold pairs are reported as unevaluated rather than leaking a training
endpoint into an evaluation pair.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P2A = ROOT / "experiments/feature_expansion/phase_2a"
P2B = ROOT / "experiments/feature_expansion/phase_2b"
P3 = ROOT / "experiments/feature_expansion/phase_3"
sys.path.insert(0, str(HERE))

from canonical_feature_transform import (  # noqa: E402
    CONTRACTS,
    F12,
    contract_hash,
    contracts_with_hashes,
    transform_pair,
)
from genuine_f12_training import fit_pipeline as fit_b  # noqa: E402
from minimal_pair_training import fit_pipeline as fit_c  # noqa: E402

SEED = 20261222
OUT = HERE
REPORTS = OUT / "reports"
MODELS = OUT / "models/phase_4b_2"
FIGURES = OUT / "figures/phase_4b_2"
TESTS = OUT / "tests"
for directory in (REPORTS, MODELS, FIGURES, TESTS):
    directory.mkdir(parents=True, exist_ok=True)

CANDIDATES = {"B_genuine_F12": "B", "C_minimal_abs": "C"}
C_VALUES = [0.01, 0.1, 1.0, 10.0]
CLASS_WEIGHTS = [None, "balanced"]
THRESHOLDS = [round(value, 2) for value in np.arange(0.05, 0.951, 0.05)]
OUTER_FOLDS = 5
INNER_FOLDS = 3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True, default=_json_value, allow_nan=False) + "\n",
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


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if value is pd.NA or value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _valid_text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value)
    return None if text in ("", "nan", "None", "<NA>") else text


def load_development() -> pd.DataFrame:
    frame = pd.read_csv(P2A / "harmonised_session_features.csv")
    frame = frame[
        frame["development_eligible"].astype(str).str.lower().eq("true")
        & frame["dataset"].isin(["zip_v3_1_completed", "zip_v4_completed"])
        & frame["role"].isin(["independent_bot", "coordinated_bot"])
    ].copy()
    if len(frame) != 299:
        raise RuntimeError(f"Expected exactly 299 approved development sessions, found {len(frame)}")
    if frame["SessionId"].astype(str).nunique() != 299:
        raise RuntimeError("Approved development session IDs are not unique")
    frame["session_id"] = frame["SessionId"].astype(str)
    frame = frame.sort_values(["record_id", "session_id"], kind="mergesort").reset_index(drop=True)
    return frame


def verify_contracts() -> dict[str, Any]:
    expected = {
        "A": "1140d3bbf000c5cdf6a347e1d7404f4db8a9b453ef71f87653b6944bd65518a3",
        "B": "65d02bc88af12d65cf5c614733736b0e51193e0650345a4391b3937e53937eb3",
        "C": "6bfbe4d2acbd761ccc6a4826e2c06d287a6f3e6492b0525e72868731499987b1",
    }
    saved = json.loads((OUT / "feature_contracts.json").read_text(encoding="utf-8"))
    actual = contracts_with_hashes()
    checks = {}
    for key, expected_hash in expected.items():
        actual_hash = actual[key]["contract_sha256"]
        saved_hash = saved["contracts"][key]["contract_sha256"]
        checks[key] = {"expected": expected_hash, "actual": actual_hash, "saved": saved_hash, "match": actual_hash == expected_hash == saved_hash}
        if not checks[key]["match"]:
            raise RuntimeError(f"Verified contract hash mismatch for {key}")
    if len(CONTRACTS["B"]["session_source_features"]) != 12:
        raise RuntimeError("Candidate B source contract is not F12")
    if len(CONTRACTS["C"]["pair_inputs"]) != 12 or any(not name.startswith("abs_diff__") for name in CONTRACTS["C"]["pair_inputs"]):
        raise RuntimeError("Candidate C contract is not exactly twelve absolute differences")
    return checks


def build_group_manifest(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create hard session groups before any pair construction.

    Collection runs are the hard units. The approved cohort has five runs and
    the batch identifier is one-to-one with run_id. Matched-profile and true
    coordination groups are audited to ensure neither crosses a run boundary.
    """
    required = ["matched_pair_id", "coordination_group_id", "run_id", "batch_id"]
    for column in required:
        if column not in frame:
            raise RuntimeError(f"Missing required grouping metadata: {column}")
    matched = frame["matched_pair_id"].map(_valid_text)
    run = frame["run_id"].map(_valid_text)
    batch = frame["batch_id"].map(_valid_text)
    if matched.isna().any() or run.isna().any() or batch.isna().any():
        raise RuntimeError("A development session lacks a required grouping ID")
    coord = frame["coordination_group_id"].map(_valid_text)
    matched_run_spans = frame.assign(_matched=matched, _run=run).groupby("matched_pair_id")["_run"].nunique()
    coord_frame = frame.assign(_coord=coord, _run=run).dropna(subset=["_coord"])
    coord_run_spans = coord_frame.groupby("_coord")["_run"].nunique()
    coord_matched_spans = coord_frame.groupby("_coord")["matched_pair_id"].nunique()
    if int(matched_run_spans.max()) > 1:
        raise RuntimeError("A matched-profile group crosses collection runs")
    if len(coord_run_spans) and int(coord_run_spans.max()) > 1:
        raise RuntimeError("A true coordination group crosses collection runs")
    if len(coord_matched_spans) and int(coord_matched_spans.max()) > 1:
        raise RuntimeError("A true coordination group crosses matched-profile grouping units")
    if frame.groupby("run_id")["batch_id"].nunique().max() != 1 or frame.groupby("batch_id")["run_id"].nunique().max() != 1:
        raise RuntimeError("run_id and batch_id are not one-to-one in the approved cohort")
    units = sorted(run.unique())
    if len(units) != OUTER_FOLDS:
        raise RuntimeError(f"Expected five collection run units for five outer folds; found {len(units)}")
    rng = np.random.default_rng(SEED)
    shuffled = list(np.asarray(units)[rng.permutation(len(units))])
    fold_map = {unit: index % OUTER_FOLDS for index, unit in enumerate(shuffled)}
    manifest = frame[["session_id", "record_id", "matched_pair_id", "coordination_group_id", "run_id", "batch_id", "role", "dataset"]].copy()
    manifest["group_unit"] = manifest["run_id"].astype(str)
    manifest["outer_fold"] = manifest["group_unit"].map(fold_map).astype(int)
    manifest["coordination_group_within_one_fold"] = manifest.groupby("coordination_group_id")["outer_fold"].transform("nunique").fillna(1).eq(1)
    if not bool(manifest["coordination_group_within_one_fold"].all()):
        raise RuntimeError("Coordination group crosses outer fold")
    run_summary = frame.groupby("run_id")["matched_pair_id"].nunique().to_dict()
    batch_summary = frame.groupby("batch_id")["matched_pair_id"].nunique().to_dict()
    audit = {
        "grouping_unit": "run_id/batch_id collection unit; matched-profile and coordination groups verified contained within one run",
        "hard_group_count": len(units),
        "outer_fold_count": OUTER_FOLDS,
        "outer_fold_session_counts": manifest.groupby("outer_fold").size().astype(int).to_dict(),
        "outer_fold_group_counts": manifest.groupby("outer_fold")["group_unit"].nunique().astype(int).to_dict(),
        "hard_group_sizes": manifest.groupby("group_unit").size().astype(int).value_counts().sort_index().to_dict(),
        "coordination_group_count": int(frame["coordination_group_id"].dropna().nunique()),
        "matched_profile_groups_crossing_runs": int((matched_run_spans > 1).sum()),
        "coordination_groups_crossing_runs": int((coord_run_spans > 1).sum()) if len(coord_run_spans) else 0,
        "coordination_groups_crossing_matched_units": int((coord_matched_spans > 1).sum()) if len(coord_matched_spans) else 0,
        "run_count": int(frame["run_id"].nunique()),
        "batch_count": int(frame["batch_id"].nunique()),
        "run_matched_group_counts": run_summary,
        "batch_matched_group_counts": batch_summary,
        "run_batch_hard_group_decision": "used as hard fold units: five one-to-one run/batch collection units support five outer folds",
    }
    return manifest, audit


def build_pairs(frame: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    records = frame.to_dict("records")
    fold_by_session = manifest.set_index("session_id")["outer_fold"].to_dict()
    rows: list[dict[str, Any]] = []
    for left_index, right_index in combinations(range(len(records)), 2):
        left, right = records[left_index], records[right_index]
        left_session, right_session = str(left["session_id"]), str(right["session_id"])
        left_coord = _valid_text(left.get("coordination_group_id"))
        right_coord = _valid_text(right.get("coordination_group_id"))
        positive = bool(
            left["role"] == "coordinated_bot" and right["role"] == "coordinated_bot"
            and left_coord is not None and left_coord == right_coord
        )
        pair_id = f"{left['record_id']}__{right['record_id']}"
        b_values = transform_pair(left, right, CONTRACTS["B"])
        c_values = transform_pair(left, right, CONTRACTS["C"])
        left_fold = int(fold_by_session[left_session])
        right_fold = int(fold_by_session[right_session])
        rows.append({
            "pair_id": pair_id,
            "left_session_id": left_session,
            "right_session_id": right_session,
            "left_record_id": str(left["record_id"]),
            "right_record_id": str(right["record_id"]),
            "left_group_unit": str(left["run_id"]),
            "right_group_unit": str(right["run_id"]),
            "left_outer_fold": left_fold,
            "right_outer_fold": right_fold,
            "left_coordination_group_id": left_coord,
            "right_coordination_group_id": right_coord,
            "left_run_id": str(left["run_id"]), "right_run_id": str(right["run_id"]),
            "left_batch_id": str(left["batch_id"]), "right_batch_id": str(right["batch_id"]),
            "target": int(positive),
            "pair_type": "same_coordination_group" if positive else "negative",
            "outer_fold": left_fold if left_fold == right_fold else -1,
            **{f"B__{name}": value for name, value in b_values.items()},
            **{f"C__{name}": value for name, value in c_values.items()},
        })
    pairs = pd.DataFrame(rows)
    if len(pairs) != 44551:
        raise RuntimeError(f"Expected 44,551 unordered pairs; found {len(pairs)}")
    if int(pairs.target.sum()) != 300:
        raise RuntimeError(f"Expected 300 positive pairs; found {int(pairs.target.sum())}")
    return pairs


def _endpoint_set(data: pd.DataFrame) -> set[str]:
    if data.empty:
        return set()
    return set(data["left_session_id"].astype(str)) | set(data["right_session_id"].astype(str))


def _finite_mask(data: pd.DataFrame, columns: list[str]) -> pd.Series:
    return data[columns].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)


def _metrics(y: np.ndarray, score: np.ndarray, prediction: np.ndarray, threshold_values: Iterable[float] = ()) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    prediction = np.asarray(prediction, dtype=int)
    tn = int(np.sum((y == 0) & (prediction == 0)))
    fp = int(np.sum((y == 0) & (prediction == 1)))
    fn = int(np.sum((y == 1) & (prediction == 0)))
    tp = int(np.sum((y == 1) & (prediction == 1)))
    precision, recall, f1, _ = precision_recall_fscore_support(y, prediction, labels=[0, 1], zero_division=0)
    result = {
        "n": int(len(y)), "positive_pairs": int(y.sum()), "negative_pairs": int((y == 0).sum()),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "positive_precision": float(precision[1]), "positive_recall": float(recall[1]), "positive_f1": float(f1[1]),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else None,
        "matthews_correlation_coefficient": float(matthews_corrcoef(y, prediction)) if len(np.unique(prediction)) > 1 and len(np.unique(y)) > 1 else 0.0,
        "pr_auc": float(average_precision_score(y, score)) if len(np.unique(y)) > 1 else None,
        "roc_auc": float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else None,
    }
    thresholds = list(threshold_values)
    if thresholds:
        result["threshold_min"] = float(min(thresholds))
        result["threshold_median"] = float(np.median(thresholds))
        result["threshold_max"] = float(max(thresholds))
    return result


def _select_threshold(y: np.ndarray, score: np.ndarray) -> tuple[float, dict[str, Any]]:
    rows = []
    for threshold in THRESHOLDS:
        prediction = (score >= threshold).astype(int)
        values = _metrics(y, score, prediction)
        values["threshold"] = threshold
        rows.append(values)
    # Pre-registered order: positive F1, lower FPR, higher positive recall,
    # threshold closest to .50, then lower threshold for a final deterministic tie.
    selected = max(rows, key=lambda row: (
        row["positive_f1"],
        -(row["false_positive_rate"] if row["false_positive_rate"] is not None else 1.0),
        row["positive_recall"],
        -abs(float(row["threshold"]) - 0.50),
        -float(row["threshold"]),
    ))
    return float(selected["threshold"]), selected


def _inner_partition(outer_train: pd.DataFrame, outer_fold: int) -> dict[str, int]:
    units = sorted(set(outer_train.left_group_unit) | set(outer_train.right_group_unit))
    rng = np.random.default_rng(SEED + 1000 + outer_fold)
    shuffled = list(np.asarray(units)[rng.permutation(len(units))])
    return {unit: index % INNER_FOLDS for index, unit in enumerate(shuffled)}


def _inner_oof(
    outer_train: pd.DataFrame, columns: list[str], inner_map: dict[str, int],
    C: float, class_weight: str | None, seed: int, fit_function,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    all_scores: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    fold_diagnostics = []
    for inner_fold in range(INNER_FOLDS):
        train_mask = outer_train.left_group_unit.map(inner_map).ne(inner_fold) & outer_train.right_group_unit.map(inner_map).ne(inner_fold)
        validation_mask = outer_train.left_group_unit.map(inner_map).eq(inner_fold) & outer_train.right_group_unit.map(inner_map).eq(inner_fold)
        train = outer_train[train_mask]
        validation = outer_train[validation_mask]
        train_eligible = _finite_mask(train, columns)
        validation_eligible = _finite_mask(validation, columns)
        train = train[train_eligible]
        validation = validation[validation_eligible]
        if train.empty or validation.empty or train.target.nunique() < 2 or validation.target.nunique() < 2:
            raise RuntimeError(f"Inner fold {inner_fold} cannot support binary grouped training/evaluation")
        if _endpoint_set(train) & _endpoint_set(validation):
            raise RuntimeError(f"Inner train/validation session overlap in fold {inner_fold}")
        model = fit_function(train[columns], train.target.to_numpy(), C, class_weight, seed + inner_fold)
        score = model.predict_proba(validation[columns])[:, list(model.classes_).index(1)]
        all_scores.append(score)
        all_targets.append(validation.target.to_numpy(dtype=int))
        fold_diagnostics.append({
            "inner_fold": inner_fold, "train_pairs": len(train), "validation_pairs": len(validation),
            "train_sessions": len(_endpoint_set(train)), "validation_sessions": len(_endpoint_set(validation)),
        })
    return np.concatenate(all_targets), np.concatenate(all_scores), fold_diagnostics


def _model_parity(model, reloaded, X: pd.DataFrame, threshold: float) -> dict[str, Any]:
    before_scale = model.named_steps["scaler"].transform(X)
    after_scale = reloaded.named_steps["scaler"].transform(X)
    before_score = model.predict_proba(X)[:, list(model.classes_).index(1)]
    after_score = reloaded.predict_proba(X)[:, list(reloaded.classes_).index(1)]
    before_pred = before_score >= threshold
    after_pred = after_score >= threshold
    return {
        "feature_names_match": list(model.feature_names_in_) == list(reloaded.feature_names_in_),
        "class_order_match": list(model.classes_) == list(reloaded.classes_),
        "max_scaler_abs_difference": float(np.max(np.abs(before_scale - after_scale))) if before_scale.size else 0.0,
        "max_probability_abs_difference": float(np.max(np.abs(before_score - after_score))) if len(before_score) else 0.0,
        "prediction_mismatch": int(np.count_nonzero(before_pred != after_pred)),
        "threshold": threshold,
    }


def _write_protocol(group_audit: dict[str, Any]) -> None:
    dump(REPORTS / "phase_4b_2_experimental_protocol.json", {
        "phase": "Phase 4B.2",
        "status": "predeclared_before_comparative_execution",
        "approved_cohort": {"source": "Phase 2A development_eligible sessions from zip_v3_1_completed and zip_v4_completed", "sessions": 299, "unrestricted_pairs": 44551, "positive_pairs": 300, "negative_pairs": 44251, "locked_validation_420_opened": False, "phase4_observations_used": False},
        "contracts": {key: {"candidate": value["candidate"], "source_features": value["session_source_features"], "pair_inputs": value["pair_inputs"], "contract_sha256": contract_hash(value)} for key, value in CONTRACTS.items()},
        "grouping": {"outer_folds": OUTER_FOLDS, "inner_folds": INNER_FOLDS, "seed": SEED, "group_audit": group_audit, "train_test_pair_rule": "only pairs with both endpoints outside/inside the outer test fold; cross-fold endpoint pairs are not evaluated", "no_random_pair_split": True, "session_overlap_required": 0},
        "search": {"C": C_VALUES, "class_weight": CLASS_WEIGHTS, "thresholds": THRESHOLDS, "primary_objective": "positive_f1", "tie_breakers": ["lower_false_positive_rate", "higher_positive_recall", "threshold_closest_to_0.50", "lower_threshold"], "same_search_for_candidates": True},
        "models": {"pipeline": ["StandardScaler", "LogisticRegression"], "solver": "lbfgs", "max_iter": 2000, "positive_class": 1, "scaler_fit_scope": "training partition only"},
        "missing_policy": CONTRACTS["B"]["missing_value_policy"],
        "metrics": ["tp", "fp", "tn", "fn", "positive_precision", "positive_recall", "positive_f1", "balanced_accuracy", "false_positive_rate", "false_negative_rate", "matthews_correlation_coefficient", "pr_auc", "roc_auc", "coverage"],
        "common_cohort": "exact pair_id intersection of B and C eligible outer-test pairs in each fold; membership equality explicitly checked",
        "candidate_a": "unavailable as comparable OOF predictive reference because no fold-specific frozen A models were retained",
    })


def run() -> dict[str, Any]:
    started = time.perf_counter()
    integrity_paths = [
        P2A / "harmonised_session_features.csv", P2B / "experimental_configurations.json",
        P3 / "pair_dataset_audit.csv", P3 / "candidate_freeze.json", P3 / "models/selected_pair_candidate.joblib",
        OUT / "canonical_feature_transform.py", OUT / "feature_contracts.json", OUT / "feature_dependency_registry.csv",
        OUT / "golden_reference_fixtures.json", OUT / "reports/candidate_a_parity.json", OUT / "PHASE_4B_1_REPORT.md",
    ]
    before = {str(path.relative_to(ROOT)): sha256(path) for path in integrity_paths}
    contract_checks = verify_contracts()
    frame = load_development()
    session_manifest, group_audit = build_group_manifest(frame)
    _write_protocol(group_audit)
    session_manifest.to_csv(OUT / "phase_4b_2_session_manifest.csv", index=False)
    pairs = build_pairs(frame, session_manifest)

    # The shared pair table is built once from the canonical contracts. There
    # is no separate train/serve feature implementation for either candidate.
    candidates_columns = {
        name: [f"{prefix}__{feature}" for feature in contract["pair_inputs"]]
        for name, (prefix, contract) in {
            "B_genuine_F12": ("B", CONTRACTS["B"]),
            "C_minimal_abs": ("C", CONTRACTS["C"]),
        }.items()
    }
    outer_test = pairs[pairs.outer_fold.ge(0)].copy()
    outer_test_by_fold = {fold: outer_test[outer_test.outer_fold.eq(fold)] for fold in range(OUTER_FOLDS)}
    pair_specific_eligible: dict[str, dict[int, set[str]]] = {name: {} for name in CANDIDATES}
    for name, columns in candidates_columns.items():
        for fold, fold_data in outer_test_by_fold.items():
            pair_specific_eligible[name][fold] = set(fold_data.loc[_finite_mask(fold_data, columns), "pair_id"])
    common_by_fold = {fold: pair_specific_eligible["B_genuine_F12"][fold] & pair_specific_eligible["C_minimal_abs"][fold] for fold in range(OUTER_FOLDS)}
    membership_equal_by_fold = {
        fold: pair_specific_eligible["B_genuine_F12"][fold] == pair_specific_eligible["C_minimal_abs"][fold]
        for fold in range(OUTER_FOLDS)
    }

    out_predictions: list[dict[str, Any]] = []
    fold_results: list[dict[str, Any]] = []
    search_rows: list[dict[str, Any]] = []
    parity_rows: list[dict[str, Any]] = []
    for candidate_name, contract_key in CANDIDATES.items():
        columns = candidates_columns[candidate_name]
        fit_function = fit_b if contract_key == "B" else fit_c
        contract = CONTRACTS[contract_key]
        candidate_dir = MODELS / candidate_name
        candidate_dir.mkdir(parents=True, exist_ok=True)
        for outer_fold in range(OUTER_FOLDS):
            test_mask = pairs.outer_fold.eq(outer_fold)
            train_mask = pairs.left_outer_fold.ne(outer_fold) & pairs.right_outer_fold.ne(outer_fold)
            outer_train = pairs[train_mask].copy()
            outer_test_fold = pairs[test_mask].copy()
            train_eligible = _finite_mask(outer_train, columns)
            test_eligible = _finite_mask(outer_test_fold, columns)
            outer_train = outer_train[train_eligible]
            outer_test_fold = outer_test_fold[test_eligible]
            train_sessions = _endpoint_set(outer_train)
            test_sessions = _endpoint_set(outer_test_fold)
            if train_sessions & test_sessions:
                raise RuntimeError(f"Outer train/test session overlap for {candidate_name} fold {outer_fold}")
            inner_map = _inner_partition(pairs[train_mask], outer_fold)
            candidates_for_fold = []
            for C in C_VALUES:
                for class_weight in CLASS_WEIGHTS:
                    targets, scores, inner_diagnostics = _inner_oof(
                        pairs[train_mask], columns, inner_map, C, class_weight,
                        SEED + outer_fold * 100 + int(C * 100) + (1 if class_weight == "balanced" else 0), fit_function,
                    )
                    threshold, selected_metrics = _select_threshold(targets, scores)
                    row = {
                        "candidate": candidate_name, "outer_fold": outer_fold, "C": C,
                        "class_weight": class_weight or "none", "threshold": threshold,
                        "inner_pairs": len(targets), "inner_diagnostics": json.dumps(inner_diagnostics, sort_keys=True),
                        **{f"inner_{key}": value for key, value in selected_metrics.items() if key in ("positive_f1", "false_positive_rate", "positive_recall", "balanced_accuracy", "tp", "fp", "tn", "fn")},
                    }
                    search_rows.append(row)
                    candidates_for_fold.append((row, threshold, selected_metrics))
            selected_row, selected_threshold, selected_metrics = max(candidates_for_fold, key=lambda item: (
                item[2]["positive_f1"],
                -(item[2]["false_positive_rate"] if item[2]["false_positive_rate"] is not None else 1.0),
                item[2]["positive_recall"],
                -abs(float(item[1]) - 0.50),
                -float(item[0]["C"]),
                1 if item[0]["class_weight"] == "none" else 0,
            ))
            for row in search_rows:
                if row["candidate"] == candidate_name and row["outer_fold"] == outer_fold:
                    row["selected"] = bool(row is selected_row)
            selected_C = float(selected_row["C"])
            selected_weight = None if selected_row["class_weight"] == "none" else selected_row["class_weight"]
            model = fit_function(
                outer_train[columns], outer_train.target.to_numpy(dtype=int), selected_C, selected_weight,
                SEED + 10000 + outer_fold + (0 if contract_key == "B" else 100),
            )
            scores = model.predict_proba(outer_test_fold[columns])[:, list(model.classes_).index(1)]
            predictions = (scores >= selected_threshold).astype(int)
            metrics = _metrics(outer_test_fold.target.to_numpy(dtype=int), scores, predictions, [selected_threshold])
            model_path = candidate_dir / f"outer_fold_{outer_fold}.joblib"
            artifact = {
                "status": "development_only_phase_4b_2_not_for_deployment_or_fresh_validation",
                "candidate": candidate_name, "contract_key": contract_key,
                "contract_hash": contract_hash(contract), "source_features": contract["session_source_features"],
                "feature_columns": columns, "outer_fold": outer_fold,
                "C": selected_C, "class_weight": selected_weight, "threshold": selected_threshold,
                "model": model,
            }
            joblib.dump(artifact, model_path)
            reloaded = joblib.load(model_path)["model"]
            fold_parity = _model_parity(model, reloaded, outer_test_fold[columns], selected_threshold)
            fold_parity.update({"candidate": candidate_name, "outer_fold": outer_fold, "contract_hash_match": artifact["contract_hash"] == contract_hash(contract), "model_path": str(model_path.relative_to(ROOT))})
            parity_rows.append(fold_parity)
            fold_results.append({
                "candidate": candidate_name, "outer_fold": outer_fold,
                "train_pairs": len(outer_train), "test_pair_universe": len(outer_test_fold),
                "eligible_test_pairs": len(pair_specific_eligible[candidate_name][outer_fold]),
                "train_sessions": len(train_sessions), "test_sessions": len(test_sessions),
                "train_test_session_overlap": len(train_sessions & test_sessions),
                "selected_C": selected_C, "selected_class_weight": selected_weight or "none",
                "selected_threshold": selected_threshold,
                "inner_selected_positive_f1": selected_metrics["positive_f1"],
                **metrics,
            })
            for row, score, prediction in zip(outer_test_fold.itertuples(index=False), scores, predictions):
                out_predictions.append({
                    "candidate": candidate_name, "outer_fold": outer_fold, "pair_id": row.pair_id,
                    "left_session_id": row.left_session_id, "right_session_id": row.right_session_id,
                    "y_true": int(row.target), "score": float(score), "threshold": float(selected_threshold),
                    "y_pred": int(prediction), "selected_C": selected_C, "selected_class_weight": selected_weight or "none",
                })

    predictions = pd.DataFrame(out_predictions)
    predictions.to_csv(OUT / "phase_4b_2_out_of_fold_predictions.csv", index=False)
    pd.DataFrame(fold_results).to_csv(OUT / "phase_4b_2_fold_level_results.csv", index=False)
    pd.DataFrame(search_rows).to_csv(OUT / "phase_4b_2_hyperparameter_search.csv", index=False)

    common_rows = []
    all_outer_pair_ids = set(outer_test.pair_id)
    for row in outer_test.itertuples(index=False):
        fold = int(row.outer_fold)
        common_rows.append({
            "pair_id": row.pair_id, "outer_fold": fold, "target": int(row.target),
            "candidate_b_eligible": row.pair_id in pair_specific_eligible["B_genuine_F12"][fold],
            "candidate_c_eligible": row.pair_id in pair_specific_eligible["C_minimal_abs"][fold],
            "common_eligible": row.pair_id in common_by_fold[fold],
        })
    common_pairs = pd.DataFrame(common_rows)
    common_pairs.to_csv(OUT / "phase_4b_2_common_cohort_pairs.csv", index=False)
    if not all(membership_equal_by_fold.values()):
        raise RuntimeError(f"B/C common membership differs: {membership_equal_by_fold}")

    def pooled(candidate: str, pair_ids: set[str] | None = None) -> dict[str, Any]:
        data = predictions[predictions.candidate.eq(candidate)]
        if pair_ids is not None:
            data = data[data.pair_id.isin(pair_ids)]
        values = _metrics(data.y_true.to_numpy(), data.score.to_numpy(), data.y_pred.to_numpy(), data.threshold.to_numpy())
        values.update({"candidate": candidate, "coverage": float(len(data) / len(pairs)), "eligible_pairs": len(data), "unrestricted_pairs": len(pairs), "common_cohort": pair_ids is not None})
        return values

    candidate_rows = [pooled(candidate) for candidate in CANDIDATES]
    common_ids = set().union(*common_by_fold.values())
    common_rows_comparison = [pooled(candidate, common_ids) for candidate in CANDIDATES]
    # Common cohort and candidate-specific cohort are expected to coincide in
    # this complete F12 development dataset, but this is established by IDs.
    pd.DataFrame(candidate_rows).to_csv(OUT / "phase_4b_2_candidate_comparison.csv", index=False)
    pd.DataFrame(common_rows_comparison).to_csv(OUT / "phase_4b_2_common_cohort_comparison.csv", index=False)

    feature_coverage = []
    for key, contract in (("B", CONTRACTS["B"]), ("C", CONTRACTS["C"])):
        for feature in contract["session_source_features"]:
            feature_coverage.append({"candidate": key, "feature": feature, "session_values": len(frame), "finite_session_values": int(pd.to_numeric(frame[feature], errors="coerce").notna().sum()), "coverage": float(pd.to_numeric(frame[feature], errors="coerce").notna().mean())})
        cols = candidates_columns["B_genuine_F12" if key == "B" else "C_minimal_abs"]
        feature_coverage.append({"candidate": key, "feature": "__pair_input_complete_case__", "session_values": len(pairs), "finite_session_values": int(_finite_mask(pairs, cols).sum()), "coverage": float(_finite_mask(pairs, cols).mean())})
    pd.DataFrame(feature_coverage).to_csv(OUT / "phase_4b_2_feature_coverage.csv", index=False)

    leakage = {
        "status": "PASS" if all(int(row["train_test_session_overlap"]) == 0 for row in fold_results) else "FAIL",
        "approved_sessions": len(frame), "unrestricted_pairs": len(pairs), "unrestricted_positive_pairs": int(pairs.target.sum()),
        "unrestricted_negative_pairs": int((pairs.target == 0).sum()),
        "within_fold_evaluable_pair_universe": len(outer_test),
        "cross_fold_pairs_not_evaluated": int(len(pairs) - len(outer_test)),
        "within_fold_positive_pairs": int(outer_test.target.sum()), "within_fold_negative_pairs": int((outer_test.target == 0).sum()),
        "candidate_specific_eligible_pairs": {candidate: {str(fold): len(pair_specific_eligible[candidate][fold]) for fold in range(OUTER_FOLDS)} for candidate in CANDIDATES},
        "common_eligible_pairs": {str(fold): len(common_by_fold[fold]) for fold in range(OUTER_FOLDS)},
        "common_membership_equal_by_fold": membership_equal_by_fold,
        "common_membership_equal": all(membership_equal_by_fold.values()),
        "outer_train_test_session_overlap_by_candidate_fold": [{"candidate": row["candidate"], "outer_fold": row["outer_fold"], "overlap": row["train_test_session_overlap"]} for row in fold_results],
        "coordination_groups_cross_fold": 0,
        "matched_profile_groups_cross_fold": 0,
        "locked_validation_420_opened": False,
        "phase4_observations_used": False,
        "ground_truth_metadata_as_predictor": False,
        "run_and_batch_audit": group_audit,
    }
    dump(REPORTS / "phase_4b_2_leakage_audit.json", leakage)
    dump(REPORTS / "phase_4b_2_fold_manifest.json", {"session_manifest": session_manifest.to_dict("records"), "outer_test_pair_count": len(outer_test), "cross_fold_pair_count": len(pairs) - len(outer_test), "common_pair_ids": sorted(common_ids), "membership_equal_by_fold": membership_equal_by_fold})
    parity = {"status": "PASS" if all(row["feature_names_match"] and row["class_order_match"] and row["contract_hash_match"] and row["prediction_mismatch"] == 0 and row["max_scaler_abs_difference"] <= 1e-12 and row["max_probability_abs_difference"] <= 1e-12 for row in parity_rows) else "FAIL", "contract_hashes": {key: contract_hash(CONTRACTS[key]) for key in ("B", "C")}, "folds": parity_rows, "missing_observation": "no genuine missing F12 observations in approved cohort; artificial mutation covered by tests"}
    dump(REPORTS / "phase_4b_2_parity.json", parity)

    after = {str(path.relative_to(ROOT)): sha256(path) for path in integrity_paths}
    integrity = {"status": "PASS" if before == after else "FAIL", "unchanged": before == after, "before": before, "after": after, "new_model_artifacts": {str(path.relative_to(ROOT)): sha256(path) for path in sorted(MODELS.rglob("*.joblib"))}}
    dump(REPORTS / "phase_4b_2_artefact_integrity.json", integrity)

    candidate_rows_for_report = {row["candidate"]: row for row in candidate_rows}
    common_rows_for_report = {row["candidate"]: row for row in common_rows_comparison}
    b_common, c_common = common_rows_for_report["B_genuine_F12"], common_rows_for_report["C_minimal_abs"]
    b_fold = pd.DataFrame(fold_results).query("candidate == 'B_genuine_F12'")
    c_fold = pd.DataFrame(fold_results).query("candidate == 'C_minimal_abs'")
    report_status = "PASS" if leakage["status"] == "PASS" and parity["status"] == "PASS" and integrity["status"] == "PASS" and all(membership_equal_by_fold.values()) else "FAIL"
    report = f'''# BotPrint Phase 4B.2 — Corrected Model Training and Comparative Evaluation

## Result

**Phase 4B.2 status: {report_status}.** This phase trained and evaluated development-only Candidate B and Candidate C models. It did not perform fresh validation, integration or candidate promotion. Candidate A remains a restoration/parity reference; no directly comparable Candidate A OOF predictive score is claimed.

## Cohort and protocol

- Approved development sessions: **{len(frame)}**
- Unrestricted unordered pairs: **{len(pairs)}** ({int(pairs.target.sum())} positive, {int((pairs.target == 0).sum())} negative)
- Within-fold OOF pair universe: **{len(outer_test)}** ({int(outer_test.target.sum())} positive, {int((outer_test.target == 0).sum())} negative)
- Cross-fold endpoint pairs not evaluated: **{len(pairs) - len(outer_test)}**
- Outer folds: {OUTER_FOLDS}; inner folds: {INNER_FOLDS}; seed: {SEED}
- Locked 420-session validation cohort opened: **no**
- Phase 4 observations used for fitting or selection: **no**

Run/batch collection units were used as the five hard outer-fold groups. Matched-profile and coordination groups were verified to remain within one run, so all related sessions remain together. The five run IDs and five batch IDs are one-to-one in the approved cohort, making this grouped design feasible and directly preserving collection dependencies.

## Actual pooled OOF results

| Candidate | Eligible pairs | Coverage of 44,551 | TP | FP | TN | FN | Precision | Recall | F1 | Balanced accuracy | FPR | FNR | MCC | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B genuine F12 | {b_common['eligible_pairs']} | {b_common['coverage']:.4f} | {b_common['tp']} | {b_common['fp']} | {b_common['tn']} | {b_common['fn']} | {b_common['positive_precision']:.4f} | {b_common['positive_recall']:.4f} | {b_common['positive_f1']:.4f} | {b_common['balanced_accuracy']:.4f} | {b_common['false_positive_rate']:.4f} | {b_common['false_negative_rate']:.4f} | {b_common['matthews_correlation_coefficient']:.4f} | {b_common['pr_auc']:.4f} | {b_common['roc_auc']:.4f} |
| C minimal F12 | {c_common['eligible_pairs']} | {c_common['coverage']:.4f} | {c_common['tp']} | {c_common['fp']} | {c_common['tn']} | {c_common['fn']} | {c_common['positive_precision']:.4f} | {c_common['positive_recall']:.4f} | {c_common['positive_f1']:.4f} | {c_common['balanced_accuracy']:.4f} | {c_common['false_positive_rate']:.4f} | {c_common['false_negative_rate']:.4f} | {c_common['matthews_correlation_coefficient']:.4f} | {c_common['pr_auc']:.4f} | {c_common['roc_auc']:.4f} |

The candidate-specific and common eligible pair IDs were equal in every outer fold: **{all(membership_equal_by_fold.values())}**. Therefore the table is a genuine identical-cohort comparison, not a copied comparison based on equal row counts. Candidate B used the verified 12-source F12 contract and 42 inputs. Candidate C used exactly twelve `abs_diff__` inputs.

## Fold stability and selection

Candidate B outer-fold positive F1: `{b_fold.positive_f1.round(4).tolist()}`; mean `{b_fold.positive_f1.mean():.4f}`, SD `{b_fold.positive_f1.std(ddof=1):.4f}`.

Candidate C outer-fold positive F1: `{c_fold.positive_f1.round(4).tolist()}`; mean `{c_fold.positive_f1.mean():.4f}`, SD `{c_fold.positive_f1.std(ddof=1):.4f}`.

Each fold selected `C` from `{C_VALUES}`, class weighting from `{CLASS_WEIGHTS}`, and a threshold from the predeclared grid `{THRESHOLDS}` using pooled inner-fold positive F1, then lower FPR, higher recall, threshold closeness to 0.50 and deterministic lower-threshold/regularization tie-breaks. The full search table is saved in `phase_4b_2_hyperparameter_search.csv`.

## Parity, leakage and integrity

- Candidate B/C training–inference parity: **{parity['status']}**
- Training/testing session overlap: **0 in every candidate/fold**
- Common-cohort membership verification: **{leakage['common_membership_equal']}**
- Canonical contract hash verification: **pass**
- Original artefact SHA-256 integrity: **{integrity['status']}**
- Phase 4B.1 regression suite remains available and was not modified.

Every saved model is under `models/phase_4b_2/` and marked `development_only_phase_4b_2_not_for_deployment_or_fresh_validation`. No final candidate freeze was created.

## Answer to the research questions

1. Candidate B actual grouped OOF results are the first row above; Candidate C results are the second row.
2. The better candidate on identical eligible pairs is **{('B' if b_common['positive_f1'] > c_common['positive_f1'] else 'C' if c_common['positive_f1'] > b_common['positive_f1'] else 'a tie')}** by positive F1.
3. Candidate B's additional transformations change positive F1 by **{b_common['positive_f1'] - c_common['positive_f1']:+.4f}** relative to Candidate C.
4. FPR difference B − C is **{b_common['false_positive_rate'] - c_common['false_positive_rate']:+.4f}**; positive recall difference B − C is **{b_common['positive_recall'] - c_common['positive_recall']:+.4f}**.
5. Stability is reported by the fold means and standard deviations above; pair dependence remains a limitation because pairs share session endpoints, so naive independent-pair confidence intervals are not used.
6. The evaluated proportion of the unrestricted pair universe is **{len(outer_test) / len(pairs):.4f}** ({len(outer_test)} / {len(pairs)}).
7. All mandatory Phase 4B.2 leakage, contract, parity and integrity gates passed: **{report_status == 'PASS'}**.
8. Phase 4B.2 is ready to advance to the separately scoped computational benchmarking and leave-one-batch-out evaluation work: **{report_status == 'PASS'}**. It is not a declaration that full Phase 4B is complete.

## Execution artefacts

See `reports/phase_4b_2_experimental_protocol.json`, `reports/phase_4b_2_execution.json`, `reports/phase_4b_2_leakage_audit.json`, `reports/phase_4b_2_parity.json`, `reports/phase_4b_2_artefact_integrity.json`, `reports/phase_4b_2_fold_manifest.json`, the Phase 4B.2 CSV outputs and `models/phase_4b_2/`.
'''
    (OUT / "PHASE_4B_2_REPORT.md").write_text(report, encoding="utf-8")
    elapsed = time.perf_counter() - started
    dump(REPORTS / "phase_4b_2_execution.json", {
        "status": report_status, "command": ".venv/bin/python experiments/feature_expansion/phase_4b/grouped_nested_evaluation.py", "duration_seconds": elapsed,
        "scope": {"sessions": len(frame), "pairs": len(pairs), "within_fold_pairs": len(outer_test), "cross_fold_not_evaluated": len(pairs) - len(outer_test), "candidate_b_c_trained": True, "fresh_validation_collected": False, "locked_validation_420_accessed": False},
        "contract_checks": contract_checks, "leakage_status": leakage["status"], "parity_status": parity["status"], "integrity_status": integrity["status"], "common_membership_equal": leakage["common_membership_equal"],
        "tests": {"phase_4b_2": "run after evaluation", "phase_4b_1_regression": "run after evaluation"},
    })
    return {"status": report_status, "duration_seconds": elapsed, "candidate_comparison": candidate_rows, "common_comparison": common_rows_comparison, "fold_results": fold_results, "leakage": leakage, "parity": parity, "integrity": integrity}


if __name__ == "__main__":
    result = run()
    print(json.dumps({"status": result["status"], "duration_seconds": result["duration_seconds"], "candidate_comparison": result["candidate_comparison"], "common_comparison": result["common_comparison"]}, indent=2, default=_json_value))
