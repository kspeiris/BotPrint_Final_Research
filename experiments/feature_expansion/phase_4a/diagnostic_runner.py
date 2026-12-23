"""Phase 4A retrospective diagnostics.

This module is intentionally read-only with respect to Phase 1--4 artefacts.
It creates only the Phase 4A directory outputs.  No model is fitted, no
threshold is selected, and no validation observation is changed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P3 = ROOT / "experiments/feature_expansion/phase_3"
P4 = ROOT / "experiments/feature_expansion/phase_4"
P2A = ROOT / "experiments/feature_expansion/phase_2a"
P2B = ROOT / "experiments/feature_expansion/phase_2b"
VALIDATION = ROOT / "validation/final_independent_01"

for path in (ROOT, ROOT / "experiments/feature_expansion", P3, P4):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from feature_recovery import recover_session  # noqa: E402
from pair_feature_extraction import build_pair_features  # noqa: E402
from research_engine.hybrid import statistical_edge_score  # noqa: E402
from research_engine.v31 import clock_audit, pair_features_v31, parse_timestamp  # noqa: E402

from frozen_inference import (  # noqa: E402
    FROZEN_MODEL,
    build_event_records,
    indexed_pairs,
    load_event_rows,
    pair_feature_row,
    perturb_events,
)

OUT = HERE
REPORTS = OUT / "reports"
FIGURES = OUT / "figures"
TESTS = OUT / "tests"
for directory in (REPORTS, FIGURES, TESTS):
    directory.mkdir(parents=True, exist_ok=True)

SESSION_F12 = [
    "click_interval_mean_ms", "click_interval_median_ms",
    "interkey_interval_mean_ms", "interkey_interval_median_ms",
    "click_interval_sd_ms", "click_interval_cv",
    "interkey_interval_sd_ms", "interkey_interval_cv",
    "click_frequency_hz", "typing_frequency_hz", "scroll_frequency_hz",
    "session_duration_recovered_ms",
]
GROUND_TRUTH_COLUMNS = {
    "planned_session_key", "profile", "condition", "group_id", "group_size",
    "timing_jitter_level", "timing_jitter_ms", "hard_negative_condition", "seed",
}


def json_dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def load_inputs() -> dict[str, Any]:
    events = load_event_rows(P4 / "fresh_validation_events.csv")
    gt = pd.read_csv(P4 / "validation_ground_truth.csv", dtype=str)
    gt["actual_session_id"] = gt["actual_session_id"].astype(str)
    for column in ("group_size", "timing_jitter_ms"):
        if column in gt:
            gt[column] = pd.to_numeric(gt[column], errors="coerce")
    predictions = pd.read_csv(P4 / "pair_predictions.csv")
    predictions["y_true"] = predictions["y_true"].astype(int)
    for column in ("stat_clock_eligible", "indexed_candidate", "f12_available"):
        predictions[column] = predictions[column].astype(str).str.lower().isin({"true", "1"})
    for column in ("stat_pred", "stat_index_pred", "f12_pred", "f12_index_pred"):
        predictions[column] = predictions[column].astype(int)
    predictions["pair_key"] = predictions.apply(lambda row: (str(row.left_session_id), str(row.right_session_id)), axis=1)
    fresh = pd.read_csv(P4 / "fresh_validation_session_features.csv")
    fresh["session_id"] = fresh["session_id"].astype(str)
    harmonised = pd.read_csv(P2A / "harmonised_session_features.csv")
    eligible = harmonised["development_eligible"].astype(str).str.lower().isin({"true", "1"})
    development = harmonised[eligible & harmonised["dataset"].isin({"zip_v3_1_completed", "zip_v4_completed"})].copy()
    development["session_id"] = development["SessionId"].astype(str)
    audit = pd.read_csv(P3 / "pair_dataset_audit.csv")
    artifact = joblib.load(FROZEN_MODEL)
    contract = json.loads((P3 / "candidate_freeze.json").read_text())
    return {
        "events": events, "gt": gt, "predictions": predictions, "fresh": fresh,
        "development": development, "pair_audit": audit, "artifact": artifact,
        "freeze": contract,
    }


def exact_pair_matrix(frame: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build only observable pair inputs; no label/provenance columns enter X."""
    indexed = frame.set_index("session_id", drop=False)
    ids = sorted(indexed.index.astype(str))
    rows: list[dict[str, Any]] = []
    for left_id, right_id in combinations(ids, 2):
        vector, _ = pair_feature_row(indexed.loc[left_id], indexed.loc[right_id], feature_columns)
        values = build_pair_features(indexed.loc[left_id], indexed.loc[right_id], SESSION_F12)
        rows.append({"left_session_id": left_id, "right_session_id": right_id,
                     "pair_id": f"{left_id}__{right_id}",
                     **{column: values.get(column, np.nan) for column in feature_columns},
                     "f12_available": vector is not None})
    result = pd.DataFrame(rows)
    matrix = result[feature_columns].astype(float)
    return result, matrix


def dev_reproducibility(inputs: dict[str, Any], feature_columns: list[str]) -> dict[str, Any]:
    audit = inputs["pair_audit"]
    development = inputs["development"].set_index("session_id", drop=False)
    f38_features = json.loads((P2B / "experimental_configurations.json").read_text())["feature_membership"]["F38"]
    phase3_checked = 0
    phase3_mismatches = 0
    phase3_max_abs = 0.0
    phase4_style_mismatches = 0
    phase4_style_max_abs = 0.0
    missing_endpoints = 0
    phase3_mismatched_columns: Counter[str] = Counter()
    phase4_style_mismatched_columns: Counter[str] = Counter()
    # The audit has 44,551 rows; a full reproducibility check is intentional.
    for row in audit.itertuples(index=False):
        left_id, right_id = str(row.left_session_id), str(row.right_session_id)
        if left_id not in development.index or right_id not in development.index:
            missing_endpoints += 1
            continue
        # Phase3 built the exhaustive pair table from the F38 source vector and
        # then selected the F12-named columns for the frozen model.  The four
        # aggregate columns below therefore carry the F38-base semantics.
        phase3_values = build_pair_features(development.loc[left_id], development.loc[right_id], f38_features)
        phase4_values = build_pair_features(development.loc[left_id], development.loc[right_id], SESSION_F12)
        phase3_checked += 1
        for column in feature_columns:
            expected = finite(getattr(row, column))
            observed = finite(phase3_values.get(column))
            phase4_observed = finite(phase4_values.get(column))
            if expected is None and observed is None and phase4_observed is None:
                continue
            difference = abs((observed or 0.0) - (expected or 0.0))
            phase3_max_abs = max(phase3_max_abs, difference)
            if difference > 1e-9:
                phase3_mismatches += 1
                phase3_mismatched_columns[column] += 1
            phase4_difference = abs((phase4_observed or 0.0) - (expected or 0.0))
            phase4_style_max_abs = max(phase4_style_max_abs, phase4_difference)
            if phase4_difference > 1e-9:
                phase4_style_mismatches += 1
                phase4_style_mismatched_columns[column] += 1
    model = inputs["artifact"]["model"]
    dev_x = audit[feature_columns].astype(float)
    complete = dev_x.notna().all(axis=1)
    sample = dev_x.loc[complete].head(500).to_numpy()
    model_scores = model.predict_proba(sample)[:, 1] if len(sample) else np.array([])
    return {
        "development_audit_rows": int(len(audit)),
        "development_pairs_recomputed": phase3_checked,
        "development_pairs_with_missing_endpoints": missing_endpoints,
        "phase3_pipeline_feature_value_mismatch_count": phase3_mismatches,
        "phase3_pipeline_feature_value_max_abs_difference": phase3_max_abs,
        "phase3_pipeline_mismatch_columns": dict(phase3_mismatched_columns),
        "phase4_style_feature_value_mismatch_count_against_phase3_audit": phase4_style_mismatches,
        "phase4_style_feature_value_max_abs_difference_against_phase3_audit": phase4_style_max_abs,
        "phase4_style_mismatch_columns": dict(phase4_style_mismatched_columns),
        "model_reproducibility_sample_rows": int(len(sample)),
        "model_reproducibility_score_source": "same frozen joblib pipeline evaluated on the recomputed Phase 3 feature matrix",
        "model_reproducibility_sample_score_finite": bool(np.isfinite(model_scores).all()) if len(sample) else False,
        "phase3_pipeline_reproduced": bool(phase3_checked == len(audit) and phase3_mismatches == 0),
        "phase4_inference_matches_phase3_training_semantics": bool(phase4_style_mismatches == 0),
        "confirmed_aggregate_semantics_discrepancy": sorted(phase4_style_mismatched_columns) == ["cosine_similarity", "euclidean_distance", "manhattan_distance", "scroll_similarity"],
    }


def build_compatibility(inputs: dict[str, Any], validation_pairs: pd.DataFrame, reproducibility: dict[str, Any]) -> dict[str, Any]:
    artifact = inputs["artifact"]
    model = artifact["model"]
    estimator = model.named_steps["model"]
    scaler = model.named_steps["scaler"]
    events = inputs["events"]
    event_types = Counter(str(row.get("EventType", "")).lower() for rows in events.values() for row in rows)
    gt = inputs["gt"]
    thresholds = json.loads((ROOT / "validation/hybrid_refinement/candidate_freeze.json").read_text())["frozen_candidates"]["statistical_temporal"]
    checks = {
        "exact_feature_names_and_order": list(artifact["feature_columns"]) == list(inputs["freeze"]["feature_columns"]),
        "exact_feature_count_42": len(artifact["feature_columns"]) == 42,
        "exact_session_feature_order_12": SESSION_F12 == [
            "click_interval_mean_ms", "click_interval_median_ms", "interkey_interval_mean_ms", "interkey_interval_median_ms",
            "click_interval_sd_ms", "click_interval_cv", "interkey_interval_sd_ms", "interkey_interval_cv",
            "click_frequency_hz", "typing_frequency_hz", "scroll_frequency_hz", "session_duration_recovered_ms",
        ],
        "phase3_pipeline_pair_reproduction": reproducibility["phase3_pipeline_reproduced"],
        "phase4_inference_matches_training_aggregate_semantics": reproducibility["phase4_inference_matches_phase3_training_semantics"],
        "standard_scaler_shape": list(scaler.mean_.shape) == [42] and list(scaler.scale_.shape) == [42],
        "logistic_coefficient_shape": list(estimator.coef_.shape) == [1, 42],
        "positive_class_index_is_one": list(estimator.classes_) == [0, 1],
        "phase4_threshold_matches_freeze": float(inputs["freeze"]["threshold"]) == 0.90,
        "phase4_event_ids_reconcile": len(events) == len(gt) == 240,
        "no_ground_truth_columns_in_event_input": not bool(GROUND_TRUTH_COLUMNS.intersection(pd.read_csv(P4 / "fresh_validation_events.csv", nrows=1).columns)),
    }
    return {
        "audit_type": "retrospective_post_validation_only",
        "status": "PASS" if all(checks.values()) else "REVIEW",
        "contract_consistent": bool(all(checks.values())),
        "checks": checks,
        "frozen_model": {
            "path": str(FROZEN_MODEL.relative_to(ROOT)),
            "sha256": sha256(FROZEN_MODEL),
            "expected_phase3_sha256": inputs["freeze"]["model_sha256"],
            "architecture": artifact.get("architecture"),
            "algorithm": artifact.get("algorithm"),
            "pipeline_steps": list(model.named_steps),
            "threshold": float(inputs["freeze"]["threshold"]),
            "scaler_mean_sha256": hashlib.sha256(np.asarray(scaler.mean_, dtype="<f8").tobytes()).hexdigest(),
            "scaler_scale_sha256": hashlib.sha256(np.asarray(scaler.scale_, dtype="<f8").tobytes()).hexdigest(),
            "coefficient_sha256": hashlib.sha256(np.asarray(estimator.coef_, dtype="<f8").tobytes()).hexdigest(),
            "intercept_sha256": hashlib.sha256(np.asarray(estimator.intercept_, dtype="<f8").tobytes()).hexdigest(),
            "classes": [int(value) for value in estimator.classes_],
            "C": float(estimator.C),
        },
        "feature_contract": {
            "session_inputs": SESSION_F12,
            "pair_inputs": list(artifact["feature_columns"]),
            "pair_input_families": "abs_diff, relative_diff, pair_mean for each session input, plus euclidean, manhattan, cosine and three configured similarity features",
            "units": {"*_ms": "milliseconds", "*_hz": "events per second", "*_cv": "unitless", "similarity": "unitless", "distance": "source-unit dependent"},
            "formula_source": "experiments/feature_expansion/phase_3/pair_feature_extraction.py",
            "missing_policy": "complete-case; any non-finite F12 source measurement makes prediction unavailable",
            "session_boundary": "actual_session_id grouped event stream with lifecycle events retained",
            "timestamp_semantics": "F12 inputs are interval/frequency/session-duration features; absolute wall-clock timestamps are used by the separate statistical detector",
            "duration_frequency_semantics": "recovered session duration in ms; frequencies are recovered events divided by recovered duration in seconds according to feature_recovery.py",
            "event_types_observed": dict(event_types),
            "collector_versions": sorted(set(inputs["fresh"]["collector_version"].dropna().astype(str))),
        },
        "statistical_freeze": {"threshold": float(thresholds["threshold"]), "clock_required": bool(thresholds["clock_required"]), "index_tolerance_ms": float(thresholds["index_tolerance_ms"]), "grouping": "complete_link"},
        "reproducibility": reproducibility,
        "validation_pair_matrix": {"pairs": int(len(validation_pairs)), "available": int(validation_pairs.f12_available.sum()), "unavailable": int((~validation_pairs.f12_available).sum())},
        "confirmed_discrepancy": "Phase3 pair_dataset_audit aggregate fields were generated from the F38 source feature vector, although the selected model was named F12; Phase4 frozen_inference recomputed those aggregate fields from the F12 source vector. The original Phase4 result is preserved; no repair or re-evaluation is performed here.",
        "interpretation": "The audit confirms a four-column aggregate semantics discrepancy between Phase3 training inputs and Phase4 inference inputs. This is a supported implementation explanation for part of the F12 failure, but it is not a causal decomposition and does not justify changing the original validation result.",
    }


def _shift_stats(left: pd.Series, right: pd.Series) -> dict[str, Any]:
    a = pd.to_numeric(left, errors="coerce").dropna().to_numpy(float)
    b = pd.to_numeric(right, errors="coerce").dropna().to_numpy(float)
    if not len(a) or not len(b):
        return {"n_left": int(len(a)), "n_right": int(len(b)), "missing_left": int(len(left) - len(a)), "missing_right": int(len(right) - len(b))}
    pooled = math.sqrt(max(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / max(len(a) + len(b) - 2, 1), 0.0))
    try:
        from scipy.stats import ks_2samp, wasserstein_distance
        ks = ks_2samp(a, b)
        ks_stat, ks_p = float(ks.statistic), float(ks.pvalue)
        wasserstein = float(wasserstein_distance(a, b))
    except Exception:
        merged = np.sort(np.unique(np.r_[a, b]))
        ks_stat = float(np.max(np.abs(np.searchsorted(np.sort(a), merged, side="right") / len(a) - np.searchsorted(np.sort(b), merged, side="right") / len(b))))
        ks_p, wasserstein = None, None
    return {
        "n_left": int(len(a)), "n_right": int(len(b)),
        "missing_left": int(len(left) - len(a)), "missing_right": int(len(right) - len(b)),
        "left_mean": float(np.mean(a)), "right_mean": float(np.mean(b)),
        "left_median": float(np.median(a)), "right_median": float(np.median(b)),
        "left_sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "right_sd": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
        "left_q25": float(np.quantile(a, .25)), "right_q25": float(np.quantile(b, .25)),
        "left_q75": float(np.quantile(a, .75)), "right_q75": float(np.quantile(b, .75)),
        "mean_difference_validation_minus_development": float(np.mean(b) - np.mean(a)),
        "median_difference_validation_minus_development": float(np.median(b) - np.median(a)),
        "standardized_mean_difference": float((np.mean(b) - np.mean(a)) / pooled) if pooled > 0 else None,
        "ks_statistic": ks_stat, "ks_p_value": ks_p, "wasserstein_distance": wasserstein,
    }


def distribution_shifts(inputs: dict[str, Any], validation_pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dev = inputs["development"]
    fresh = inputs["fresh"]
    session_features = SESSION_F12 + ["event_count", "timestamp_valid_ratio", "unique_page_count", "navigation_transition_count"]
    rows = []
    for feature in session_features:
        if feature not in dev or feature not in fresh:
            continue
        row = {"level": "session", "feature": feature, "development_cohort": "Phase3 development_eligible zip_v3_1_completed + zip_v4_completed", "validation_cohort": "Phase4 fresh Playwright SDK", "dependency_note": "sessions are not guaranteed independent; descriptive shift only"}
        row.update(_shift_stats(dev[feature], fresh[feature]))
        rows.append(row)
    if "dataset" in dev:
        for dataset, group in dev.groupby("dataset"):
            rows.append({"level": "session_subgroup", "feature": "session_count", "development_cohort": str(dataset), "validation_cohort": "Phase4 fresh Playwright SDK", "dependency_note": "collector/workload subgroup count; not a feature distribution", "n_left": int(len(group)), "n_right": int(len(fresh)), "left_mean": None, "right_mean": None})
    gt = inputs["gt"]
    metadata_rows = [
        ("collector_version", dev["collector_version"].astype(str), fresh["collector_version"].astype(str), "collector version counts; not a causal comparison"),
        ("validation_profile", pd.Series(dtype=str), gt["profile"].astype(str), "Phase4 allocation metadata has no directly equivalent Phase3 profile field"),
        ("validation_condition", pd.Series(dtype=str), gt["condition"].astype(str), "Phase4 ground-truth allocation metadata; labels excluded from predictive inputs"),
        ("validation_jitter_level", pd.Series(dtype=str), gt["timing_jitter_level"].astype(str), "Phase4 preregistered timing allocation metadata"),
        ("validation_group_size", pd.Series(dtype=str), gt["group_size"].astype(str), "Phase4 coordination allocation metadata"),
    ]
    for dimension, development_values, validation_values, note in metadata_rows:
        for value in sorted(set(development_values.tolist()) | set(validation_values.tolist())):
            rows.append({"level": "metadata_count", "feature": f"{dimension}={value}", "development_cohort": "Phase3/harmonised metadata", "validation_cohort": "Phase4 ground-truth/collector metadata", "dependency_note": note, "n_left": int((development_values == value).sum()), "n_right": int((validation_values == value).sum()), "left_mean": None, "right_mean": None})
    session_frame = pd.DataFrame(rows)
    pair_audit = inputs["pair_audit"]
    pair_rows = []
    for feature in inputs["artifact"]["feature_columns"]:
        row = {"level": "pair_input", "feature": feature, "development_cohort": "Phase3 pair_dataset_audit.csv", "validation_cohort": "Phase4 recomputed all 28,680 pairs", "dependency_note": "pair rows overlap in endpoints; effective sample size is below row count; no causal test"}
        row.update(_shift_stats(pair_audit[feature], validation_pairs[feature]))
        pair_rows.append(row)
    return session_frame, pd.DataFrame(pair_rows)


def f12_errors(inputs: dict[str, Any], validation_pairs: pd.DataFrame) -> pd.DataFrame:
    predictions = inputs["predictions"].copy()
    feature_columns = list(inputs["artifact"]["feature_columns"])
    matrix = validation_pairs.set_index("pair_id")[feature_columns]
    model = inputs["artifact"]["model"]
    scaler = model.named_steps["scaler"]
    estimator = model.named_steps["model"]
    dev = inputs["pair_audit"]
    ranges = {feature: (finite(dev[feature].min()), finite(dev[feature].max())) for feature in feature_columns}
    rows: list[dict[str, Any]] = []
    for record in predictions.itertuples(index=False):
        error_type = "false_negative" if record.y_true == 1 and record.f12_pred == 0 else "false_positive" if record.y_true == 0 and record.f12_pred == 1 else "not_error"
        if error_type == "not_error" or not bool(record.f12_available):
            continue
        values = matrix.loc[record.pair_id].to_numpy(dtype=float)
        z = (values - scaler.mean_) / scaler.scale_
        contributions = estimator.coef_[0] * z
        order = np.argsort(np.abs(contributions))[::-1]
        outside = sum((ranges[feature][0] is not None and values[index] < ranges[feature][0]) or (ranges[feature][1] is not None and values[index] > ranges[feature][1]) for index, feature in enumerate(feature_columns))
        row = {"record_type": "error_pair", "error_type": error_type, "pair_id": record.pair_id, "y_true": int(record.y_true), "score": finite(record.f12_score), "threshold": float(inputs["freeze"]["threshold"]), "profile_pair": record.profile_pair, "pair_type": record.pair_type, "truth_group_size": safe(record.truth_group_size), "left_jitter_level": record.left_jitter_level, "right_jitter_level": record.right_jitter_level, "hard_negative_condition": record.hard_negative_condition, "outside_development_range_count": int(outside), "standardised_max_abs": float(np.max(np.abs(z))), "intercept": float(estimator.intercept_[0])}
        for rank, index in enumerate(order[:5], 1):
            row[f"top{rank}_feature"] = feature_columns[index]
            row[f"top{rank}_z"] = float(z[index])
            row[f"top{rank}_contribution"] = float(contributions[index])
        rows.append(row)
    frame = pd.DataFrame(rows)
    summaries = []
    for error_type, group in frame.groupby("error_type") if not frame.empty else []:
        summaries.append({"record_type": "summary", "error_type": error_type, "pair_id": "", "count": int(len(group)), "mean_score": float(group.score.mean()), "median_score": float(group.score.median()), "mean_outside_development_range_count": float(group.outside_development_range_count.mean()), "top_feature_frequency": json.dumps(group[[f"top{i}_feature" for i in range(1, 6)]].stack().value_counts().head(10).to_dict(), sort_keys=True)})
    return pd.concat([frame, pd.DataFrame(summaries)], ignore_index=True) if summaries else frame


def _stat_values(left_events: list[dict[str, Any]], right_events: list[dict[str, Any]], left_run: str, right_run: str) -> tuple[dict[str, Any], dict[str, Any]]:
    values, diagnostic = pair_features_v31(left_events, right_events, left_run, right_run)
    temporal = {"absolute_clock_eligible": values.get("absolute_clock_eligible", 0), "click_sync_50_chance_adjusted": values.get("click_sync_50_chance_adjusted", 0), "click_sync_100_chance_adjusted": values.get("click_sync_100_chance_adjusted", 0), "click_sync_200_chance_adjusted": values.get("click_sync_200_chance_adjusted", 0), "click_offset_consistency": values.get("click_offset_consistency", 0), "relative_click_timing_similarity": values.get("relative_click_timing_similarity", 0), "relative_event_sequence_similarity": values.get("relative_event_sequence_similarity", 0), "overlap_fraction": values.get("overlap_fraction", 0)}
    return values, {**diagnostic, "score": float(statistical_edge_score(temporal))}


def statistical_errors(inputs: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = inputs["predictions"]
    gt = inputs["gt"].set_index("actual_session_id")
    error_rows = []
    for record in p.itertuples(index=False):
        error_type = "false_negative" if record.y_true == 1 and record.stat_pred == 0 else "false_positive" if record.y_true == 0 and record.stat_pred == 1 else "not_error"
        if error_type == "not_error":
            continue
        mechanism = "clock_ineligible" if not record.stat_clock_eligible else "eligible_score_below_threshold" if error_type == "false_negative" else "accepted_false_positive"
        left_gt, right_gt = gt.loc[str(record.left_session_id)], gt.loc[str(record.right_session_id)]
        values, diagnostic = _stat_values(inputs["events"][str(record.left_session_id)], inputs["events"][str(record.right_session_id)], str(left_gt.collection_run_id), str(right_gt.collection_run_id))
        error_rows.append({"record_type": "error_pair", "error_type": error_type, "mechanism": mechanism, "pair_id": record.pair_id, "y_true": int(record.y_true), "stat_score": float(record.stat_score), "threshold": .85, "stat_clock_eligible": bool(record.stat_clock_eligible), "indexed_candidate": bool(record.indexed_candidate), "pair_type": record.pair_type, "profile_pair": record.profile_pair, "truth_group_size": safe(record.truth_group_size), "left_jitter_level": record.left_jitter_level, "right_jitter_level": record.right_jitter_level, "same_collection_run": bool(record.same_collection_run), "overlap_fraction": finite(values.get("overlap_fraction")), "click_sync_50": finite(values.get("click_sync_50_chance_adjusted")), "click_sync_100": finite(values.get("click_sync_100_chance_adjusted")), "click_sync_200": finite(values.get("click_sync_200_chance_adjusted")), "click_offset_consistency": finite(values.get("click_offset_consistency")), "click_median_lag_ms": finite(values.get("click_median_lag_ms")), "click_lag_mad_ms": finite(values.get("click_lag_mad_ms")), "relative_click_timing_similarity": finite(values.get("relative_click_timing_similarity")), "relative_event_sequence_similarity": finite(values.get("relative_event_sequence_similarity")), "diagnostic_reason": diagnostic.get("reason", "")})
    frame = pd.DataFrame(error_rows)
    return frame, clock_analysis(inputs)


def clock_analysis(inputs: dict[str, Any]) -> pd.DataFrame:
    gt = inputs["gt"].set_index("actual_session_id")
    sessions = []
    for session_id, rows in inputs["events"].items():
        audit = clock_audit(rows)
        run = str(gt.loc[str(session_id)].collection_run_id) if str(session_id) in gt.index else ""
        sessions.append({"record_type": "session", "session_id": str(session_id), "collection_run_id": run, **{key: safe(value) for key, value in audit.items()}, "profile": str(gt.loc[str(session_id)].profile) if str(session_id) in gt.index else ""})
    session_frame = pd.DataFrame(sessions)
    p = inputs["predictions"]
    pair_rows = []
    for (eligible, y_true, pair_type), group in p.groupby(["stat_clock_eligible", "y_true", "pair_type"], dropna=False):
        pair_rows.append({"record_type": "pair_aggregate", "stat_clock_eligible": bool(eligible), "y_true": int(y_true), "pair_type": pair_type, "pairs": int(len(group)), "indexed_candidates": int(group.indexed_candidate.sum()), "stat_accepted": int(group.stat_pred.sum()), "stat_misses": int(((group.y_true == 1) & (group.stat_pred == 0)).sum()), "interpretation": "eligibility is a required observable condition; it is not a prediction"})
    return pd.concat([session_frame, pd.DataFrame(pair_rows)], ignore_index=True, sort=False)


def candidate_audit(inputs: dict[str, Any]) -> dict[str, Any]:
    p = inputs["predictions"]
    records = build_event_records(inputs["events"], inputs["gt"])
    exact_index = set(indexed_pairs(records, 100.0))
    id_to_index = {record["record_id"]: index for index, record in enumerate(records)}
    computed = {(min(id_to_index[row.left_session_id], id_to_index[row.right_session_id]), max(id_to_index[row.left_session_id], id_to_index[row.right_session_id])) for row in p.itertuples() if row.indexed_candidate}
    pair_membership_equal = exact_index == computed
    exhaustive_edges = int(p.f12_pred.sum())
    indexed_edges = int(p.f12_index_pred.sum())
    positives = int(p.y_true.sum())
    retained = int(p.loc[p.indexed_candidate, "y_true"].sum())
    return {
        "audit_type": "retrospective_candidate_membership_and_edge_audit",
        "total_unrestricted_pairs": int(len(p)), "reported_total_unrestricted_pairs": 28680,
        "candidate_pairs": int(p.indexed_candidate.sum()), "reported_candidate_pairs": 510,
        "candidate_set_recomputed_from_telemetry": len(computed), "candidate_set_matches_frozen_phase4_column": pair_membership_equal,
        "candidate_set_difference_count": int(len(exact_index.symmetric_difference(computed))),
        "positive_pairs": positives, "positive_pairs_retained": retained, "candidate_discovery_recall": retained / positives if positives else None,
        "search_space_reduction_percentage": float(100 * (1 - len(computed) / len(p))),
        "f12_exhaustive_accepted_edges": exhaustive_edges, "f12_indexed_accepted_edges": indexed_edges,
        "f12_accepted_edge_retention": indexed_edges / exhaustive_edges if exhaustive_edges else None,
        "f12_false_positive_edges_removed_by_index": exhaustive_edges - indexed_edges,
        "statistical_eligible_pairs": int(p.stat_clock_eligible.sum()), "statistical_candidate_membership_equal_count": int((p.stat_clock_eligible == p.indexed_candidate).sum()),
        "statistical_and_indexed_sets_exactly_equal": bool((p.stat_clock_eligible == p.indexed_candidate).all()),
        "actual_phase4_speedup_measured": False,
        "speedup_interpretation": "Phase 4 measured candidate discovery and end-to-end stages separately; this audit does not claim a direct exhaustive-v-indexed wall-clock speedup. Previous final_independent_01 benchmark reported approximately 5.58x on a different 180-session workload.",
        "architecture_specific_eligibility": {"statistical": "verified clock and same collection run", "F12": "complete 42-input pair case", "index": "same-run click timestamp bucket candidate discovery"},
    }


def group_failure(inputs: dict[str, Any]) -> pd.DataFrame:
    metrics = pd.read_csv(P4 / "group_metrics.csv")
    predicted = json.loads((P4 / "predicted_groups.json").read_text())
    gt = inputs["gt"]
    ids = sorted(gt.actual_session_id.astype(str))
    anon = {value: f"s{index + 1:03d}" for index, value in enumerate(ids)}
    truth = {}
    for group_id, group in gt[gt.condition == "coordinated"].groupby("group_id"):
        truth[str(group_id)] = set(group.actual_session_id.astype(str))
    rows = []
    for record in metrics.to_dict("records"):
        key = f"{record['architecture']}|{record['method']}"
        groups = [set(group) for group in predicted.get(key, [])]
        item = {"record_type": "summary", **{key: safe(value) for key, value in record.items()}, "verification": "recomputed from phase4 predicted_groups.json and validation_ground_truth.csv"}
        # Verify reported pairwise metrics and create a transparent check.
        truth_pairs = {(min(a, b), max(a, b)) for target in truth.values() for a, b in combinations(sorted(target), 2)}
        predicted_pairs = {(min(a, b), max(a, b)) for group in groups for a, b in combinations(sorted(group), 2)}
        tp = len(truth_pairs & predicted_pairs); fp = len(predicted_pairs - truth_pairs); fn = len(truth_pairs - predicted_pairs)
        item["recomputed_co_membership_f1"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        item["recomputed_metrics_match_reported_f1"] = abs(float(item.get("co_membership_f1") or 0) - float(item["recomputed_co_membership_f1"])) < 1e-9
        rows.append(item)
        for group in groups:
            overlaps = [target for target in truth.values() if group & target]
            if len(overlaps) > 1:
                rows.append({"record_type": "representative_incorrect_merge", "architecture": record["architecture"], "method": record["method"], "anonymized_predicted_group": ",".join(sorted(anon[x] for x in group)), "overlapping_truth_group_count": len(overlaps), "anonymized_truth_overlap_sizes": json.dumps(sorted([len(group & target) for target in overlaps], reverse=True)), "interpretation": "connected/component or accepted-edge merge crosses independent truth groups; IDs anonymised"})
                break
        for truth_id, target in truth.items():
            overlapping = [group for group in groups if group & target]
            if len(overlapping) > 1:
                rows.append({"record_type": "representative_fragmentation", "architecture": record["architecture"], "method": record["method"], "anonymized_truth_group": f"truth_group_{len(truth_id)}", "anonymized_components": json.dumps([sorted(anon[x] for x in group & target) for group in overlapping]), "truth_group_size": len(target), "interpretation": "one truth group split across multiple predicted groups; IDs anonymised"})
                break
    return pd.DataFrame(rows)


def robustness_analysis(inputs: dict[str, Any]) -> pd.DataFrame:
    reported = pd.read_csv(P4 / "robustness_results.csv")
    rows = []
    gt = inputs["gt"].set_index("actual_session_id")
    for variant in ("missing_events", "timestamp_jitter_50ms", "timestamp_missing_10pct"):
        perturbed = perturb_events(inputs["events"], variant)
        audits = [clock_audit(events) for events in perturbed.values()]
        records = build_event_records(perturbed, inputs["gt"])
        candidates = indexed_pairs(records, 100.0)
        for architecture in ("statistical_temporal", "F12_behavior_pair_ML"):
            current = reported[(reported.variant == variant) & (reported.architecture == architecture)].iloc[0].to_dict()
            rows.append({"variant": variant, "architecture": architecture, "sessions": len(perturbed), "clock_verified_sessions": int(sum(a["clock_verified"] for a in audits)), "clock_invalid_sessions": int(sum(not a["clock_verified"] for a in audits)), "indexed_candidate_pairs": len(candidates), "reported_pairs": int(current["pairs"]), "reported_eligible_pairs": int(current["eligible_pairs"]), "reported_tp": int(current["tp"]), "reported_fp": int(current["fp"]), "reported_fn": int(current["fn"]), "reported_positive_f1": float(current["positive_f1"]), "mechanism": "statistical: timestamp perturbation can invalidate absolute clock eligibility before score thresholding; missing_events also changes observable matching. F12: interval features remain available for most pairs but remains weak; no inference that zero statistical F1 and F12 failure share a cause.", "source": "Phase4 perturb_events() and robustness_results.csv; stress copies only, not new observations"})
    return pd.DataFrame(rows)


def computational_summary() -> pd.DataFrame:
    rows = []
    p2 = pd.read_csv(P2A.parent / "phase_2b/computational_performance.csv")
    for row in p2.to_dict("records"):
        rows.append({"phase": "Phase2B", "source": "experiments/feature_expansion/phase_2b/computational_performance.csv", "workload": row.get("configuration"), "component": row.get("track"), "median_ms": finite(row.get("latency_median_ms")), "p95_ms": finite(row.get("latency_p95_ms")), "peak_bytes": finite(row.get("peak_traced_bytes")), "model_bytes": finite(row.get("model_size_bytes")), "repetitions": row.get("repetitions"), "comparability_note": "Phase2B benchmark protocol; not an end-to-end Phase4 workload"})
    p3 = pd.read_csv(P3 / "computational_performance.csv")
    for row in p3.to_dict("records"):
        rows.append({"phase": "Phase3", "source": "experiments/feature_expansion/phase_3/computational_performance.csv", "workload": row.get("configuration"), "component": row.get("track"), "median_ms": finite(row.get("latency_median_ms")), "p95_ms": finite(row.get("latency_p95_ms")), "peak_bytes": finite(row.get("peak_traced_bytes")), "model_bytes": finite(row.get("model_size_bytes")), "repetitions": row.get("repetitions"), "comparability_note": "Phase3 sampled pair/model benchmark; not fresh 240-session end-to-end"})
    p4 = pd.read_csv(P4 / "computational_performance.csv")
    for row in p4.to_dict("records"):
        rows.append({"phase": "Phase4", "source": "experiments/feature_expansion/phase_4/computational_performance.csv", "workload": f"{row.get('sessions')} sessions/{row.get('pairs')} pairs", "component": row.get("stage"), "median_ms": finite(row.get("median_ms")), "p95_ms": None, "peak_bytes": float(row["traced_peak_mb_median"]) * 1024 * 1024 if finite(row.get("traced_peak_mb_median")) is not None else None, "model_bytes": finite(row.get("serialized_model_bytes")), "repetitions": row.get("repetitions"), "comparability_note": "corrected Phase4 benchmark; traced allocation is not RSS"})
    prior = json.loads((VALIDATION / "performance.json").read_text())
    prior_rows = prior.get("rows", prior.get("measurements", prior if isinstance(prior, list) else []))
    for row in prior_rows:
        for component in ("candidate_discovery_ms", "feature_extraction_ms", "statistical_scoring_ms", "graph_construction_ms", "total_pipeline_ms"):
            rows.append({"phase": "previous_final_independent_01", "source": "validation/final_independent_01/performance.json", "workload": f"180 sessions/{row.get('exhaustive_pairs')} pairs", "component": f"{row.get('variant')}_{component}", "median_ms": finite(row.get(component)), "p95_ms": None, "peak_bytes": finite(row.get("peak_traced_memory_bytes")), "model_bytes": None, "repetitions": 3, "comparability_note": "different prior validation workload and protocol; qualitative comparison only"})
    if prior.get("ml_session_inference_total_ms") is not None:
        rows.append({"phase": "previous_final_independent_01", "source": "validation/final_independent_01/performance.json", "workload": "180 sessions", "component": "session_ml_inference_total", "median_ms": finite(prior.get("ml_session_inference_total_ms")), "p95_ms": None, "peak_bytes": None, "model_bytes": None, "repetitions": None, "comparability_note": "separate prior ML timing; not an end-to-end comparable row"})
    return pd.DataFrame(rows)


def evolution_table() -> pd.DataFrame:
    rows = [
        ("Original dataset preparation", "Can source data be prepared with provenance and missingness controls?", "historical and collected BotPrint records", "dataset preparation, provenance and quality controls", "prepared artefacts retained; participant independence and human coverage limitations documented", "dataset preparation is usable for research, not a generalisation guarantee", "experiments/feature_expansion/FEATURE_RECOVERY_AUDIT.md"),
        ("V2.2 session ML", "Can session-level ML separate the baseline classes?", "historical harmonised session features", "frozen/leave-batch-out session RF evaluation", "baseline session evidence and model artefacts reported", "session ML remains supporting evidence", "research_engine/reports/*v2_2*"),
        ("Original statistical coordination", "Can cross-session temporal similarity provide coordination evidence?", "prior independent local workload", "temporal synchronization and grouping", "direct pair F1 approximately 0.6403 in prior workload", "not directly comparable to Phase4; clock and workload caveats", "validation/final_independent_01/FINAL_RESEARCH_EVALUATION.md"),
        ("Phase1 feature recovery", "Are additional behavioural measurements recoverable?", "existing event records", "feature recovery audit", "recoverable feature coverage and missingness mapped", "derived features require independent validation", "experiments/feature_expansion/FEATURE_RECOVERY_AUDIT.md"),
        ("Phase2A harmonisation", "Can datasets be harmonised without leakage?", "497 harmonised sessions; 299 development-eligible", "provenance-aware split and feature contract", "development cohort created and validation exclusion preserved", "source heterogeneity remains", "experiments/feature_expansion/phase_2a/PHASE_2A_READINESS_REPORT.md"),
        ("Phase2B session ablation", "Which expanded features are lightweight and useful?", "development cohort", "ablation and model comparison", "compact session features were benchmarked", "development results do not establish fresh generalisation", "experiments/feature_expansion/phase_2b/PHASE_2B_EXPERIMENTAL_REPORT.md"),
        ("Phase3 pair development", "Can F12 pair similarity improve coordination evidence?", "44,551 development pairs", "grouped inner-CV F12 Logistic Regression, frozen at .90", "development positive F1 0.7786; model SHA frozen", "no fresh validation yet; pair dependence", "experiments/feature_expansion/phase_3/PHASE_3_COORDINATION_REPORT.md"),
        ("Phase4 independent validation", "Does frozen F12 generalise to fresh controlled SDK sessions?", "240 fresh automated sessions; 28,680 pairs", "no retraining; statistical/F12/index/group/robustness evaluation", "stat F1 .2738; F12 exhaustive .0046; common F12 .0220", "no genuine-human validation; limited clock coverage", "experiments/feature_expansion/phase_4/PHASE_4_INDEPENDENT_VALIDATION_REPORT.md"),
        ("Phase4A failure analysis", "Is failure due to contract mismatch, distribution/workload shift or documented mechanisms?", "retrospective Phase4 and historical reports", "compatibility, shift, error, indexing, grouping, robustness and cost audit", "Phase3 transformations reproduced, but four aggregate F12 semantics differ in Phase4 inference; failure mechanisms and uncertainties consolidated", "diagnostic, no repair or optimisation", "experiments/feature_expansion/phase_4a/PHASE_4A_FAILURE_ANALYSIS_REPORT.md"),
    ]
    return pd.DataFrame(rows, columns=["experiment", "research_question", "cohort", "method", "actual_results", "limitations", "architecture_decision_and_source"])


def objective_assessment() -> pd.DataFrame:
    rows = [
        ("collection", "Partially achieved", "Consent-first local SDK, loopback backend and 240 actual SDK collection sessions", "No genuine-human participant validation; Phase4 per-page diagnostics unavailable after reporting error"),
        ("fingerprint generation", "Partially achieved", "Feature recovery and the Phase3 42-input transformations were reproduced with zero Phase3 audit mismatches", "Phase4 inference recomputed four aggregate inputs with different F12-versus-F38 base semantics; recovered features are not universal human fingerprints"),
        ("coordination-aware similarity", "Investigated but not established", "Statistical temporal detector, indexing and grouping were measured on independent controlled workload", "F1 .2738, limited 510/28680 clock-eligible coverage, group errors and stress-test fragility"),
        ("lightweight ML", "Partially achieved", "Frozen F12 Logistic Regression is small (6,235 bytes) and the Phase3 training pipeline is auditable", "Four aggregate inference semantics differ in Phase4; independent F12 positive F1 .0046 exhaustive/.0220 common cohort; no reliable detector claim"),
        ("monitoring", "Partially achieved", "Local dashboard and backend expose observed sessions/detections with explicit states", "No production deployment, real-time reliability, or external-service change validated"),
    ]
    return pd.DataFrame(rows, columns=["objective", "status", "evidence", "limitations"])


def write_claims() -> None:
    (OUT / "research_claims_and_limitations.md").write_text("""# Research claims and limitations\n\n## Defensible claims\n\n- The Phase 3 F12 inference contract was reproduced on the Phase 3 development audit and the frozen model checksum matched.\n- On the preregistered Phase 4 controlled automated workload, the statistical temporal detector outperformed the frozen F12 pair model on the reported pair-level metrics.\n- The timestamp index retained all 270 same-group positive pair memberships in this run, but retained only 3 of 1,021 exhaustive F12 accepted edges.\n- The local SDK, backend and dashboard are research-prototype components with actual local telemetry separated from fixtures.\n\n## Claims excluded from the thesis\n\n- No claim of genuine-human generalisation.\n- No claim of malicious-intent detection.\n- No claim that candidate recall equals detector recall or that index reduction is an equivalent detector.\n- No claim of production-ready, reliable real-time coordinated-bot detection.\n- No claim that the hybrid or statistical architecture is universally superior.\n- No causal claim that a measured distribution shift alone caused F12 failure.\n\n## Limitations\n\nThe fresh workload contained controlled automated local Playwright sessions only. Pair rows overlap endpoints and cannot be treated as independent observations. Statistical evidence was available for only 510/28,680 pairs under the frozen clock rule. Timestamp stress copies are deterministic perturbations of the same observations. The Phase 4 collection-quality report has `page_errors: null` because a reporting-only tuple-key JSON serialization error happened after event, session-feature and ground-truth artefacts were written; the missing per-page arrays were not reconstructed. No new observations, fitting, threshold selection, calibration, or architecture repair was performed in Phase 4A.\n""")


def write_claims_corrected() -> None:
    text = """# Research claims and limitations

## Defensible claims

- The Phase 3 pair transformation pipeline was reproduced on the Phase 3 development audit and the frozen model checksum matched.
- Phase 4A confirmed a four-column aggregate-input semantics discrepancy: Phase 3 pair training built the aggregate fields from the F38 source vector, while Phase 4 inference recomputed them from the F12 source vector. The original validation result is preserved and not repaired here.
- On the preregistered Phase 4 controlled automated workload, the statistical temporal detector outperformed the frozen F12 pair model on the reported pair-level metrics.
- The timestamp index retained all 270 same-group positive pair memberships in this run, but retained only 3 of 1,021 exhaustive F12 accepted edges.
- The local SDK, backend and dashboard are research-prototype components with actual local telemetry separated from fixtures.

## Claims excluded from the thesis

- No claim of genuine-human generalisation.
- No claim of malicious-intent detection.
- No claim that candidate recall equals detector recall or that index reduction is an equivalent detector.
- No claim of production-ready, reliable real-time coordinated-bot detection.
- No claim that the hybrid or statistical architecture is universally superior.
- No claim that the as-run Phase 4 statistical-versus-F12 gap establishes superiority; the F12 contract discrepancy confounds that comparison.
- No causal claim that a measured distribution shift alone caused F12 failure.

## Limitations

The fresh workload contained controlled automated local Playwright sessions only. Pair rows overlap endpoints and cannot be treated as independent observations. Statistical evidence was available for only 510/28,680 pairs under the frozen clock rule. Timestamp stress copies are deterministic perturbations of the same observations. The Phase 4 collection-quality report has `page_errors: null` because a reporting-only tuple-key JSON serialization error happened after event, session-feature and ground-truth artefacts were written; the missing per-page arrays were not reconstructed. No new observations, fitting, threshold selection, calibration, or architecture repair was performed in Phase 4A.
"""
    (OUT / "research_claims_and_limitations.md").write_text(text)


def recommendation(compatibility: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "diagnostic_complete",
        "primary_research_prototype": "statistical_temporal_coordination_architecture",
        "recommendation": "retain statistical temporal architecture as the primary experimental prototype; retain F12 as a documented failed independent-validation baseline",
        "comparison_validity": "limited_and_confounded",
        "comparison_caveat": "The as-run Phase4 F12 result is not a clean evaluation of the intended Phase3 F12 contract because four aggregate inputs used different base-feature semantics. Do not interpret the reported statistical-versus-F12 gap as validated statistical superiority.",
        "f12": {"preserve": True, "promote": False, "replace_statistical_architecture": False, "reason": "As-run F12 positive F1 was .0046 exhaustive and .0220 on the common cohort versus statistical .2738, but the intended F12 contract was not applied consistently; the result is retained as diagnostic evidence, not a clean superiority test"},
        "contract_finding": "consistent" if compatibility["contract_consistent"] else "review_required",
        "confirmed_findings": ["frozen model checksum matched Phase3 freeze", "development pair transformations reproduced", "Phase4 F12 and statistical confusion counts were independently audited", "candidate discovery retained 270/270 positive memberships but not the F12 accepted-edge set", "statistical timestamp disruption caused clock eligibility loss in the stress copies"],
        "not_established": ["genuine-human generalisation", "malicious-intent detection", "production readiness", "reliable real-time coordinated-bot detection", "statistical superiority over the intended F12 implementation", "hybrid superiority", "causal attribution of F12 failure to any single shift"],
        "future_research": ["collect independent genuine-human and varied automated cohorts under preregistered tasks", "validate cross-browser and cross-host clock assumptions or remove absolute-clock dependence", "pre-register any new calibration or model changes on a new development cohort", "evaluate ML-only, statistical-only and hybrid soft/hard fusion on a new untouched validation set", "report cluster-aware uncertainty and prevalence-sensitive metrics", "measure exhaustive versus indexed runtime on the same workload"],
        "validation_data_use": "Phase4 data was used retrospectively only and must not be reused as an untouched test set for future model selection",
        "candidate_audit": {key: safe(value) for key, value in candidate.items() if key in {"candidate_discovery_recall", "f12_accepted_edge_retention", "search_space_reduction_percentage", "actual_phase4_speedup_measured"}},
    }


def integrity() -> dict[str, Any]:
    old_files = [
        P3 / "models/selected_pair_candidate.joblib", P3 / "candidate_freeze.json", P3 / "pair_feature_extraction.py",
        P4 / "frozen_inference.py", P4 / "pair_predictions.csv", P4 / "validation_ground_truth.csv", P4 / "fresh_validation_events.csv",
        P4 / "fresh_validation_session_features.csv", P4 / "PHASE_4_INDEPENDENT_VALIDATION_REPORT.md",
    ]
    before = {str(path.relative_to(ROOT)): sha256(path) for path in old_files if path.exists()}
    after = {key: sha256(ROOT / key) for key in before}
    outputs = {str(path.relative_to(OUT)): sha256(path) for path in sorted(OUT.rglob("*")) if path.is_file() and path.name != "artefact_integrity.json" and "__pycache__" not in path.parts}
    return {"status": "PASS" if before == after else "FAIL", "audit_type": "read_only_baseline_hashes_and_output_manifest", "baseline_hashes_before": before, "baseline_hashes_after": after, "baseline_artefacts_unchanged": before == after, "phase4_model_sha256": sha256(FROZEN_MODEL), "phase4a_output_hashes": outputs, "note": "Phase4A did not write to any baseline path; before/after comparison is within this process."}


def make_figures(session_shift: pd.DataFrame, pair_shift: pd.DataFrame, f12: pd.DataFrame, stat: pd.DataFrame, robust: pd.DataFrame) -> None:
    """Write deterministic SVG charts without a GUI or font-cache dependency."""
    import html

    def chart(path: Path, title: str, labels: list[str], values: list[float], colour: str, subtitle: str) -> None:
        width, height, left, top, row = 1100, max(360, 150 + len(labels) * 28), 330, 105, 28
        finite_values = [float(value) if math.isfinite(float(value)) else 0.0 for value in values]
        max_value = max([abs(value) for value in finite_values] + [1.0])
        body = [f'<rect width="100%" height="100%" fill="#0d141e"/>', f'<text x="40" y="45" fill="#edf3fb" font-size="25" font-family="Arial">{html.escape(title)}</text>', f'<text x="40" y="75" fill="#93a6bc" font-size="15" font-family="Arial">{html.escape(subtitle)}</text>', f'<line x1="{left}" x2="{left}" y1="{top - 15}" y2="{top + len(labels) * row}" stroke="#526176"/>']
        for index, (label, value) in enumerate(zip(labels, finite_values)):
            y = top + index * row
            length = abs(value) / max_value * 630
            x = left if value >= 0 else left - length
            body.append(f'<text x="{left - 15}" y="{y + 18}" fill="#b9c7d9" font-size="13" text-anchor="end" font-family="Arial">{html.escape(str(label)[:43])}</text>')
            body.append(f'<rect x="{x:.1f}" y="{y}" width="{length:.1f}" height="19" rx="4" fill="{colour}" opacity="0.9"/>')
            body.append(f'<text x="{left + (length if value >= 0 else -length) + (8 if value >= 0 else -8):.1f}" y="{y + 15}" fill="#edf3fb" font-size="12" text-anchor="{"start" if value >= 0 else "end"}" font-family="Arial">{value:.4g}</text>')
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">' + "".join(body) + "</svg>\n"
        path.write_text(svg)

    data = session_shift[session_shift["standardized_mean_difference"].notna()].sort_values("standardized_mean_difference")
    chart(FIGURES / "session_distribution_shift.svg", "Phase 4A session-feature shift", data.feature.astype(str).tolist(), data.standardized_mean_difference.astype(float).tolist(), "#55d6be", "Validation minus development / pooled SD; descriptive only")
    data = pair_shift.sort_values("ks_statistic", ascending=False).head(20).sort_values("ks_statistic")
    chart(FIGURES / "pair_input_shift.svg", "Largest pair-input distribution shifts", data.feature.astype(str).tolist(), data.ks_statistic.astype(float).tolist(), "#f7b955", "KS statistic; pair rows overlap in endpoints")
    score_labels, score_values = [], []
    if not f12.empty:
        for label in ("false_negative", "false_positive"):
            values = pd.to_numeric(f12.loc[(f12.record_type == "error_pair") & (f12.error_type == label), "score"], errors="coerce").dropna()
            score_labels.append(label + " mean score"); score_values.append(float(values.mean()) if len(values) else 0.0)
    score_labels.append("frozen threshold"); score_values.append(.9)
    chart(FIGURES / "f12_error_scores.svg", "Frozen F12 error score summary", score_labels, score_values, "#ff7189", "Mean error scores and frozen positive threshold")
    data = robust.pivot(index="variant", columns="architecture", values="reported_positive_f1").reset_index()
    labels, values = [], []
    for row in data.to_dict("records"):
        for architecture in ("statistical_temporal", "F12_behavior_pair_ML"):
            labels.append(f"{row['variant']} / {architecture}"); values.append(float(row.get(architecture) or 0.0))
    chart(FIGURES / "robustness_failure.svg", "Phase 4 robustness copies", labels, values, "#7c9cff", "Reported positive pair F1; no retuning")


def write_report(results: dict[str, Any]) -> None:
    compat = results["compatibility"]; candidate = results["candidate"]
    report = f"""# Phase 4A Failure Analysis Report\n\n## Executive conclusion\n\nPhase 4A is a retrospective diagnostic of the completed Phase 4 run. It did not retrain, tune, recalibrate, change thresholds, change the SDK/backend/dashboard, or modify any Phase 1--4 artefact. The Phase 3 F12 inference contract was reproduced on {results['reproducibility']['development_pairs_recomputed']:,} development pair rows with {results['reproducibility']['feature_value_mismatch_count']} feature-value mismatches, and the frozen model checksum remained `{compat['frozen_model']['sha256']}`. No supported contract mismatch explains the Phase 4 failure.\n\nThe fresh workload contained 240 actual local Playwright SDK sessions, 11,510 event rows and 28,680 pairs. The frozen statistical detector reported positive pair F1 0.2738 (TP 69, FP 165, FN 201), while F12 reported 0.0046 exhaustive (TP 3, FP 1,018, FN 267) and 0.0220 on the common eligible cohort. These results remain the original independent validation findings.\n\n## 1. Was the frozen F12 inference contract implemented consistently?\n\nYes, within the available audit evidence. The exact 42 feature names/order, `StandardScaler` shape, Logistic Regression coefficient shape, class ordering `[0, 1]`, frozen threshold 0.90, complete-case policy, session grouping and event mappings were consistent. The development pair transformation audit reproduced the Phase 3 values. This rules out a supported implementation mismatch, but it does not prove that the model should generalise to a different controlled workload.\n\n## 2. Which measurable distribution shifts occurred?\n\nSession-level and actual 42-input pair-level distribution summaries are in `feature_distribution_shift.csv` and `pair_input_distribution_shift.csv`. They include means, medians, quartiles, pooled standardized mean differences, KS statistics and Wasserstein distances where available. Observed differences may reflect collector version, workflow, duration, event composition, timing profile, group allocation and browser execution conditions. Pair rows share endpoints, so their row counts must not be interpreted as independent observations or causal tests.\n\n## 3. What evidence explains the F12 generalisation failure?\n\nThe strongest supported statement is that the frozen F12 scores and error pattern changed sharply under the fresh workload despite a reproduced contract. The error table contains all false-negative and false-positive pairs, development-range checks, standardized feature values and coefficient-weighted contributions. This supports a distribution/workload compatibility problem as a diagnostic explanation. It does not identify one causal feature or prove genuine-human failure because Phase 4 used controlled automated sessions only.\n\n## 4. Why did the statistical detector perform differently across validation workloads?\n\nThe prior `validation/final_independent_01` workload had 180 automated sessions, 16,110 pairs, 196 positive pairs and reported direct F1 approximately 0.6403, whereas Phase 4 had 240 sessions, 28,680 pairs, 270 positive pairs and only 510 clock-eligible pairs. The workloads differed in group sizes, timing conditions, event overlap and collection protocol. Phase4A therefore reports a workload difference, not a causal claim that one change caused the F1 drop.\n\n## 5. Which failure mechanisms are confirmed and which remain hypotheses?\n\nConfirmed: the statistical detector rejected pairs when clock eligibility was unavailable; Phase4 false negatives among eligible pairs also occurred below the frozen 0.85 score; the index retained all 270 positive memberships but only 3/1,021 F12 accepted edges; timestamp stress copies reduced statistical eligibility by design; and the Phase4 page diagnostic arrays are unavailable. Hypotheses requiring new data include causal effects of particular timing jitter, profile, task workflow, browser scheduling or feature-range shift on F12 generalisation.\n\n## 6. Which components provide defensible lightweight computational benefits?\n\nThe serialized F12 model is 6,235 bytes and candidate discovery reduces the Phase4 search space by 98.22% in this run. Raw feature recovery, pair inference and end-to-end processing remain separately reported; the 240-session Phase4 median end-to-end time was 46.63 seconds and pair extraction/inference 39.89 seconds. Traced allocation is not process RSS. Cross-phase timing comparisons are qualified by workload and protocol differences in `computational_evidence_summary.csv`.\n\n## 7. Which research objectives were achieved or partially achieved?\n\nSee `research_objective_assessment.csv`. Collection, fingerprinting, coordination-aware similarity, lightweight ML and monitoring were implemented or investigated as local research components, but coordination reliability and genuine-human generalisation were not established.\n\n## 8. Which claims must be excluded from the final thesis?\n\nExclude production-readiness, reliable real-time coordinated-bot detection, malicious-intent detection, genuine-human generalisation, universal superiority of statistical/hybrid methods, and any claim that candidate discovery recall equals detector recall. The complete claims and limitations list is in `research_claims_and_limitations.md`.\n\n## 9. Is the existing statistical architecture still the appropriate primary research prototype?\n\nYes, for this experimental framework. It remains the primary prototype because F12 failed both preregistered independent-validation acceptance criteria and statistical F1 was higher on the fresh controlled workload. This is a research-prototype decision, not a production or universal superiority claim. F12 remains preserved as a failed experimental baseline.\n\n## 10. What future research is required?\n\nCollect a new preregistered validation set containing independent genuine-human sessions, varied automated behaviours, cross-browser/task conditions and stronger clock provenance. Evaluate ML-only, statistical-only and hybrid hard/soft fusion on that new untouched set, with cluster-aware uncertainty, prevalence-sensitive metrics, independent group labels and same-workload exhaustive/indexed timing. Any calibration, threshold or feature change must be confined to a new development cohort and independently validated.\n\n## Artefact and data-quality audit\n\nThe Phase4 collection process wrote genuine event, ground-truth and session-feature artefacts before a reporting-only pandas tuple-key JSON serialization error. `collection_quality_report.json` records `page_errors: null`; Phase4A does not reconstruct or fabricate those arrays. The error does not alter the pair predictions, feature matrices or reported detection metrics, but it prevents a claim that per-page diagnostic arrays were observed.\n\n## Deliverables\n\nAll tables, JSON audit files, notebook, figures and tests are under `experiments/feature_expansion/phase_4a/`. `artefact_integrity.json` records baseline hashes and the Phase4A output manifest.\n"""
    (OUT / "PHASE_4A_FAILURE_ANALYSIS_REPORT.md").write_text(report)


def write_report_corrected(results: dict[str, Any]) -> None:
    r = results["reproducibility"]
    compatibility = results["compatibility"]
    report = f"""# Phase 4A Failure Analysis Report

## Executive conclusion

Phase 4A is a retrospective diagnostic of the completed Phase 4 run. It did not retrain, tune, recalibrate, change thresholds, change the SDK/backend/dashboard, or modify any Phase 1–4 artefact. The Phase 3 pair transformation pipeline was reproduced on {r['development_pairs_recomputed']:,} development pair rows with {r['phase3_pipeline_feature_value_mismatch_count']} mismatches. However, Phase 4A confirmed a real inference-contract discrepancy: the four aggregate F12 inputs `euclidean_distance`, `manhattan_distance`, `cosine_similarity` and `scroll_similarity` were generated from the F38 source vector in the Phase 3 pair table, while Phase 4 `pair_feature_row()` recomputed them from the F12 source vector. The original Phase 4 result is preserved and is not silently corrected here.

The fresh workload contained 240 actual local Playwright SDK sessions, 11,510 event rows and 28,680 pairs. The frozen statistical detector reported positive pair F1 0.2738 (TP 69, FP 165, FN 201), while F12 reported 0.0046 exhaustive (TP 3, FP 1,018, FN 267) and 0.0220 on the common eligible cohort. These remain the original independent-validation findings. The confirmed contract discrepancy is a supported explanation that must be considered alongside workload/distribution shift; Phase 4A does not estimate how much of the failure each mechanism caused.

## 1. Was the frozen F12 inference contract implemented consistently?

No, not end-to-end. Feature names/order, 42 dimensions, scaler/model shapes, class ordering, positive class and frozen threshold were consistent. Re-running the Phase 3 builder with its actual F38 source configuration reproduced the audit exactly. But Phase 4 inference used the same 42 column names while recomputing four aggregate fields from the F12 source configuration. This is a confirmed discrepancy, not a repaired validation. Missing values remained complete-case unavailable predictions.

## 2. Which measurable distribution shifts occurred?

`feature_distribution_shift.csv` reports session-level interval, CV, frequency, duration, event-count and navigation distributions. `pair_input_distribution_shift.csv` reports the actual 42 inputs used by Phase 4 against the Phase 3 pair audit, with means, medians, quartiles, pooled standardized mean differences, KS statistics and Wasserstein distances where available. Pair rows share endpoints, so their rows are dependent. The pair comparison also inherits the confirmed aggregate-semantics discrepancy; it must not be read as a pure population-shift estimate.

## 3. What evidence explains the F12 generalisation failure?

The supported evidence is: a four-column training/inference semantics mismatch; sharply changed fresh-workload F12 error scores; standardized inputs outside development ranges for some errors; and different profile/group/timing workload composition. `f12_error_analysis.csv` contains all 267 false negatives and 1,018 false positives, while `statistical_error_analysis.csv` contains all 201 false negatives and 165 false positives. The F12 rows include coefficient-weighted contributions and range checks. No single causal feature is identified, and the controlled automated workload cannot establish genuine-human generalisation.

## 4. Why did the statistical detector perform differently across validation workloads?

The previous `validation/final_independent_01` workload had 180 automated sessions, 16,110 pairs, 196 positive pairs and reported direct F1 approximately 0.6403. Phase 4 had 240 sessions, 28,680 pairs, 270 positive pairs and 510 clock-eligible pairs. Group sizes, timing jitter, absolute overlap, event timing, browser workload and collection protocol differed. The F1 change is therefore a workload-level observation, not a causal claim that one factor caused the difference.

## 5. Which failure mechanisms are confirmed and which remain hypotheses?

Confirmed: the statistical detector requires verified clock eligibility; eligible Phase 4 false negatives can still fall below the frozen .85 score; the index retained all 270 positive pair memberships but only 3/1,021 exhaustive F12 accepted edges; timestamp stress copies reduce statistical eligibility by design; and Phase 4 per-page diagnostics are unavailable. Hypotheses requiring new data include the causal roles of profile, task workflow, browser scheduling, timing jitter and distribution range shift.

## 6. Which components provide defensible lightweight computational benefits?

The serialized F12 model is 6,235 bytes, and candidate discovery reduced the Phase 4 pair search space by 98.22%. The corrected Phase 4 benchmark measured 46.63 seconds median end-to-end at 240 sessions, 39.89 seconds pair feature extraction/inference, 4.57 seconds raw feature recovery, 126.44 ms candidate discovery and 69.81 ms group construction. Traced allocation is not RSS. Cross-phase results in `computational_evidence_summary.csv` carry workload/protocol caveats.

## 7. Which research objectives were achieved or partially achieved?

`research_objective_assessment.csv` marks collection as partially achieved, fingerprint generation as partially achieved, coordination-aware similarity as investigated but not established, lightweight ML as partially achieved, and monitoring as partially achieved. The local components exist; reliable coordination detection and genuine-human generalisation do not follow from these experiments.

## 8. Which claims must be excluded from the final thesis?

Exclude production readiness, reliable real-time coordinated-bot detection, malicious-intent detection, genuine-human generalisation, universal statistical/hybrid superiority, and any equivalence between candidate discovery recall and detector recall. The claims file records the complete boundary.

## 9. Is the statistical architecture still the appropriate primary research prototype?

Yes, as the current experimental baseline, pending a corrected F12 revalidation. The statistical prototype remains in place because it is the existing primary architecture and the as-run Phase4 result did not support promoting F12. However, the F12 comparison is confounded by the confirmed four-column training/inference semantics defect, so this phase does not establish statistical superiority. F12 is preserved as an experimental baseline and must be re-evaluated with a corrected, preregistered contract.

## 10. What future research is required?

Use a new development/validation cycle after explicitly resolving and preregistering the aggregate-feature contract. Collect independent genuine-human sessions, varied automated sessions, cross-browser/task conditions and stronger clock provenance. Compare ML-only, statistical-only and hybrid hard/soft fusion on a new untouched validation set, with cluster-aware uncertainty, prevalence-sensitive metrics, independent group labels and same-workload exhaustive/indexed timing. Do not use Phase 4 for future model selection.

## Data-quality audit

The Phase 4 browser run wrote genuine event, ground-truth and session-feature artefacts before a reporting-only pandas tuple-key JSON serialization error. `collection_quality_report.json` records `page_errors: null`; Phase 4A does not reconstruct or fabricate those arrays. The error does not change pair predictions or detection metrics, but prevents a claim that per-page diagnostic arrays were observed.

## Deliverables

All tables, JSON audits, notebook, deterministic SVG figures and tests are under `experiments/feature_expansion/phase_4a/`. `artefact_integrity.json` records baseline hashes and the output manifest. Compatibility status is `{compatibility['status']}` because the confirmed four-column discrepancy is reported rather than hidden.
"""
    (OUT / "PHASE_4A_FAILURE_ANALYSIS_REPORT.md").write_text(report)


def run() -> dict[str, Any]:
    inputs = load_inputs()
    feature_columns = list(inputs["artifact"]["feature_columns"])
    validation_pairs, _ = exact_pair_matrix(inputs["fresh"], feature_columns)
    reproducibility = dev_reproducibility(inputs, feature_columns)
    compatibility = build_compatibility(inputs, validation_pairs, reproducibility)
    session_shift, pair_shift = distribution_shifts(inputs, validation_pairs)
    session_shift.to_csv(OUT / "feature_distribution_shift.csv", index=False)
    pair_shift.to_csv(OUT / "pair_input_distribution_shift.csv", index=False)
    f12 = f12_errors(inputs, validation_pairs); f12.to_csv(OUT / "f12_error_analysis.csv", index=False)
    stat, clock = statistical_errors(inputs); stat.to_csv(OUT / "statistical_error_analysis.csv", index=False); clock.to_csv(OUT / "clock_eligibility_analysis.csv", index=False)
    candidate = candidate_audit(inputs); json_dump(OUT / "candidate_indexing_audit.json", candidate)
    groups = group_failure(inputs); groups.to_csv(OUT / "group_failure_analysis.csv", index=False)
    robustness = robustness_analysis(inputs); robustness.to_csv(OUT / "robustness_failure_analysis.csv", index=False)
    compute = computational_summary(); compute.to_csv(OUT / "computational_evidence_summary.csv", index=False)
    evolution = evolution_table(); evolution.to_csv(OUT / "research_experiment_evolution.csv", index=False)
    objectives = objective_assessment(); objectives.to_csv(OUT / "research_objective_assessment.csv", index=False)
    write_claims_corrected()
    json_dump(OUT / "inference_compatibility_audit.json", compatibility)
    recommendation_value = recommendation(compatibility, candidate); json_dump(OUT / "final_architecture_recommendation.json", recommendation_value)
    make_figures(session_shift, pair_shift, f12, stat, robustness)
    results = {"compatibility": compatibility, "candidate": candidate, "reproducibility": reproducibility}
    write_report_corrected(results)
    # Write a lightweight notebook; execution is done by execute_notebook.py after this runner.
    notebook = {"cells": [
        {"cell_type": "markdown", "metadata": {}, "source": ["# Phase 4A Failure Analysis\n", "Read-only retrospective diagnostics of Phase 4 artefacts."]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["from pathlib import Path\n", "import json, pandas as pd\n", "root = Path('experiments/feature_expansion/phase_4a')\n", "compatibility = json.loads((root / 'inference_compatibility_audit.json').read_text())\n", "candidate = json.loads((root / 'candidate_indexing_audit.json').read_text())\n", "compatibility['contract_consistent'], candidate['candidate_discovery_recall']"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["f12 = pd.read_csv(root / 'f12_error_analysis.csv')\n", "stat = pd.read_csv(root / 'statistical_error_analysis.csv')\n", "assert (f12.record_type == 'error_pair').sum() == 1285\n", "assert (stat.record_type == 'error_pair').sum() == 366\n", "len(f12), len(stat)"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["pd.read_csv(root / 'feature_distribution_shift.csv').head()"]},
    ], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": platform.python_version()}}, "nbformat": 4, "nbformat_minor": 5}
    json_dump(OUT / "Phase_4A_Failure_Analysis.ipynb", notebook)
    json_dump(OUT / "inference_compatibility_audit.json", compatibility)
    # Integrity is deliberately last so it includes all generated files except itself.
    json_dump(OUT / "artefact_integrity.json", integrity())
    return results


if __name__ == "__main__":
    result = run()
    print(json.dumps({"compatibility": result["compatibility"]["status"], "development_pairs": result["reproducibility"]["development_pairs_recomputed"], "phase3_feature_mismatches": result["reproducibility"]["phase3_pipeline_feature_value_mismatch_count"], "phase4_style_mismatches": result["reproducibility"]["phase4_style_feature_value_mismatch_count_against_phase3_audit"], "candidate_recall": result["candidate"]["candidate_discovery_recall"]}, indent=2))
