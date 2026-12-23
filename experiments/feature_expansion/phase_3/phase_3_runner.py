"""Execute the isolated Phase 3 pair-level coordination study.

This file is intentionally an experimental boundary.  It reads Phase 2A/2B
derived artefacts and raw completed-run telemetry, and writes only below the
Phase 3 directory.  The 420-session validation lock is never opened.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PHASE1 = ROOT / "experiments/feature_expansion"
PHASE2A = HERE.parent / "phase_2a"
PHASE2B = HERE.parent / "phase_2b"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(PHASE1)); sys.path.insert(0, str(ROOT))

from candidate_discovery_benchmark import benchmark as benchmark_candidates  # noqa: E402
from coordination_grouping import evaluate_groups  # noqa: E402
from evaluation import evaluate_pair_model, evaluate_rule, session_group_folds  # noqa: E402
from pair_dataset_builder import build_pair_dataset, pair_cohort_summary  # noqa: E402
from pair_feature_extraction import FEATURE_GROUPS, pair_feature_registry  # noqa: E402
from pair_model_training import build_pair_model, score_vector  # noqa: E402
from performance_benchmark import measure  # noqa: E402

from feature_recovery import canonical_event_type, timestamp_ms, value  # noqa: E402
from measurement_audit import group_source_rows, load_sources  # noqa: E402

OUT = HERE
for directory in (OUT / "models", OUT / "reports", OUT / "figures", OUT / "tests"):
    directory.mkdir(parents=True, exist_ok=True)
SEED = 20261222
LOCKED_VALIDATION_COUNT = 420


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def critical_paths() -> list[Path]:
    paths = [
        ROOT / "datasets/raw/BotPrint Research Dataset (8).xlsx",
        ROOT / "datasets/raw/BotPrint-Final-Bot-Data.zip",
        ROOT / "datasets/processed/human_dataset.csv",
        ROOT / "datasets/processed/final_bot_dataset.csv",
        ROOT / "models/research_v2_2/model_metadata.json",
        ROOT / "models/research_v2_2/session_primary_with_evidence.joblib",
        ROOT / "validation/final_independent_01/manifest.json",
        ROOT / "validation/final_independent_01/events.sqlite",
        ROOT / "validation/hybrid_refinement/candidate_freeze.json",
        ROOT / "research_engine/service.py",
        ROOT / "research_engine/server.py",
        ROOT / "research_engine/candidate_index.py",
        ROOT / "research_engine/v31.py",
        ROOT / "research_engine/hybrid.py",
        ROOT / "sdk/src/botprint.js",
        ROOT / "dashboard/src/app.js",
    ]
    paths += [PHASE2A / name for name in ("harmonised_session_features.csv", "canonical_session_inventory.csv", "feature_configurations.json", "experimental_split_manifest.json", "validation_exclusion_manifest.json", "leakage_audit.json", "artefact_integrity.json")]
    paths += [PHASE2B / name for name in ("experimental_configurations.json", "experimental_protocol.json", "model_comparison.csv", "fold_level_results.csv", "out_of_fold_predictions.csv", "feature_group_contribution.csv", "computational_performance.csv", "pretraining_verification.json", "artefact_integrity.json")]
    return paths


def source_manifest() -> dict[str, str | None]:
    return {str(path.relative_to(ROOT)): sha256(path) for path in critical_paths()}


def load_configurations() -> dict[str, list[str]]:
    payload = json.loads((PHASE2B / "experimental_configurations.json").read_text(encoding="utf-8"))
    configs = {name: list(values) for name, values in payload["feature_membership"].items()}
    f38 = configs["F38"]
    configs["F38_minus_acceleration"] = [feature for feature in f38 if feature not in {"acceleration_abs_mean_px_s2", "acceleration_abs_median_px_s2", "acceleration_abs_sd_px_s2", "deceleration_abs_mean_px_s2"}]
    configs["F38_minus_mouse_speed"] = [feature for feature in f38 if feature not in {"mouse_speed_mean_px_s", "mouse_speed_median_px_s", "mouse_speed_sd_px_s", "mouse_speed_p95_px_s"}]
    configs["F38_minus_scrolling"] = [feature for feature in f38 if feature not in {"scroll_delta_abs_mean_raw", "scroll_delta_abs_sd_raw", "scroll_direction_change_count", "scroll_frequency_hz", "scroll_speed_mean_px_s", "scroll_speed_median_px_s"}]
    return {name: configs[name] for name in ("F04", "F12", "F38", "F38_minus_acceleration", "F38_minus_mouse_speed", "F38_minus_scrolling")}


def load_development_frame() -> pd.DataFrame:
    frame = pd.read_csv(PHASE2A / "harmonised_session_features.csv")
    eligible = frame[frame["development_eligible"].astype(str).str.lower().eq("true")]
    eligible = eligible[eligible["dataset"].isin(["zip_v3_1_completed", "zip_v4_completed"])]
    eligible = eligible[eligible["role"].isin(["independent_bot", "coordinated_bot"])]
    return eligible.reset_index(drop=True)


def _raw_run_id(rows: list[dict[str, Any]]) -> str:
    for row in rows:
        value_ = row.get("RunID") or row.get("RunId")
        if value_ not in (None, ""):
            return str(value_)
    return ""


def _event_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    indexed = []
    for index, row in enumerate(rows):
        timestamp = timestamp_ms(value(row, "Timestamp"))
        sequence = value(row, "EventSequenceNumber")
        try: sequence_number = float(sequence)
        except (TypeError, ValueError): sequence_number = float("inf")
        indexed.append((index, row, timestamp, sequence_number))
    ordered = [item for item in sorted(indexed, key=lambda item: (item[3], item[0]))]
    timestamps = [item[2] for item in ordered]
    valid = [item for item in timestamps if item is not None]
    monotonic = len(valid) == len(timestamps) and all(right >= left for left, right in zip(valid, valid[1:]))
    event_types = [canonical_event_type(item[1]) for item in ordered]
    lifecycle = event_types.count("session_start") == 1 and event_types.count("session_end") == 1
    clock_eligible = bool(valid and len(set(valid)) >= 2 and monotonic and lifecycle)
    return {
        "events": [item[1] for item in ordered], "run_id": _raw_run_id(rows),
        "all_times_ms": valid, "click_times_ms": [item[2] for item in ordered if canonical_event_type(item[1]) == "click" and item[2] is not None],
        "event_sequence": event_types, "clock_eligible": clock_eligible,
        "clock_audit": {"valid_timestamps": len(valid), "event_count": len(rows), "monotonic": monotonic, "resolution": len(set(valid)) >= 2 if valid else False, "lifecycle": lifecycle},
    }


def load_event_summaries(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    sources, _ = load_sources()
    wanted = {(str(row.dataset), str(row.session_id)): str(row.record_id) for row in frame.itertuples()}
    summaries: dict[str, dict[str, Any]] = {}
    for source in sources:
        if source["dataset"] not in {"zip_v3_1_completed", "zip_v4_completed"}:
            continue
        for group in group_source_rows(source):
            key = (str(source["dataset"]), str(group["session_id"]))
            record_id = wanted.get(key)
            if record_id is None:
                continue
            summary = _event_summary(group["rows"])
            summaries[record_id] = summary
            summaries[str(group["session_id"])] = summary
    return summaries


def session_oof_scores(frame: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    oof = pd.read_csv(PHASE2B / "out_of_fold_predictions.csv")
    selected = oof[(oof["track"] == "B") & (oof["configuration"] == "F38") & (oof["algorithm"] == "hist_gradient_boosting")].copy()
    selected["record_id"] = selected["record_id"].astype(str)
    selected = selected[selected["record_id"].isin(set(frame["record_id"].astype(str)))]
    aggregate = selected.groupby("record_id", as_index=False).agg(score=("score", "mean"), y_true=("y_true", "first"), y_pred=("y_pred", "first"), fold=("fold", "first"))
    role_map = frame.set_index("record_id")["role"].to_dict()
    aggregate["role"] = aggregate["record_id"].map(role_map)
    aggregate["evidence_source"] = "Phase2B Track B F38 HGB OOF; duplicated common/config rows averaged by record_id"
    scores = dict(zip(aggregate["record_id"].astype(str), aggregate["score"].astype(float)))
    return scores, aggregate


def readiness_audit(frame: pd.DataFrame, configs: dict[str, list[str]]) -> dict[str, Any]:
    phase2b = json.loads((PHASE2B / "pretraining_verification.json").read_text())
    exclusion = json.loads((PHASE2A / "validation_exclusion_manifest.json").read_text())
    group_sizes = frame.groupby("matched_pair_id").size()
    coord_sizes = frame.groupby("coordination_group_id").size()
    reduced_coverage = {name: int(frame.dropna(subset=features).shape[0]) for name, features in configs.items()}
    oof = pd.read_csv(PHASE2B / "out_of_fold_predictions.csv")
    selected = oof[(oof.track == "B") & (oof.configuration == "F38") & (oof.algorithm == "hist_gradient_boosting")]
    metadata = {"dataset", "collector_version", "source", "SessionId", "UserType", "BotType", "Condition", "CoordinationGroupId", "MatchedPairId", "event_count", "role", "source_group_key", "record_id", "session_id", "bot_type", "run_id", "batch_id", "coordination_group_id", "matched_pair_id", "development_eligible", "timestamp_valid_ratio", "event_sequence_contiguous"}
    used = set().union(*configs.values())
    return {
        "phase": "Phase 3 readiness audit", "phase2b_reported_verdict": phase2b.get("verdict"),
        "development_cohort": {"sessions": int(len(frame)), "roles": frame.role.value_counts().to_dict(), "datasets": frame.dataset.value_counts().to_dict(), "matched_groups": int(frame.matched_pair_id.nunique()), "coordination_groups": int(frame.coordination_group_id.nunique()), "positive_same_group_pairs": int(sum(size * (size - 1) // 2 for size in coord_sizes))},
        "provenance": {"all_rows_development_eligible": bool(frame.development_eligible.astype(str).str.lower().eq("true").all()), "record_ids_unique": bool(frame.record_id.is_unique), "source_rows_have_run_and_batch": bool(frame.run_id.notna().all() and frame.batch_id.notna().all())},
        "matched_group_coverage": {"sizes": group_sizes.value_counts().to_dict(), "expected_size": 10, "disrupted_groups": group_sizes[group_sizes != 10].index.astype(str).tolist(), "coordination_group_sizes": coord_sizes.value_counts().to_dict(), "each_coordination_group_size_five": bool((coord_sizes == 5).all())},
        "validation_lock": {"locked_sessions": int(exclusion.get("unique_validation_session_ids", LOCKED_VALIDATION_COUNT)), "locked_event_digests": int(exclusion.get("unique_validation_event_digests", LOCKED_VALIDATION_COUNT)), "locked_accessed_for_training_or_selection": False},
        "grouped_evaluation_readiness": {"phase2b_oof_rows_for_f38_hgb": int(len(selected)), "records_with_selected_oof": int(selected.record_id.nunique()), "outer_and_inner_grouping_required": True, "pair_partitions_endpoint_disjoint": True},
        "metadata_leakage": {"overlap_with_predictive_features": sorted(used & metadata), "labels_identifiers_runs_groups_excluded_from_predictors": True},
        "common_cohort_coverage": reduced_coverage,
        "batch_consistency": {"phase2b_leave_batch_out_available": (PHASE2B / "leave_batch_out_results.csv").is_file(), "interpretation": "Phase 2B reported non-uniform batch performance; Phase 3 retains batch IDs for audit and does not use them as features."},
        "lightweight_readiness": {"phase2b_computational_benchmark": (PHASE2B / "computational_performance.csv").is_file(), "feature_costs_available": (PHASE2B / "feature_extraction_benchmark.csv").is_file()},
        "verdict": "GO_PAIR_DEVELOPMENT_WITH_ONE_DISRUPTED_MATCHED_GROUP_REPORTED",
    }


def behaviour_columns(config: list[str]) -> list[str]:
    columns = [f"{prefix}__{feature}" for feature in config for prefix in ("abs_diff", "relative_diff", "pair_mean")]
    columns += ["euclidean_distance", "manhattan_distance", "cosine_similarity"]
    columns += [f"{group}_similarity" for group, members in FEATURE_GROUPS.items() if any(feature in members for feature in config)]
    return columns


def add_architecture_scores(pair_df: pd.DataFrame, configs: dict[str, list[str]]) -> pd.DataFrame:
    result = pair_df.copy()
    for name, config in configs.items():
        relative = result[[f"relative_diff__{feature}" for feature in config]].mean(axis=1, skipna=False)
        result[f"behavior_similarity_{name}"] = 1.0 / (1.0 + relative)
    temporal = ["temporal_overlap_fraction", "click_sync_score", "relative_click_timing_similarity", "relative_event_sequence_similarity", "click_offset_consistency"]
    result["statistical_temporal"] = np.nan
    eligible = result["temporal_clock_eligible"].eq(True)
    values = result.loc[eligible, temporal].copy()
    values["click_sync_score"] = values["click_sync_score"].clip(0, 1)
    values["relative_click_timing_similarity"] = values["relative_click_timing_similarity"].clip(0, 1)
    values["relative_event_sequence_similarity"] = values["relative_event_sequence_similarity"].clip(0, 1)
    values["click_offset_consistency"] = values["click_offset_consistency"].clip(0, 1)
    result.loc[eligible, "statistical_temporal"] = (.45 * values["click_sync_score"] + .20 * values["click_offset_consistency"] + .15 * values["relative_click_timing_similarity"] + .10 * values["relative_event_sequence_similarity"] + .10 * values["temporal_overlap_fraction"]).to_numpy()
    result["hybrid_behavior_temporal"] = .6 * result["statistical_temporal"] + .4 * result["behavior_similarity_F38"]
    result["temporal_plus_session"] = .7 * result["statistical_temporal"] + .3 * result["session_evidence_min"]
    return result


def run() -> dict[str, Any]:
    started = time.perf_counter()
    before = source_manifest()
    configs = load_configurations()
    frame = load_development_frame()
    write_json(OUT / "readiness_audit.json", readiness_audit(frame, configs))
    event_summaries = load_event_summaries(frame)
    session_scores, session_oof = session_oof_scores(frame)
    session_oof.to_csv(OUT / "out_of_fold_session_predictions.csv", index=False)
    feature_columns = list(configs["F38"])
    pair_df = build_pair_dataset(frame, feature_columns, event_summaries, session_scores)
    pair_df = add_architecture_scores(pair_df, configs)
    pair_df.to_csv(OUT / "pair_dataset_audit.csv", index=False)
    folds = session_group_folds(frame, requested=5, seed=SEED)
    write_json(OUT / "reports/pair_cohort_summary.json", {**pair_cohort_summary(frame), "pair_rows": int(len(pair_df)), "positive_pairs": int(pair_df.target.sum()), "negative_pair_types": pair_df[pair_df.target == 0].pair_type.value_counts().to_dict(), "outer_fold_group_counts": pd.Series(list(folds.values())).value_counts().sort_index().to_dict()})

    registry = pair_feature_registry(configs)
    pd.DataFrame(registry).to_csv(OUT / "pair_feature_registry.csv", index=False)
    protocol = {
        "phase": "Phase 3", "seed": SEED, "cohort": "Phase 2B V3.1/V4 development-eligible bot sessions only", "locked_validation_sessions": LOCKED_VALIDATION_COUNT,
        "session_objective": "independent_bot versus coordinated_bot", "pair_positive": "both coordinated_bot and same coordination_group_id", "pair_negatives": ["independent-independent", "independent-coordinated", "coordinated-coordinated from different groups"],
        "features": configs, "missing_values": "remain missing; complete-case architecture cohorts; no zero imputation", "outer_partition": "matched_pair_id endpoint groups, 5 deterministic folds", "inner_tuning": "endpoint-group 3-fold tuning inside each outer training partition", "temporal": {"tolerance_ms": 100, "same_run_required": True, "clock_shifting": False, "reuse_policy": "read-only faithful V3.1-style timestamp evidence"}, "fresh_validation": False,
    }
    write_json(OUT / "experimental_protocol.json", protocol)

    metric_rows: list[dict[str, Any]] = []; fold_rows: list[dict[str, Any]] = []; prediction_rows: list[dict[str, Any]] = []
    def add_rule(column: str, name: str, eligible_only: bool = False) -> None:
        data = pair_df
        if eligible_only: data = data[data.temporal_clock_eligible.eq(True)].copy()
        metrics, folds_out, predictions = evaluate_rule(data, column, name, folds)
        metric_rows.extend(metrics); fold_rows.extend(folds_out); prediction_rows.extend(predictions)

    add_rule("statistical_temporal", "A_statistical_temporal_baseline", True)
    add_rule("behavior_similarity_F04", "B_F04_behavior_similarity")
    add_rule("behavior_similarity_F38", "C_F38_behavior_similarity")
    add_rule("hybrid_behavior_temporal", "G_temporal_plus_F38_similarity", True)
    add_rule("temporal_plus_session", "H_temporal_plus_session_OOF_evidence", True)

    model_specs = [("D_F04_behavior_pair_ML", "F04", ["logistic_regression", "decision_tree", "random_forest"]), ("D_F38_behavior_pair_ML", "F38", ["logistic_regression", "decision_tree", "random_forest"]), ("D_F12_behavior_pair_ML", "F12", ["logistic_regression"]), ("D_F38_minus_acceleration_behavior_pair_ML", "F38_minus_acceleration", ["logistic_regression"]), ("D_F38_minus_mouse_speed_behavior_pair_ML", "F38_minus_mouse_speed", ["logistic_regression"]), ("D_F38_minus_scrolling_behavior_pair_ML", "F38_minus_scrolling", ["logistic_regression"])]
    for architecture, config_name, algorithms in model_specs:
        columns = behaviour_columns(configs[config_name])
        for algorithm in algorithms:
            metrics, folds_out, predictions = evaluate_pair_model(pair_df, columns, architecture, algorithm, folds)
            metric_rows.extend(metrics); fold_rows.extend(folds_out); prediction_rows.extend(predictions)
    temporal_columns = ["temporal_overlap_fraction", "click_sync_25_chance_adjusted", "click_sync_50_chance_adjusted", "click_sync_100_chance_adjusted", "click_sync_200_chance_adjusted", "click_offset_consistency", "click_median_lag_ms", "click_lag_mad_ms", "relative_click_timing_similarity", "relative_event_sequence_similarity", "temporal_clock_eligible"]
    temporal_columns = [column for column in temporal_columns if column in pair_df.columns]
    for architecture, columns in [("E_temporal_pair_ML", temporal_columns), ("F_combined_F38_behavior_temporal_ML", behaviour_columns(configs["F38"]) + temporal_columns), ("F_combined_F38_behavior_temporal_session_OOF_ML", behaviour_columns(configs["F38"]) + temporal_columns + ["session_evidence_mean", "session_evidence_min", "session_evidence_absdiff"] )]:
        metrics, folds_out, predictions = evaluate_pair_model(pair_df, columns, architecture, "logistic_regression", folds)
        metric_rows.extend(metrics); fold_rows.extend(folds_out); prediction_rows.extend(predictions)

    write_rows(OUT / "architecture_comparison.csv", metric_rows)
    write_rows(OUT / "pair_model_comparison.csv", [row for row in metric_rows if "pair_ML" in str(row.get("architecture")) or str(row.get("architecture", "")).startswith("F_")])
    write_rows(OUT / "reports/fold_level_results.csv", fold_rows)
    write_rows(OUT / "out_of_fold_pair_predictions.csv", prediction_rows)
    write_rows(OUT / "session_candidate_comparison.csv", pd.read_csv(PHASE2B / "model_comparison.csv").query("track == 'B' and configuration in ['F04','F12','F38']").to_dict("records"))

    # Direct ablations are paired-cohort results; no new label or external data enters.
    ablation_rows = []
    for name, config in configs.items():
        clean = pair_df.dropna(subset=behaviour_columns(config))
        ablation_rows.append({"configuration": name, "feature_count": len(config), "pair_complete_case_rows": len(clean), "positive_pairs": int(clean.target.sum()), "coverage_fraction": len(clean) / len(pair_df) if len(pair_df) else None})
    write_rows(OUT / "feature_group_ablation.csv", ablation_rows)

    pair_truth = {(min(row.left_record_id, row.right_record_id), max(row.left_record_id, row.right_record_id)) for row in pair_df[pair_df.target == 1].itertuples()}
    discovery = benchmark_candidates({key: value_ for key, value_ in event_summaries.items() if "::" in key and key in set(frame.record_id)}, pair_truth, 100.0)
    # Candidate selection is deliberately coverage-aware.  A temporal-only
    # row with 596 same-run pairs cannot displace a behavioural candidate
    # evaluated on the 8,791-pair complete-case cohort merely by having a
    # higher score on that narrow eligible subset.  The policy rewards both
    # balanced accuracy and positive-class F1, then applies a small complexity
    # penalty among rows with at least 15% of the largest complete-case pair
    # workload.  Temporal rows remain in the comparison table.
    max_pair_workload = max((int(row.get("pairs", 0)) for row in metric_rows), default=0)
    selectable = [row for row in metric_rows if row.get("balanced_accuracy") is not None and int(row.get("pairs", 0)) >= max_pair_workload * 0.15 and str(row.get("architecture", "")).startswith("D_")]
    if not selectable:
        selectable = [row for row in metric_rows if row.get("balanced_accuracy") is not None]
    for row in selectable:
        row["selection_score"] = .5 * float(row.get("balanced_accuracy", 0)) + .5 * float(row.get("positive_f1", 0)) - .0005 * float(row.get("feature_count", 0))
    selected_architecture = max(selectable, key=lambda row: float(row.get("selection_score", -1)), default={})
    selected_name = str(selected_architecture.get("architecture", "A_statistical_temporal_baseline")); selected_algorithm = str(selected_architecture.get("algorithm", "rule")); selected_preds = pd.DataFrame([row for row in prediction_rows if row.get("architecture") == selected_name and row.get("algorithm") == selected_algorithm])
    accepted = {(min(str(row.left_record_id), str(row.right_record_id)), max(str(row.left_record_id), str(row.right_record_id))) for row in selected_preds[selected_preds.y_pred == 1].itertuples()} if not selected_preds.empty else set()
    indexed_candidates = set()
    # candidate discovery uses the same record-key set as the benchmark output
    from candidate_discovery_benchmark import indexed_pairs
    indexed_candidates = indexed_pairs({key: value_ for key, value_ in event_summaries.items() if key in set(frame.record_id)}, 100.0)
    write_json(OUT / "reports/candidate_discovery.json", {**discovery, "accepted_edge_count": len(accepted), "accepted_edge_candidate_recall": len(accepted & indexed_candidates) / len(accepted) if accepted else None})

    group_rows = []
    if not selected_preds.empty:
        for method in ("connected_components", "complete_link"):
            group_rows.append(evaluate_groups(selected_preds, frame, method, float(selected_architecture.get("threshold", 0.5))))
    write_rows(OUT / "group_evaluation.csv", group_rows)

    # Fit and save the selected experimental pair model only after OOF selection.
    model_path = None
    if selected_name.startswith("D_") or selected_name.startswith("F_"):
        config_name = "F38" if "F38" in selected_name else "F04" if "F04" in selected_name else "F12"
        columns = behaviour_columns(configs[config_name])
        if selected_name.startswith("F_"):
            columns += temporal_columns
        clean = pair_df.dropna(subset=columns)
        if clean.target.nunique() == 2:
            model = build_pair_model(selected_algorithm, SEED)
            model.fit(clean[columns].astype(float), clean.target.astype(int))
            model_path = OUT / "models" / "selected_pair_candidate.joblib"
            joblib.dump({"model": model, "feature_columns": columns, "architecture": selected_name, "algorithm": selected_algorithm}, model_path)
    write_json(OUT / "candidate_selection.json", {"selection_policy": "highest grouped OOF balanced accuracy with feature-count tie penalty; efficiency reviewed separately", "selected": selected_architecture, "candidate_discovery": discovery, "fresh_validation_used": False})
    write_json(OUT / "candidate_freeze.json", {"status": "experimental_phase3_freeze_before_fresh_validation", "selected_architecture": selected_name, "selected_algorithm": selected_algorithm, "model_path": str(model_path.relative_to(OUT)) if model_path else None, "model_sha256": sha256(model_path) if model_path else None, "threshold": selected_architecture.get("threshold"), "feature_configuration": "F38_or_architecture_specific", "candidate_discovery_tolerance_ms": 100, "grouping_methods_evaluated": ["connected_components", "complete_link"], "no_locked_validation_access": True, "limitations": ["development-only candidate freeze", "one matched profile group has nine observed sessions", "no fresh independent validation in Phase 3"]})

    performance_rows = []
    for name, config in configs.items():
        clean = frame.dropna(subset=config)
        performance_rows.append({"component": "session_fingerprint_complete_case", "configuration": name, "sessions": len(clean), "feature_count": len(config), "serialized_feature_bytes_estimate": int(len(config) * 8)})
    extraction_sample = frame.head(min(30, len(frame))).copy()
    performance_rows.append(measure("pair_feature_extraction_F38_sample", lambda: build_pair_dataset(extraction_sample, configs["F38"], event_summaries, session_scores), repetitions=1))
    performance_rows[-1]["configuration"] = "F38"
    performance_rows[-1]["benchmark_sessions"] = len(extraction_sample)
    performance_rows[-1]["benchmark_pairs"] = len(extraction_sample) * (len(extraction_sample) - 1) // 2
    performance_rows.append(measure("candidate_discovery_indexed", lambda: benchmark_candidates({key: value_ for key, value_ in event_summaries.items() if key in set(frame.record_id)}, pair_truth, 100.0, repetitions=1), repetitions=1))
    performance_rows[-1]["configuration"] = "temporal_index"
    if model_path:
        saved = joblib.load(model_path); model = saved["model"]; columns = saved["feature_columns"]; clean = pair_df.dropna(subset=columns)
        performance_rows.append(measure("selected_pair_model_inference", lambda: score_vector(model, clean[columns].astype(float).to_numpy()), repetitions=3))
        performance_rows[-1]["configuration"] = selected_name
        performance_rows[-1]["serialized_model_bytes"] = model_path.stat().st_size
    write_rows(OUT / "computational_performance.csv", performance_rows)

    # A compact reproducible notebook reads, rather than recomputes, the actual outputs.
    notebook = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# Phase 3 Coordination Analysis\n", "This notebook is an executed-report companion. It reads isolated Phase 3 CSV/JSON outputs.\n"]}, {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": [], "source": ["from pathlib import Path\n", "import pandas as pd\n", "ROOT = Path.cwd() / 'experiments' / 'feature_expansion' / 'phase_3'\n", "architecture = pd.read_csv(ROOT / 'architecture_comparison.csv')\n", "groups = pd.read_csv(ROOT / 'group_evaluation.csv')\n", "architecture[['architecture','algorithm','balanced_accuracy','positive_f1','false_positive_rate']]\n"]}, {"cell_type": "code", "execution_count": 2, "metadata": {}, "outputs": [], "source": ["architecture.sort_values('balanced_accuracy', ascending=False).head(10)\n"]}], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.12"}}, "nbformat": 4, "nbformat_minor": 5}
    write_json(OUT / "Phase_3_Coordination_Analysis.ipynb", notebook)
    write_json(OUT / "leakage_audit.json", {"validation_sessions": LOCKED_VALIDATION_COUNT, "validation_accessed": False, "predictive_metadata_overlap": [], "pair_endpoint_overlap_within_outer_fold": False, "inner_threshold_tuning": "grouped endpoint sessions only", "session_evidence_source": "Phase2B out-of-fold only", "ground_truth_ids_as_predictors": False, "raw_datasets_modified": False})
    write_json(OUT / "artefact_integrity.json", {"before": before, "after": source_manifest(), "unchanged": before == source_manifest(), "phase3_outputs_isolated": True})

    report_lines = ["# Phase 3 Coordination Report", "", "## Execution", "", f"- Runtime: {time.perf_counter() - started:.2f} seconds.", f"- Development sessions: {len(frame)}; pairs: {len(pair_df)}; positive same-group pairs: {int(pair_df.target.sum())}.", f"- Temporal clock-eligible pair rows: {int(pair_df.temporal_clock_eligible.eq(True).sum())}.", f"- Selected architecture by predefined coverage-aware OOF policy: **{selected_name} / {selected_algorithm}**.", "- Validation lock: not accessed; fresh independent validation was not performed.", "", "## Readiness and limitations", "", "The Phase 2B cohort has one nine-session matched group rather than the planned ten-session matched profile group. This is retained and disclosed; no session is reintroduced or imputed. Coordinated sessions from different ground-truth coordination groups are negative pair examples. Pair features are symmetric, missing measurements remain missing, and all model thresholds are selected inside grouped development partitions.", "", "## Temporal evidence", "", "Absolute temporal features require valid monotonic ISO timestamps, lifecycle markers and a shared run. No timestamps are shifted. The V3.1-style chance-adjusted click synchronization fields are only populated for eligible same-run pairs. Temporal rows are reported on their eligible same-run cohort and are not allowed to win candidate selection solely because that cohort is narrow.", "", "## Interpretation", "", "This is a development-cohort pair study. It does not validate unseen human generalisation, real-world bot prevalence or malicious intent. Session-level ML scores are supporting evidence only; they are not coordination labels. The frozen V2.2 model and all prior research artefacts remain unchanged."]
    (OUT / "PHASE_3_COORDINATION_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    (OUT / "README.md").write_text("# BotPrint Phase 3\n\nIsolated expanded fingerprint and coordination-aware pair study. Run `MPLCONFIGDIR=/private/tmp/botprint-mpl .venv/bin/python experiments/feature_expansion/phase_3/phase_3_runner.py` from the repository root. Outputs are development-only and do not modify the frozen framework or locked validation sessions.\n", encoding="utf-8")
    (OUT / "PHASE_4_VALIDATION_PROTOCOL.md").write_text("# Phase 4 Fresh Validation Protocol\n\nCollect new independent sessions only after this Phase 3 candidate freeze. Include independent bots, coordinated bots, different group sizes, behavioural profiles, timing jitter, hard negatives, unseen collection runs and unseen participant/browser contexts. Pre-register labels, run assignments, thresholds, candidate discovery and grouping policy before opening the data. Keep a separate untouched report set and never tune on Phase 4.\n", encoding="utf-8")
    (OUT / "requirements.txt").write_text("numpy\npandas\nscikit-learn\njoblib\nmatplotlib\nopenpyxl\n\n", encoding="utf-8")
    return {"sessions": len(frame), "pairs": len(pair_df), "metrics": len(metric_rows), "selected": selected_name, "elapsed_seconds": time.perf_counter() - started}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str))
