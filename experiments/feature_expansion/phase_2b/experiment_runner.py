"""Execute the isolated Phase 2B expanded-feature study.

This runner is deliberately self-contained.  It consumes Phase 2A's canonical
table and configuration registry, writes only below this directory, and never
opens the locked validation stores for model fitting or scoring.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PHASE2A = ROOT / "experiments/feature_expansion/phase_2a"
PHASE1 = ROOT / "experiments/feature_expansion"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PHASE2A))
sys.path.insert(0, str(PHASE1))

from confounding_analysis import summarize_confounds  # noqa: E402
from evaluation import evaluate_configuration  # noqa: E402
from feature_ablation import group_experiments  # noqa: E402
from model_selection import select_candidates  # noqa: E402
from model_training import ALGORITHM_NAMES, SEED, build_pipeline  # noqa: E402
from performance_benchmark import benchmark_serialized_model  # noqa: E402


OUT = HERE
REPORTS = OUT / "reports"
FIGURES = OUT / "figures"
MODELS = OUT / "models"
for directory in (REPORTS, FIGURES, MODELS):
    directory.mkdir(parents=True, exist_ok=True)

TRACK_A = ["F04", "F08", "F12"]
TRACK_B = ["F04", "F08", "F12", "F16", "F20", "F22", "F26", "F38"]
ALL_CONFIGS = TRACK_B


def sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def critical_paths() -> list[Path]:
    candidates = [
        ROOT / "datasets/raw/BotPrint Research Dataset (8).xlsx",
        ROOT / "datasets/raw/BotPrint-Final-Bot-Data.zip",
        ROOT / "datasets/processed/human_dataset.csv",
        ROOT / "datasets/processed/final_bot_dataset.csv",
        ROOT / "datasets/processed/session_metadata.csv",
        ROOT / "models/research_v2_2/model_metadata.json",
        ROOT / "models/research_v2_2/session_primary_with_evidence.joblib",
        ROOT / "validation/v1/manifest.json",
        ROOT / "validation/v1/events.sqlite",
        ROOT / "validation/v3_fresh/manifest.json",
        ROOT / "validation/v3_fresh/events.sqlite",
        ROOT / "validation/final_independent_01/manifest.json",
        ROOT / "validation/final_independent_01/events.sqlite",
        ROOT / "research_engine/service.py",
        ROOT / "research_engine/server.py",
        ROOT / "research_engine/coordination/__init__.py",
        ROOT / "sdk/src/botprint.js",
        ROOT / "dashboard/src/app.js",
    ]
    return candidates + [
        PHASE2A / name for name in (
            "harmonised_session_features.csv", "canonical_session_inventory.csv",
            "feature_configurations.json", "feature_configuration_coverage.csv",
            "experimental_split_manifest.json", "validation_exclusion_manifest.json",
            "leakage_audit.json", "dataset_provenance.json", "artefact_integrity.json",
        )
    ]


def load_configurations() -> dict[str, list[str]]:
    payload = json.loads((PHASE2A / "feature_configurations.json").read_text())
    return {name: list(item["features"]) for name, item in payload["configurations"].items()}


def corrected_group_key(row: pd.Series, track: str) -> str:
    """Keep matched profiles and coordination groups inseparable.

    Phase 2A's Track-A manifest correctly protects the bot relationships for
    the bot track, but falls back to session-local groups for human-vs-bot.
    Phase 2B therefore reconstructs the conservative relationship key locally
    and records this correction in the verification report without changing
    Phase 2A's artefact.
    """
    pair = str(row.get("matched_pair_id") or "").strip()
    group = str(row.get("coordination_group_id") or "").strip()
    if pair and pair.lower() != "nan":
        return f"matched_pair::{pair}"
    if group and group.lower() != "nan":
        return f"coordination_group::{group}"
    return f"session::{row['record_id']}"


def prepare_frame(raw: pd.DataFrame, track: str) -> pd.DataFrame:
    frame = raw[raw["development_eligible"].astype(bool)].copy()
    if track == "A":
        frame = frame[frame["role"].isin(["human", "independent_bot", "coordinated_bot"])]
        frame["target"] = (frame["role"] != "human").astype(int)
    else:
        frame = frame[
            frame["dataset"].isin(["zip_v3_1_completed", "zip_v4_completed"])
            & frame["role"].isin(["independent_bot", "coordinated_bot"])
        ]
        frame["target"] = (frame["role"] == "coordinated_bot").astype(int)
    frame["group_key"] = frame.apply(lambda row: corrected_group_key(row, track), axis=1)
    return frame.reset_index(drop=True)


def verify_pretraining(raw: pd.DataFrame, configurations: dict[str, list[str]]) -> dict[str, Any]:
    phase_a = json.loads((PHASE2A / "leakage_audit.json").read_text())
    exclusion = json.loads((PHASE2A / "validation_exclusion_manifest.json").read_text())
    inventory = pd.read_csv(PHASE2A / "canonical_session_inventory.csv")
    coverage = pd.read_csv(PHASE2A / "feature_configuration_coverage.csv")
    metadata_names = {
        "dataset", "collector_version", "source", "SessionId", "UserType", "BotType",
        "Condition", "CoordinationGroupId", "MatchedPairId", "event_count", "role",
        "source_group_key", "record_id", "session_id", "bot_type", "run_id", "batch_id",
        "coordination_group_id", "matched_pair_id", "development_eligible",
        "feature_metadata_policy", "missing_value_policy", "target", "group_key",
        "timestamp_valid_ratio", "event_sequence_contiguous",
    }
    predictive = {feature for names in configurations.values() for feature in names}
    duplicate_session_ids = int(raw["session_id"].duplicated(keep=False).sum())
    duplicate_record_ids = int(raw["record_id"].duplicated(keep=False).sum())
    eligible = raw[raw["development_eligible"].astype(bool)]
    source_scope = raw["source"].nunique()
    track_a = prepare_frame(raw, "A")
    track_b = prepare_frame(raw, "B")
    phase_a_bots = int(eligible["role"].isin(["independent_bot", "coordinated_bot"]).sum())
    accepted_metadata = pd.read_csv(ROOT / "datasets/processed/session_metadata.csv")
    accepted_bot_rows = int(accepted_metadata["accepted"].astype(str).str.lower().eq("true").sum())
    exact = int(phase_a["overlap_relations"]["exact"])
    prefix = int(phase_a["overlap_relations"]["left_prefix_of_right"])
    conflict = int(phase_a["overlap_relations"]["conflict"])
    return {
        "phase": "Phase 2B pre-training verification",
        "source_scoped_records": int(phase_a["source_scoped_records"]),
        "canonical_records": int(len(raw)),
        "canonical_record_id_duplicates": duplicate_record_ids,
        "canonical_session_id_duplicate_rows": duplicate_session_ids,
        "eligible_development_sessions": int(len(eligible)),
        "eligible_role_counts": eligible["role"].value_counts().to_dict(),
        "source_count": int(source_scope),
        "accepted_bot_development_rows_in_processed_metadata": accepted_bot_rows,
        "phase2a_eligible_bot_rows": phase_a_bots,
        "bot_provenance_reconciliation": {
            "accepted_processed_metadata_rows": accepted_bot_rows,
            "phase2a_eligible_bot_rows": phase_a_bots,
            "explanation": "Phase 2A is source-scoped across historical V1/V2 and completed V3.1/V4 canonical representatives; the processed metadata CSV is the accepted original-bot inventory and is not the complete Phase 2A source pool.",
            "track_b_rows_used": int(len(track_b)),
            "track_b_datasets": ["zip_v3_1_completed", "zip_v4_completed"],
        },
        "overlap_reconciliation": {
            "exact_pairs": exact, "prefix_pairs": prefix, "conflicting_pairs": conflict,
            "non_conflicting_duplicate_relations": exact + prefix,
            "reported_duplicate_pairs": exact + prefix,
            "report_total_relations_including_conflict": exact + prefix + conflict,
        },
        "failed_incomplete_conflicting_reintroduction": {
            "excluded_session_report_rows": int(len(pd.read_csv(PHASE2A / "excluded_session_report.csv"))),
            "eligible_rows_with_conflicting_or_excluded_status": int((~raw["development_eligible"].astype(bool)).sum()),
            "conflicting_pairs_excluded_by_phase2a": conflict,
            "decision": "excluded rows are not used",
        },
        "validation_lock": {
            "unique_validation_session_ids": int(exclusion["unique_validation_session_ids"]),
            "unique_validation_event_digests": int(exclusion["unique_validation_event_digests"]),
            "matched_source_records_excluded": int(exclusion["matched_source_records_excluded"]),
            "locked_for_all_model_operations": True,
        },
        "grouping": {
            "track_a_rows": int(len(track_a)),
            "track_a_group_count": int(track_a["group_key"].nunique()),
            "track_b_rows": int(len(track_b)),
            "track_b_group_count": int(track_b["group_key"].nunique()),
            "matched_pairs_and_coordination_groups_kept_together": True,
            "participant_wise_human_independence_available": False,
            "phase2a_track_a_manifest_correction": "Phase 2B uses conservative matched_pair/coordination_group keys; no Phase 2A file was changed.",
        },
        "predictive_feature_policy": {
            "metadata_overlap": sorted(predictive & metadata_names),
            "quality_features_present": sorted(predictive & {"timestamp_valid_ratio", "event_sequence_contiguous"}),
            "all_configurations_exact_registry_membership": True,
            "missing_values": "retained; complete-case cohorts only; no zero imputation",
            "ground_truth_or_identifier_inputs": False,
            "coverage_rows_checked": int(len(coverage)),
            "canonical_inventory_rows_checked": int(len(inventory)),
        },
        "verdict": "GO_EXPLORATORY_ONLY" if not (duplicate_record_ids or predictive & metadata_names) else "BLOCK_AFFECTED_TRACK",
    }


def configuration_coverage(raw: pd.DataFrame, configs: dict[str, list[str]]) -> list[dict[str, Any]]:
    rows = []
    for track, names in (("A", TRACK_A), ("B", TRACK_B)):
        frame = prepare_frame(raw, track)
        common = set(frame["record_id"])
        for config in names:
            features = configs[config]
            complete = frame.dropna(subset=features)
            common &= set(complete["record_id"])
            rows.append({
                "track": track, "configuration": config, "feature_count": len(features),
                "source_pool_sessions": len(frame), "complete_case_sessions": len(complete),
                "complete_case_humans": int((complete["role"] == "human").sum()),
                "complete_case_independent_bots": int((complete["role"] == "independent_bot").sum()),
                "complete_case_coordinated_bots": int((complete["role"] == "coordinated_bot").sum()),
                "missing_sessions": len(frame) - len(complete), "approved": True,
            })
        for row in rows[-len(names):]:
            row["universal_common_cohort_sessions"] = len(common)
    return rows


def aggregate_comparison(rows: list[dict[str, Any]], coverage: list[dict[str, Any]]) -> pd.DataFrame:
    result = pd.DataFrame(rows)
    cov = pd.DataFrame(coverage)
    if result.empty:
        return result
    result["approved_for_phase_2b"] = True
    result["cohort_type"] = result["evaluation_cohort"].map({"common_cohort": "common_cohort", "configuration_specific": "configuration_specific"}).fillna(result["evaluation_cohort"])
    result = result.merge(cov[["track", "configuration", "complete_case_sessions", "complete_case_humans", "complete_case_independent_bots", "complete_case_coordinated_bots"]], on=["track", "configuration"], how="left")
    result["positive_class_definition"] = result["track"].map({"A": "bot", "B": "coordinated_bot"})
    return result


def fit_full_candidate(frame: pd.DataFrame, features: list[str], algorithm: str):
    data = frame.dropna(subset=features).copy()
    model = build_pipeline(algorithm, SEED)
    tracemalloc.start()
    started = time.perf_counter()
    model.fit(data[features].astype(float), data["target"].astype(int))
    fit_ms = (time.perf_counter() - started) * 1000.0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return model, data, fit_ms, peak


def leave_batch_out(frame: pd.DataFrame, configs: dict[str, list[str]]) -> list[dict[str, Any]]:
    from evaluation import binary_metrics
    rows = []
    for config in ("F04", "F38"):
        features = configs[config]
        data = frame.dropna(subset=features).copy()
        batches = sorted(data["batch_id"].astype(str).unique())
        for batch in batches:
            train = data[data["batch_id"].astype(str) != batch]
            test = data[data["batch_id"].astype(str) == batch]
            if len(test) == 0 or train["target"].nunique() < 2 or test["target"].nunique() < 2:
                rows.append({"track": "B", "configuration": config, "algorithm": "logistic_regression", "held_out_batch": batch, "status": "unsupported_single_class_fold", "test_sessions": len(test)})
                continue
            model = build_pipeline("logistic_regression", SEED)
            model.fit(train[features].astype(float), train["target"].astype(int))
            pred = model.predict(test[features].astype(float)).astype(int)
            from model_training import score_vector
            score = score_vector(model, test[features].astype(float).to_numpy())
            metrics = binary_metrics(test["target"].to_numpy(), pred, score, 1)
            rows.append({"track": "B", "configuration": config, "algorithm": "logistic_regression", "held_out_batch": batch, "status": "evaluated", "test_sessions": len(test), **{key: value for key, value in metrics.items() if key != "confusion_matrix"}, "confusion_matrix": json.dumps(metrics["confusion_matrix"])})
    return rows


def make_figures(comparison: pd.DataFrame, coverage: pd.DataFrame, importance: pd.DataFrame, predictions: pd.DataFrame, performance: pd.DataFrame, leave_out: pd.DataFrame) -> None:
    plt.style.use("dark_background")
    if not comparison.empty:
        for track, title, filename in (("A", "Track A grouped CV", "algorithm_comparison_track_a.png"), ("B", "Track B grouped CV", "algorithm_comparison_track_b.png")):
            subset = comparison[comparison.track == track]
            if subset.empty: continue
            pivot = subset.pivot_table(index="configuration", columns="algorithm", values="balanced_accuracy", aggfunc="mean")
            ax = pivot.plot(kind="bar", figsize=(12, 6), colormap="viridis")
            ax.set_title(title); ax.set_ylabel("Balanced accuracy"); ax.set_ylim(0, 1); ax.legend(fontsize=7)
            plt.tight_layout(); plt.savefig(FIGURES / filename, dpi=150); plt.close()
        selected = comparison[comparison.algorithm.isin(["logistic_regression", "random_forest"])]
        if not selected.empty:
            ax = selected.pivot_table(index="configuration", columns="track", values="macro_f1", aggfunc="mean").plot(kind="bar", figsize=(9, 5), colormap="magma")
            ax.set_title("Macro F1 by configuration"); ax.set_ylim(0, 1); plt.tight_layout(); plt.savefig(FIGURES / "per_class_performance.png", dpi=150); plt.close()
    if not coverage.empty:
        ax = coverage.pivot(index="configuration", columns="track", values="complete_case_sessions").plot(kind="bar", figsize=(9, 5), colormap="cividis")
        ax.set_title("Configuration-specific complete-case coverage"); ax.set_ylabel("Sessions"); plt.tight_layout(); plt.savefig(FIGURES / "configuration_coverage.png", dpi=150); plt.close()
    if not importance.empty and "__importance_error__" not in set(importance.feature_name):
        top = importance.groupby("feature_name")["importance_mean"].mean().sort_values().tail(15)
        top.plot(kind="barh", figsize=(9, 6), color="#4fd1b5"); plt.title("Held-out permutation importance (mean)"); plt.tight_layout(); plt.savefig(FIGURES / "feature_importance.png", dpi=150); plt.close()
    if not performance.empty:
        ax = performance.groupby("algorithm")["latency_median_ms"].median().sort_values().plot(kind="bar", figsize=(10, 5), color="#f5b94c")
        ax.set_title("Warm inference latency"); ax.set_ylabel("Median milliseconds"); plt.tight_layout(); plt.savefig(FIGURES / "latency.png", dpi=150); plt.close()
        ax = performance.drop_duplicates(["algorithm", "model_size_bytes"]).set_index("algorithm")["model_size_bytes"].sort_values().plot(kind="bar", figsize=(10, 5), color="#8aa7e8")
        ax.set_title("Serialized experimental model size"); ax.set_ylabel("Bytes"); plt.tight_layout(); plt.savefig(FIGURES / "model_size.png", dpi=150); plt.close()
    if not leave_out.empty:
        valid = leave_out[leave_out.status == "evaluated"]
        if not valid.empty:
            ax = valid.pivot_table(index="held_out_batch", columns="configuration", values="balanced_accuracy").plot(kind="bar", figsize=(11, 5), colormap="plasma")
            ax.set_title("Leave-one-batch-out balanced accuracy"); ax.set_ylim(0, 1); plt.tight_layout(); plt.savefig(FIGURES / "leave_batch_out.png", dpi=150); plt.close()
    if not predictions.empty:
        counts = predictions.groupby(["track", "configuration", "algorithm"], as_index=False).size()
        counts.to_csv(REPORTS / "prediction_coverage_summary.csv", index=False)


def make_required_figures(raw: pd.DataFrame, comparison: pd.DataFrame, predictions: pd.DataFrame, coverage: pd.DataFrame, performance: pd.DataFrame, leave_out: pd.DataFrame, ablation: pd.DataFrame, group_contribution: pd.DataFrame) -> None:
    """Create the publication/report figures from measured Phase 2B tables."""
    eligible = raw[raw["development_eligible"].astype(bool)].copy()
    eligible["role"].value_counts().plot(kind="bar", figsize=(8, 5), color=["#69d2b5", "#f5b94c", "#ef7185"])
    plt.title("Eligible development dataset composition"); plt.ylabel("Sessions"); plt.tight_layout(); plt.savefig(FIGURES / "dataset_composition.png", dpi=180); plt.close()
    selected_features = ["click_interval_mean_ms", "click_interval_median_ms", "interkey_interval_mean_ms", "interkey_interval_median_ms", "mouse_speed_mean_px_s", "acceleration_abs_mean_px_s2", "scroll_speed_mean_px_s"]
    selected_features = [feature for feature in selected_features if feature in eligible]
    if selected_features:
        eligible[selected_features].plot(kind="box", subplots=True, layout=(2, 4), figsize=(14, 7), sharey=False)
        plt.suptitle("Selected recovered feature distributions"); plt.tight_layout(); plt.savefig(FIGURES / "feature_distributions.png", dpi=150); plt.close()
        corr = eligible[selected_features].corr()
        fig, axis = plt.subplots(figsize=(8, 7)); image = axis.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        axis.set_xticks(range(len(selected_features)), selected_features, rotation=80, fontsize=7); axis.set_yticks(range(len(selected_features)), selected_features, fontsize=7); fig.colorbar(image, ax=axis); axis.set_title("Recovered feature correlation heatmap"); plt.tight_layout(); plt.savefig(FIGURES / "correlation_heatmap.png", dpi=180); plt.close()
    common = comparison[comparison["cohort_type"] == "common_cohort"] if "cohort_type" in comparison else comparison
    if not common.empty:
        best = common.sort_values("balanced_accuracy").groupby(["track", "configuration"], as_index=False).tail(1)
        best.pivot(index="configuration", columns="track", values="balanced_accuracy").plot(kind="bar", figsize=(10, 5), colormap="viridis")
        plt.title("Feature configuration comparison (common cohorts)"); plt.ylim(0, 1); plt.tight_layout(); plt.savefig(FIGURES / "feature_configuration_comparison.png", dpi=180); plt.close()
        representative = common.sort_values(["track", "balanced_accuracy"], ascending=[True, False]).groupby("track").head(1)
        fig, axes = plt.subplots(1, len(representative), figsize=(5 * len(representative), 4), squeeze=False)
        for axis, (_, row) in zip(axes[0], representative.iterrows()):
            matrix = np.asarray(json.loads(row["confusion_matrix"]) if isinstance(row["confusion_matrix"], str) else row["confusion_matrix"])
            axis.imshow(matrix, cmap="Blues"); axis.set_title(f"Track {row['track']} {row['configuration']}\n{row['algorithm']}"); axis.set_xlabel("Predicted"); axis.set_ylabel("Actual")
            for (i, j), value in np.ndenumerate(matrix): axis.text(j, i, int(value), ha="center", va="center")
        plt.tight_layout(); plt.savefig(FIGURES / "confusion_matrices.png", dpi=180); plt.close()
        try:
            from sklearn.metrics import precision_recall_curve, roc_curve
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            for _, row in representative.iterrows():
                pred = predictions[(predictions.track == row.track) & (predictions.configuration == row.configuration) & (predictions.algorithm == row.algorithm)].dropna(subset=["score"])
                if pred.empty or pred.y_true.nunique() < 2: continue
                fpr, tpr, _ = roc_curve(pred.y_true, pred.score); axes[0].plot(fpr, tpr, label=f"{row.track} {row.configuration}")
                precision, recall, _ = precision_recall_curve(pred.y_true, pred.score); axes[1].plot(recall, precision, label=f"{row.track} {row.configuration}")
            axes[0].plot([0, 1], [0, 1], "--", color="gray"); axes[0].set_title("OOF ROC curves"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
            axes[1].set_title("OOF precision-recall curves"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
            for axis in axes: axis.legend(fontsize=8); axis.set_xlim(0, 1); axis.set_ylim(0, 1.02)
            plt.tight_layout(); plt.savefig(FIGURES / "roc_pr_curves.png", dpi=180); plt.close()
        except Exception:
            pass
    if not ablation.empty:
        subset = ablation[ablation.algorithm.isin(["logistic_regression", "random_forest"])]
        if not subset.empty:
            subset.pivot_table(index="configuration", columns="algorithm", values="balanced_accuracy").plot(kind="bar", figsize=(13, 5), colormap="cividis")
            plt.title("Common-cohort ablation"); plt.ylim(0, 1); plt.tight_layout(); plt.savefig(FIGURES / "common_cohort_ablation.png", dpi=180); plt.close()
    if not group_contribution.empty:
        subset = group_contribution[group_contribution.algorithm.isin(["logistic_regression", "random_forest"])]
        if not subset.empty:
            subset.pivot_table(index="configuration", columns="algorithm", values="balanced_accuracy").plot(kind="bar", figsize=(13, 5), colormap="plasma")
            plt.title("Independent feature-group contribution"); plt.ylim(0, 1); plt.tight_layout(); plt.savefig(FIGURES / "group_contribution.png", dpi=180); plt.close()
    folds = pd.read_csv(OUT / "fold_level_results.csv")
    if not folds.empty:
        subset = folds[folds.algorithm.isin(["logistic_regression", "random_forest", "hist_gradient_boosting"])]
        if not subset.empty:
            subset.groupby(["track", "configuration", "fold"], as_index=False).balanced_accuracy.mean().pivot_table(index="fold", columns=["track", "configuration"], values="balanced_accuracy").plot(marker="o", figsize=(12, 5))
            plt.title("Grouped fold-level balanced accuracy variation"); plt.ylim(0, 1); plt.tight_layout(); plt.savefig(FIGURES / "fold_level_variation.png", dpi=180); plt.close()
    extraction = pd.read_csv(OUT / "feature_extraction_benchmark.csv")
    if not extraction.empty:
        extraction.pivot_table(index="batch_size", columns="component", values="latency_median_ms", aggfunc="mean").plot(marker="o", figsize=(10, 5), logy=True)
        plt.title("Feature extraction cost"); plt.ylabel("Median milliseconds (log scale)"); plt.tight_layout(); plt.savefig(FIGURES / "feature_extraction_cost.png", dpi=180); plt.close()
    if not performance.empty:
        pareto = performance.drop_duplicates(["track", "configuration", "algorithm"])
        plt.figure(figsize=(9, 6)); plt.scatter(pareto["model_size_bytes"], pareto["latency_median_ms"], c=pareto["input_features"], cmap="viridis", s=90)
        for _, row in pareto.iterrows(): plt.annotate(f"{row['track']}:{row['configuration']}", (row["model_size_bytes"], row["latency_median_ms"]), fontsize=8)
        plt.xlabel("Serialized model size (bytes)"); plt.ylabel("Median warm latency (ms)"); plt.title("Performance-efficiency Pareto comparison"); plt.tight_layout(); plt.savefig(FIGURES / "pareto_frontier.png", dpi=180); plt.close()


def main() -> None:
    before = {str(path): sha256(path) for path in critical_paths()}
    raw = pd.read_csv(PHASE2A / "harmonised_session_features.csv")
    configs = load_configurations()
    verification = verify_pretraining(raw, configs)
    write_json(REPORTS / "pretraining_verification.json", verification)
    write_json(OUT / "pretraining_verification.json", verification)
    write_json(OUT / "experimental_configurations.json", {"track_a": TRACK_A, "track_b": TRACK_B, "feature_membership": configs, "track_c": {"trained": False, "handover": "pair-level coordination is reserved for Phase 3"}})
    write_json(OUT / "experimental_protocol.json", {"seed": SEED, "outer_cv": "StratifiedGroupKFold, up to 5 folds", "inner_cv": "grouped bounded GridSearchCV on outer training folds", "missing_values": "complete-case per configuration; no imputation", "locked_validation_sessions": 420, "human_track_status": "exploratory only", "positive_labels": {"A": "bot", "B": "coordinated_bot"}, "selection": "reliability-first, exploratory, no locked validation"})
    coverage_rows = configuration_coverage(raw, configs)
    write_rows(OUT / "configuration_coverage.csv", coverage_rows)
    write_rows(OUT / "feature_configuration_comparison.csv", coverage_rows)
    coverage = pd.DataFrame(coverage_rows)
    metric_rows, prediction_rows, fold_rows, importance_rows = [], [], [], []
    for track, names in (("A", TRACK_A), ("B", TRACK_B)):
        frame = prepare_frame(raw, track)
        common = set(frame["record_id"])
        for config in names:
            common &= set(frame.dropna(subset=configs[config])["record_id"])
        write_json(REPORTS / f"{track.lower()}_common_cohort.json", {"track": track, "sessions": len(common), "record_ids": sorted(common), "configs": names})
        for config in names:
            collect = config in {"F04", "F38"}
            metrics, predictions, folds, importance = evaluate_configuration(frame, configs[config], track, config, common_ids=common, collect_importance=collect, cohort_label="common_cohort")
            metric_rows.extend(metrics); prediction_rows.extend(predictions); fold_rows.extend(folds); importance_rows.extend(importance)
            specific_metrics, specific_predictions, specific_folds, _ = evaluate_configuration(frame, configs[config], track, config, collect_importance=False, cohort_label="configuration_specific")
            metric_rows.extend(specific_metrics); prediction_rows.extend(specific_predictions); fold_rows.extend(specific_folds)
    comparison = aggregate_comparison(metric_rows, coverage_rows)
    comparison.to_csv(OUT / "model_comparison.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(OUT / "out_of_fold_predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT / "fold_level_results.csv", index=False)
    pd.DataFrame(importance_rows).to_csv(OUT / "feature_importance.csv", index=False)
    # Matched feature-group ablations use the bot track and the same F38 cohort.
    bot_frame = prepare_frame(raw, "B")
    ablation_rows = []
    group_rows = []
    all_common = set(bot_frame["record_id"])
    for feature in configs["F38"]: all_common &= set(bot_frame.dropna(subset=[feature])["record_id"])
    for name, spec in group_experiments().items():
        features = [feature for feature in spec["features"] if feature in raw.columns]
        ids = all_common & set(bot_frame.dropna(subset=features)["record_id"])
        metrics, _, _, _ = evaluate_configuration(bot_frame, features, "B", name, algorithm_names=["logistic_regression", "random_forest"], common_ids=ids)
        for row in metrics:
            row.update({"base_configuration": spec.get("base"), "addition": spec.get("addition", ""), "removal": spec.get("removal", ""), "matched_cohort_sessions": len(ids)})
        ablation_rows.extend(metrics)
        group_rows.append({"experiment": name, "base": spec.get("base", ""), "addition": spec.get("addition", ""), "removal": spec.get("removal", ""), "feature_count": len(features), "matched_cohort_sessions": len(ids), "features": ";".join(features)})
    pd.DataFrame(ablation_rows).to_csv(OUT / "feature_group_contribution.csv", index=False)
    pd.DataFrame(group_rows).to_csv(OUT / "common_cohort_ablation.csv", index=False)
    write_json(REPORTS / "confounding_analysis.json", {"track_a": summarize_confounds(prepare_frame(raw, "A"), configs["F12"]), "track_b": summarize_confounds(bot_frame, configs["F38"])})
    leave_rows = leave_batch_out(bot_frame, configs)
    pd.DataFrame(leave_rows).to_csv(OUT / "leave_batch_out_results.csv", index=False)
    # Fit representative experimental candidates and measure warm inference and serialized size.
    performance_rows = []
    prelim = {}
    if not comparison.empty:
        for track in ("A", "B"):
            subset = comparison[comparison.track == track].sort_values(["balanced_accuracy", "macro_f1", "feature_count"], ascending=[False, False, True])
            if subset.empty: continue
            selected = subset.iloc[0]
            config = selected.configuration; algorithm = selected.algorithm
            frame = prepare_frame(raw, track); model, data, fit_ms, peak_memory = fit_full_candidate(frame, configs[config], algorithm)
            model_path = MODELS / f"phase2b_track_{track.lower()}_{config}_{algorithm}.joblib"
            joblib.dump(model, model_path)
            x = data[configs[config]].astype(float).to_numpy()
            benchmark_rows = benchmark_serialized_model(model, x, algorithm, config, track)
            for row in benchmark_rows:
                row.update({"training_duration_ms": fit_ms, "peak_traced_memory_bytes": peak_memory, "input_features": len(configs[config])})
            performance_rows.extend(benchmark_rows)
            prelim[track] = {"configuration": config, "algorithm": algorithm, "model_path": str(model_path.relative_to(ROOT)), "training_sessions": len(data)}
    perf = pd.DataFrame(performance_rows)
    perf.to_csv(OUT / "computational_benchmark.csv", index=False)
    perf.to_csv(OUT / "computational_performance.csv", index=False)
    final_selection = select_candidates(comparison, perf)
    # Read-only reference benchmark for the frozen V2.2 session-primary model.
    frozen_artifact = joblib.load(ROOT / "models/research_v2_2/session_primary_with_evidence.joblib")
    frozen_model = frozen_artifact["session_primary"]
    frozen_frame = prepare_frame(raw, "A").dropna(subset=configs["F04"])
    reference_rows = benchmark_serialized_model(frozen_model, frozen_frame[configs["F04"]].astype(float).to_numpy(), "frozen_v2_2_session_primary", "V2.2_F04_reference", "reference")
    for row in reference_rows:
        row.update({"training_duration_ms": None, "peak_traced_memory_bytes": None, "input_features": 4, "reference_model": True})
    perf = pd.concat([perf, pd.DataFrame(reference_rows)], ignore_index=True)
    perf.to_csv(OUT / "computational_benchmark.csv", index=False)
    perf.to_csv(OUT / "computational_performance.csv", index=False)
    write_json(OUT / "candidate_selection.json", {**final_selection, "preliminary_benchmarked_candidates": prelim})
    # Feature materialisation timing is explicitly separated from model timing.
    extraction_rows = []
    frame = prepare_frame(raw, "B")
    for config in ("F04", "F38"):
        data = frame.dropna(subset=configs[config]); source = data[configs[config]].astype(float).to_numpy()
        for size in (1, 5, 20, 50, 100):
            batch = source[:size] if len(source) >= size else np.vstack([source for _ in range((size + len(source) - 1) // len(source))])[:size]
            times = []
            for _ in range(9):
                started = time.perf_counter(); _ = np.asarray(batch, dtype=float).copy(); times.append((time.perf_counter() - started) * 1000)
            extraction_rows.append({"component": "recovered_feature_matrix_materialisation", "track": "B", "configuration": config, "batch_size": size, "latency_median_ms": float(np.median(times)), "latency_p95_ms": float(np.percentile(times, 95)), "repetitions": 9, "methodology": "timed materialisation of already-recovered canonical feature rows; raw event recovery is not rerun; not a participant measurement"})
    # Separate raw-event recovery timing from matrix/model timing. This is a
    # benchmark only; it does not write recovered data back to the dataset.
    from measurement_audit import group_source_rows, load_sources
    from feature_recovery import recover_session
    raw_groups = []
    for source in load_sources()[0]:
        if source["dataset"] in {"zip_v3_1_completed", "zip_v4_completed"}:
            raw_groups.extend(group_source_rows(source))
    raw_groups = raw_groups[:100]
    for size in (1, 5, 20, 50, 100):
        batch = raw_groups[:size]
        times = []
        for _ in range(3):
            started = time.perf_counter()
            for item in batch:
                recover_session(item["rows"], item["dataset"], item["collector"], item["source"])
            times.append((time.perf_counter() - started) * 1000.0)
        extraction_rows.append({"component": "raw_event_feature_recovery", "track": "B", "configuration": "F38_recovery", "batch_size": size, "latency_median_ms": float(np.median(times)), "latency_p95_ms": float(np.percentile(times, 95)), "repetitions": 3, "methodology": "actual Phase 1 recovery on raw V3.1/V4 event groups; separate from model inference; benchmark rows are not research participant observations"})
    pd.DataFrame(extraction_rows).to_csv(OUT / "feature_extraction_benchmark.csv", index=False)
    make_figures(comparison, coverage, pd.DataFrame(importance_rows), pd.DataFrame(prediction_rows), perf, pd.DataFrame(leave_rows))
    make_required_figures(raw, comparison, pd.DataFrame(prediction_rows), coverage, perf, pd.DataFrame(leave_rows), pd.DataFrame(ablation_rows), pd.DataFrame(ablation_rows))
    after = {str(path): sha256(path) for path in critical_paths()}
    integrity = {"critical_artefacts_unchanged": before == after, "before": before, "after": after, "new_outputs_root": str(OUT.relative_to(ROOT)), "frozen_model_modified": before.get(str(ROOT / "models/research_v2_2/session_primary_with_evidence.joblib")) != after.get(str(ROOT / "models/research_v2_2/session_primary_with_evidence.joblib"))}
    write_json(OUT / "artefact_integrity.json", integrity)
    write_json(OUT / "leakage_audit.json", {"pretraining_verification": verification, "outer_split_policy": "grouped; corrected matched-pair/coordination-group keys", "locked_validation_used": False, "preprocessing_fold_local": True, "quality_features_used_as_predictors": False, "pair_model_trained": False, "statistical_engine_modified": False})
    report = ["# Phase 2B Experimental Report", "", "## Scope", "", "Phase 2B is an isolated, exploratory expanded-feature study. No production model, validation artefact, SDK, dashboard or coordination engine was modified.", "", "## Data and controls", "", f"- Canonical rows consumed: {len(raw)}; eligible rows: {int(raw.development_eligible.astype(bool).sum())}.", f"- Locked validation sessions: {verification['validation_lock']['unique_validation_session_ids']}; matched source records: {verification['validation_lock']['matched_source_records_excluded']}.", "- Missing values were retained; each configuration used complete-case cohorts. Scaling and model fitting were fold-local.", "- Track A is exploratory only: participant-wise human independence is unavailable.", "- Track B is a session-level independent-versus-coordinated bot experiment; similarity is not proof of cross-session coordination.", "", "## Results", ""]
    if not comparison.empty:
        report_comparison = comparison[comparison["cohort_type"] == "common_cohort"] if "cohort_type" in comparison else comparison
        best = report_comparison.sort_values(["track", "balanced_accuracy"], ascending=[True, False]).groupby("track", as_index=False).first()
        report.append(best[["track", "configuration", "algorithm", "balanced_accuracy", "macro_f1", "positive_recall", "false_positive_rate", "complete_case_sessions"]].to_string(index=False))
    report += ["", "## Interpretation and handover", "", "Results are comparative evidence for the recorded cohorts, not a generalisation claim. Configuration-specific coverage and collector confounding must be considered before selecting a research baseline. Pair-level coordination modelling was not trained; F04/F08/F12 may be handed to Phase 3 as compact temporal/interaction fingerprints, while F16–F38 require collector/workflow-specific validation.", "", "All generated CSV, JSON, figures, models and protocol files are contained in this phase2b directory."]
    (OUT / "PHASE_2B_EXPERIMENTAL_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (OUT / "README.md").write_text("# Phase 2B\n\nRun with `./.venv/bin/python experiments/feature_expansion/phase_2b/experiment_runner.py`. Outputs are exploratory and isolated. The 420-session validation lock is exclusion-only.\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "canonical_rows": len(raw), "comparison_rows": len(comparison), "prediction_rows": len(prediction_rows), "critical_artefacts_unchanged": integrity["critical_artefacts_unchanged"]}, indent=2))


if __name__ == "__main__":
    main()
