"""Leakage-controlled grouped evaluation and metrics for Phase 2B."""
from __future__ import annotations

import time
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.inspection import permutation_importance

from model_training import ALGORITHM_NAMES, SEED, fit_with_inner_cv, score_vector


def safe_metric(function, *args, **kwargs):
    try:
        value = function(*args, **kwargs)
        return float(value) if np.isfinite(value) else None
    except (ValueError, ZeroDivisionError):
        return None


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray | None, positive_label: int) -> dict[str, Any]:
    labels = [0, 1]
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    tn, fp, fn, tp = matrix.ravel() if matrix.size == 4 else (0, 0, 0, 0)
    return {
        "accuracy": safe_metric(accuracy_score, y_true, y_pred),
        "balanced_accuracy": safe_metric(balanced_accuracy_score, y_true, y_pred),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": safe_metric(lambda a, b: precision_recall_fscore_support(a, b, average="weighted", zero_division=0)[2], y_true, y_pred),
        "matthews_corrcoef": safe_metric(matthews_corrcoef, y_true, y_pred),
        "false_positive_rate": (float(fp / (fp + tn)) if fp + tn else None),
        "false_negative_rate": (float(fn / (fn + tp)) if fn + tp else None),
        "positive_label": positive_label,
        "positive_precision": float(precision[positive_label]),
        "positive_recall": float(recall[positive_label]),
        "positive_f1": float(f1[positive_label]),
        "negative_precision": float(precision[1 - positive_label]),
        "negative_recall": float(recall[1 - positive_label]),
        "negative_f1": float(f1[1 - positive_label]),
        "positive_support": int(support[positive_label]),
        "negative_support": int(support[1 - positive_label]),
        "roc_auc": safe_metric(roc_auc_score, y_true, score) if score is not None and len(np.unique(y_true)) == 2 else None,
        "pr_auc": safe_metric(average_precision_score, y_true, score) if score is not None and len(np.unique(y_true)) == 2 else None,
        "confusion_matrix": matrix.tolist(),
    }


def outer_splits(y: np.ndarray, groups: np.ndarray, requested: int = 5, seed: int = SEED):
    unique_groups = len(set(groups.tolist()))
    class_counts = np.bincount(y.astype(int)) if len(y) else np.array([])
    n_splits = min(requested, unique_groups, int(class_counts.min()) if len(class_counts) else 0)
    if n_splits < 2:
        raise ValueError("At least two grouped folds with both classes are required")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return splitter.split(np.zeros(len(y)), y, groups), n_splits


def evaluate_configuration(
    frame: pd.DataFrame,
    feature_names: list[str],
    track: str,
    configuration: str,
    algorithm_names: list[str] | None = None,
    common_ids: set[str] | None = None,
    groups_override: dict[str, str] | None = None,
    requested_folds: int = 5,
    collect_importance: bool = False,
    cohort_label: str = "common_or_configuration_specific",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    data = frame[frame["record_id"].isin(common_ids)] if common_ids is not None else frame
    data = data.dropna(subset=feature_names).copy()
    data = data.reset_index(drop=True)
    if data.empty:
        return [], [], [], []
    y = data["target"].astype(int).to_numpy()
    group_values = data["group_key"].astype(str).to_numpy() if groups_override is None else data["record_id"].map(groups_override).astype(str).to_numpy()
    x = data[feature_names].astype(float).to_numpy()
    algorithms = algorithm_names or ALGORITHM_NAMES
    split_indices, n_splits = outer_splits(y, group_values, requested_folds)
    split_list = list(split_indices)
    metric_rows, prediction_rows, fold_rows, importance_rows = [], [], [], []
    for algorithm in algorithms:
        algorithm_predictions = []
        algorithm_folds = []
        for fold, (train_index, test_index) in enumerate(split_list):
            x_train, x_test = x[train_index], x[test_index]
            y_train, y_test = y[train_index], y[test_index]
            train_groups = group_values[train_index]
            started = time.perf_counter()
            model, params, inner_score, tuning_note = fit_with_inner_cv(algorithm, x_train, y_train, train_groups, seed=SEED + fold)
            fit_time_ms = (time.perf_counter() - started) * 1000.0
            prediction = model.predict(x_test).astype(int)
            score = score_vector(model, x_test)
            metrics = binary_metrics(y_test, prediction, score, positive_label=1)
            metrics.update({
                "track": track, "configuration": configuration, "algorithm": algorithm,
                "fold": fold, "n_splits": n_splits, "train_sessions": len(train_index), "test_sessions": len(test_index),
                "train_groups": len(set(train_groups.tolist())), "test_groups": len(set(group_values[test_index].tolist())),
                "inner_best_score": inner_score, "fit_time_ms": fit_time_ms, "tuning_note": tuning_note or "",
                "feature_count": len(feature_names), "feature_names": ";".join(feature_names),
            })
            fold_rows.append(metrics)
            algorithm_folds.append(metrics)
            for index, true, pred in zip(test_index, y_test, prediction):
                algorithm_predictions.append({
                    "track": track, "configuration": configuration, "algorithm": algorithm,
                    "fold": fold, "record_id": data.loc[index, "record_id"], "session_id": data.loc[index, "session_id"],
                    "role": data.loc[index, "role"], "collector_version": data.loc[index, "collector_version"],
                    "batch_id": data.loc[index, "batch_id"], "group_key": group_values[index],
                    "y_true": int(true), "y_pred": int(pred),
                    "score": float(score[list(test_index).index(index)]) if score is not None else None,
                })
            if collect_importance and hasattr(model, "predict") and len(test_index) >= 4:
                try:
                    importance = permutation_importance(model, x_test, y_test, scoring="balanced_accuracy", n_repeats=5, random_state=SEED + fold, n_jobs=1)
                    for name, mean_value, std_value in zip(feature_names, importance.importances_mean, importance.importances_std):
                        importance_rows.append({
                            "track": track, "configuration": configuration, "algorithm": algorithm,
                            "fold": fold, "feature_name": name, "importance_method": "heldout_permutation",
                            "importance_mean": float(mean_value), "importance_std": float(std_value),
                        })
                except Exception as exc:
                    importance_rows.append({"track": track, "configuration": configuration, "algorithm": algorithm, "fold": fold, "feature_name": "__importance_error__", "importance_method": type(exc).__name__, "importance_mean": None, "importance_std": None})
        pred_frame = pd.DataFrame(algorithm_predictions)
        pooled = binary_metrics(pred_frame["y_true"].to_numpy(), pred_frame["y_pred"].to_numpy(), pred_frame["score"].to_numpy(dtype=float) if pred_frame["score"].notna().all() else None, positive_label=1)
        pooled.update({
            "track": track, "configuration": configuration, "algorithm": algorithm,
            "folds": n_splits, "sessions": len(pred_frame), "feature_count": len(feature_names),
            "feature_names": ";".join(feature_names), "evaluation_cohort": cohort_label,
            "fold_balanced_accuracy_mean": float(np.mean([row["balanced_accuracy"] for row in algorithm_folds])),
            "fold_balanced_accuracy_sd": float(np.std([row["balanced_accuracy"] for row in algorithm_folds], ddof=1)) if len(algorithm_folds) > 1 else 0.0,
            "fold_macro_f1_mean": float(np.mean([row["macro_f1"] for row in algorithm_folds])),
            "fold_macro_f1_sd": float(np.std([row["macro_f1"] for row in algorithm_folds], ddof=1)) if len(algorithm_folds) > 1 else 0.0,
        })
        metric_rows.append(pooled)
        prediction_rows.extend(algorithm_predictions)
    return metric_rows, prediction_rows, fold_rows, importance_rows
