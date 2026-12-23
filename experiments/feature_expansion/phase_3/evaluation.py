"""Grouped pair-level and rule-level evaluation for Phase 3."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_recall_fscore_support,
    roc_auc_score,
)

from pair_model_training import fit_tuned_pair_model, score_vector, _best_threshold, _endpoint_fold, _rows_for_groups


def safe_metric(function, *args):
    try:
        value = function(*args)
        return float(value) if np.isfinite(value) else None
    except (ValueError, ZeroDivisionError):
        return None


def pair_metrics(y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray | None) -> dict[str, Any]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    return {
        "accuracy": safe_metric(accuracy_score, y_true, y_pred),
        "balanced_accuracy": safe_metric(balanced_accuracy_score, y_true, y_pred),
        "macro_precision": float(np.mean(precision)), "macro_recall": float(np.mean(recall)), "macro_f1": float(np.mean(f1)),
        "weighted_f1": safe_metric(lambda a, b: f1_score(a, b, average="weighted", zero_division=0), y_true, y_pred),
        "matthews_corrcoef": safe_metric(matthews_corrcoef, y_true, y_pred),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else None,
        "negative_precision": float(precision[0]), "negative_recall": float(recall[0]), "negative_f1": float(f1[0]), "negative_support": int(support[0]),
        "positive_precision": float(precision[1]), "positive_recall": float(recall[1]), "positive_f1": float(f1[1]), "positive_support": int(support[1]),
        "roc_auc": safe_metric(roc_auc_score, y_true, score) if score is not None and len(np.unique(y_true)) == 2 else None,
        "pr_auc": safe_metric(average_precision_score, y_true, score) if score is not None and len(np.unique(y_true)) == 2 else None,
        "confusion_matrix": matrix.tolist(), "sessions_as_pair_endpoints": None,
    }


def session_group_folds(frame: pd.DataFrame, requested: int = 5, seed: int = 20261222) -> dict[str, int]:
    groups = sorted(frame["matched_pair_id"].astype(str).unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    return {group: index % min(requested, len(groups)) for index, group in enumerate(groups)}


def pair_masks(data: pd.DataFrame, fold_map: dict[str, int], fold: int) -> tuple[pd.Series, pd.Series]:
    left = data["left_session_group"].astype(str); right = data["right_session_group"].astype(str)
    test = left.map(fold_map).eq(fold) & right.map(fold_map).eq(fold)
    train = left.map(fold_map).ne(fold) & right.map(fold_map).ne(fold)
    return train, test


def _prediction_rows(test: pd.DataFrame, prediction: np.ndarray, score: np.ndarray, architecture: str, algorithm: str, fold: int, threshold: float) -> list[dict[str, Any]]:
    rows = []
    for index, pred, value in zip(test.index, prediction, score):
        row = test.loc[index]
        rows.append({"architecture": architecture, "algorithm": algorithm, "fold": fold, "pair_id": row["pair_id"], "left_record_id": row["left_record_id"], "right_record_id": row["right_record_id"], "left_session_group": row["left_session_group"], "right_session_group": row["right_session_group"], "pair_type": row["pair_type"], "y_true": int(row["target"]), "y_pred": int(pred), "score": float(value), "threshold": float(threshold)})
    return rows


def evaluate_pair_model(pair_df: pd.DataFrame, feature_columns: list[str], architecture: str, algorithm: str, fold_map: dict[str, int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    data = pair_df.dropna(subset=feature_columns).copy()
    metric_rows, fold_rows, predictions = [], [], []
    for fold in sorted(set(fold_map.values())):
        train_mask, test_mask = pair_masks(data, fold_map, fold)
        train, test = data[train_mask].copy(), data[test_mask].copy()
        if len(train) == 0 or len(test) == 0 or train.target.nunique() < 2 or test.target.nunique() < 2:
            continue
        model, params, inner_score, threshold, note = fit_tuned_pair_model(train, feature_columns, algorithm, seed=20261222 + fold)
        score = score_vector(model, test[feature_columns].astype(float).to_numpy())
        prediction = (score >= threshold).astype(int)
        metrics = pair_metrics(test.target.to_numpy(dtype=int), prediction, score)
        metrics.update({"architecture": architecture, "algorithm": algorithm, "fold": fold, "train_pairs": len(train), "test_pairs": len(test), "train_session_groups": train.left_session_group.nunique(), "test_session_groups": test.left_session_group.nunique(), "inner_score": inner_score, "threshold": threshold, "best_params": str(params), "tuning_note": note, "feature_count": len(feature_columns), "feature_names": ";".join(feature_columns)})
        fold_rows.append(metrics)
        predictions.extend(_prediction_rows(test, prediction, score, architecture, algorithm, fold, threshold))
    prediction_frame = pd.DataFrame(predictions)
    if prediction_frame.empty:
        return [], fold_rows, []
    pooled = pair_metrics(prediction_frame.y_true.to_numpy(), prediction_frame.y_pred.to_numpy(), prediction_frame.score.to_numpy())
    pooled.update({"architecture": architecture, "algorithm": algorithm, "folds": len(fold_rows), "pairs": len(prediction_frame), "feature_count": len(feature_columns), "feature_names": ";".join(feature_columns), "evaluation_cohort": "grouped_pair_common_cohort", "fold_balanced_accuracy_mean": float(np.mean([row["balanced_accuracy"] for row in fold_rows])), "fold_balanced_accuracy_sd": float(np.std([row["balanced_accuracy"] for row in fold_rows], ddof=1)) if len(fold_rows) > 1 else 0.0})
    metric_rows.append(pooled)
    return metric_rows, fold_rows, predictions


def evaluate_rule(pair_df: pd.DataFrame, score_column: str, architecture: str, fold_map: dict[str, int], higher_is_positive: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    data = pair_df.dropna(subset=[score_column]).copy()
    folds, predictions = [], []
    for fold in sorted(set(fold_map.values())):
        train_mask, test_mask = pair_masks(data, fold_map, fold)
        train, test = data[train_mask], data[test_mask]
        if len(train) == 0 or len(test) == 0 or train.target.nunique() < 2 or test.target.nunique() < 2:
            continue
        # The threshold is selected on inner endpoint-group OOF values, then
        # applied once to the untouched outer test pairs.
        inner_map = _endpoint_fold(train, folds=3, seed=20261222 + fold)
        inner_scores, inner_targets = [], []
        for inner_fold in range(3):
            validation_groups = {group for group in inner_map if inner_map[group] == inner_fold}
            train_groups = set(inner_map) - validation_groups
            inner_train_mask = _rows_for_groups(train, train_groups)
            inner_validation_mask = _rows_for_groups(train, validation_groups)
            inner_validation = train[inner_validation_mask]
            if not inner_train_mask.any() or len(inner_validation) == 0:
                continue
            values = inner_validation[score_column].to_numpy(float) if higher_is_positive else -inner_validation[score_column].to_numpy(float)
            inner_scores.extend(values.tolist()); inner_targets.extend(inner_validation.target.astype(int).tolist())
        train_score = np.asarray(inner_scores, dtype=float)
        test_score = test[score_column].to_numpy(float) if higher_is_positive else -test[score_column].to_numpy(float)
        threshold = _best_threshold(np.asarray(inner_targets, dtype=int), train_score) if len(set(inner_targets)) == 2 else 0.5
        pred = (test_score >= threshold).astype(int)
        metrics = pair_metrics(test.target.to_numpy(int), pred, test_score)
        metrics.update({"architecture": architecture, "algorithm": "rule", "fold": fold, "train_pairs": len(train), "test_pairs": len(test), "threshold": threshold, "feature_count": 1, "feature_names": score_column})
        folds.append(metrics)
        predictions.extend(_prediction_rows(test, pred, test_score, architecture, "rule", fold, threshold))
    pred_frame = pd.DataFrame(predictions)
    if pred_frame.empty: return [], folds, []
    pooled = pair_metrics(pred_frame.y_true.to_numpy(), pred_frame.y_pred.to_numpy(), pred_frame.score.to_numpy())
    pooled.update({"architecture": architecture, "algorithm": "rule", "folds": len(folds), "pairs": len(pred_frame), "feature_count": 1, "feature_names": score_column, "evaluation_cohort": "grouped_pair_common_cohort", "fold_balanced_accuracy_mean": float(np.mean([row["balanced_accuracy"] for row in folds])), "fold_balanced_accuracy_sd": float(np.std([row["balanced_accuracy"] for row in folds], ddof=1)) if len(folds) > 1 else 0.0})
    return [pooled], folds, predictions
