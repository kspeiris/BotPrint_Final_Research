"""Leakage-controlled compact pair-model fitting."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 20261222
PAIR_ALGORITHMS = ["logistic_regression", "decision_tree", "random_forest"]


def build_pair_model(name: str, seed: int = SEED, params: dict[str, Any] | None = None) -> Pipeline:
    params = params or {}
    if name == "logistic_regression":
        estimator = LogisticRegression(class_weight="balanced", max_iter=1500, random_state=seed, C=params.get("C", 1.0))
        return Pipeline([("scaler", StandardScaler()), ("model", estimator)])
    if name == "decision_tree":
        estimator = DecisionTreeClassifier(class_weight="balanced", random_state=seed, max_depth=params.get("max_depth", 5), min_samples_leaf=params.get("min_samples_leaf", 2))
        return Pipeline([("model", estimator)])
    if name == "random_forest":
        estimator = RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=1, n_estimators=params.get("n_estimators", 60), max_depth=params.get("max_depth", 8), min_samples_leaf=params.get("min_samples_leaf", 2))
        return Pipeline([("model", estimator)])
    raise ValueError(name)


def pair_parameter_grid(name: str) -> list[dict[str, Any]]:
    if name == "logistic_regression":
        return [{"C": value} for value in (0.1, 1.0, 10.0)]
    if name == "decision_tree":
        return [{"max_depth": depth, "min_samples_leaf": leaf} for depth in (3, 6, None) for leaf in (1, 3)]
    if name == "random_forest":
        return [{"n_estimators": 60, "max_depth": depth, "min_samples_leaf": leaf} for depth in (5, 9) for leaf in (1, 2)]
    raise ValueError(name)


def _endpoint_fold(data: pd.DataFrame, folds: int = 3, seed: int = SEED) -> dict[str, int]:
    groups = sorted(set(data["left_session_group"].astype(str)) | set(data["right_session_group"].astype(str)))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    return {group: index % folds for index, group in enumerate(groups)}


def _rows_for_groups(data: pd.DataFrame, groups: set[str]) -> pd.Series:
    return data["left_session_group"].astype(str).isin(groups) & data["right_session_group"].astype(str).isin(groups)


def score_vector(model: Pipeline, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        values = model.predict_proba(x)
        return values[:, 1] if values.shape[1] > 1 else values[:, 0]
    if hasattr(model, "decision_function"):
        values = model.decision_function(x)
        return np.asarray(values, dtype=float)
    return model.predict(x).astype(float)


def _best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    candidates = np.unique(np.r_[np.linspace(0.05, 0.95, 19), np.quantile(score, np.linspace(0.05, 0.95, 19))])
    best = (0.5, -1.0, -1.0)
    for threshold in candidates:
        pred = (score >= threshold).astype(int)
        f1 = f1_score(y, pred, zero_division=0)
        balanced = balanced_accuracy_score(y, pred)
        if (f1, balanced, -abs(float(threshold) - 0.5)) > (best[1], best[2], -abs(best[0] - 0.5)):
            best = (float(threshold), float(f1), float(balanced))
    return best[0]


def fit_tuned_pair_model(data: pd.DataFrame, feature_columns: list[str], algorithm: str, seed: int = SEED) -> tuple[Pipeline, dict[str, Any], float, float, str]:
    """Tune only on pairs whose endpoint sessions are inside inner partitions."""
    clean = data.dropna(subset=feature_columns).copy()
    if clean["target"].nunique() < 2:
        raise ValueError("pair training cohort has one class")
    fold_map = _endpoint_fold(clean, folds=3, seed=seed)
    groups = set(fold_map)
    best_params: dict[str, Any] = {}
    best_score = -np.inf
    for params in pair_parameter_grid(algorithm):
        scores = []
        for fold in range(3):
            validation_groups = {group for group in groups if fold_map[group] == fold}
            train_groups = groups - validation_groups
            train_mask = _rows_for_groups(clean, train_groups)
            validation_mask = _rows_for_groups(clean, validation_groups)
            train, validation = clean[train_mask], clean[validation_mask]
            if len(train) == 0 or len(validation) == 0 or train.target.nunique() < 2 or validation.target.nunique() < 2:
                continue
            model = build_pair_model(algorithm, seed + fold, params)
            model.fit(train[feature_columns].astype(float), train.target.astype(int))
            prediction = model.predict(validation[feature_columns].astype(float))
            scores.append(balanced_accuracy_score(validation.target.astype(int), prediction))
        score = float(np.mean(scores)) if scores else -np.inf
        if score > best_score:
            best_score, best_params = score, params
    model = build_pair_model(algorithm, seed, best_params)
    model.fit(clean[feature_columns].astype(float), clean.target.astype(int))
    inner_scores = []
    inner_targets = []
    for fold in range(3):
        validation_groups = {group for group in groups if fold_map[group] == fold}
        train_groups = groups - validation_groups
        train_mask = _rows_for_groups(clean, train_groups)
        validation_mask = _rows_for_groups(clean, validation_groups)
        train, validation = clean[train_mask], clean[validation_mask]
        if len(train) == 0 or len(validation) == 0 or train.target.nunique() < 2:
            continue
        inner_model = build_pair_model(algorithm, seed + fold, best_params)
        inner_model.fit(train[feature_columns].astype(float), train.target.astype(int))
        inner_scores.extend(score_vector(inner_model, validation[feature_columns].astype(float).to_numpy()).tolist())
        inner_targets.extend(validation.target.astype(int).tolist())
    threshold = _best_threshold(np.asarray(inner_targets), np.asarray(inner_scores)) if len(set(inner_targets)) == 2 else 0.5
    return model, best_params, float(best_score if np.isfinite(best_score) else 0.0), float(threshold), "grouped_inner_pair_cv"
