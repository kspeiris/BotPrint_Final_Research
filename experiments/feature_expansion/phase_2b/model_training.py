"""Fold-local experimental model construction for Phase 2B."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


SEED = 20261222
ALGORITHM_NAMES = [
    "dummy",
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "linear_svm",
    "rbf_svm",
    "hist_gradient_boosting",
]


def build_pipeline(name: str, seed: int = SEED) -> Pipeline:
    if name == "dummy":
        estimator = DummyClassifier(strategy="prior")
        return Pipeline([(name, estimator)])
    if name == "logistic_regression":
        estimator = LogisticRegression(class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=seed)
        return Pipeline([("scaler", StandardScaler()), (name, estimator)])
    if name == "decision_tree":
        estimator = DecisionTreeClassifier(class_weight="balanced", random_state=seed)
        return Pipeline([(name, estimator)])
    if name == "random_forest":
        estimator = RandomForestClassifier(class_weight="balanced", n_jobs=1, random_state=seed)
        return Pipeline([(name, estimator)])
    if name == "extra_trees":
        estimator = ExtraTreesClassifier(class_weight="balanced", n_jobs=1, random_state=seed)
        return Pipeline([(name, estimator)])
    if name == "linear_svm":
        estimator = SVC(kernel="linear", class_weight="balanced", probability=False, random_state=seed)
        return Pipeline([("scaler", StandardScaler()), (name, estimator)])
    if name == "rbf_svm":
        estimator = SVC(kernel="rbf", class_weight="balanced", probability=False, random_state=seed)
        return Pipeline([("scaler", StandardScaler()), (name, estimator)])
    if name == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(random_state=seed, max_iter=150, early_stopping=False)
        return Pipeline([(name, estimator)])
    raise ValueError(f"Unknown algorithm: {name}")


def parameter_grid(name: str) -> dict[str, list[Any]]:
    if name == "dummy":
        return {}
    if name == "logistic_regression":
        return {"logistic_regression__C": [0.1, 1.0, 10.0]}
    if name == "decision_tree":
        return {"decision_tree__max_depth": [3, 6, None], "decision_tree__min_samples_leaf": [1, 3]}
    if name == "random_forest":
        return {"random_forest__n_estimators": [100], "random_forest__max_depth": [4, 8], "random_forest__min_samples_leaf": [1, 2]}
    if name == "extra_trees":
        return {"extra_trees__n_estimators": [100], "extra_trees__max_depth": [4, 8], "extra_trees__min_samples_leaf": [1, 2]}
    if name == "linear_svm":
        return {"linear_svm__C": [0.1, 1.0, 10.0]}
    if name == "rbf_svm":
        return {"rbf_svm__C": [1.0, 10.0], "rbf_svm__gamma": ["scale", 0.1]}
    if name == "hist_gradient_boosting":
        return {"hist_gradient_boosting__learning_rate": [0.05, 0.1], "hist_gradient_boosting__max_leaf_nodes": [7, 15]}
    raise ValueError(f"Unknown algorithm: {name}")


def fit_with_inner_cv(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    inner_splits: int = 3,
    seed: int = SEED,
) -> tuple[Pipeline, dict[str, Any], float | None, str | None]:
    """Fit an algorithm with inner grouped tuning only on the outer train fold."""
    pipeline = build_pipeline(name, seed)
    grid = parameter_grid(name)
    unique_groups = len(set(groups.tolist()))
    class_counts = np.bincount(y_train.astype(int)) if len(y_train) else np.array([])
    viable_splits = min(inner_splits, unique_groups, int(class_counts.min()) if len(class_counts) else 0)
    if not grid or viable_splits < 2:
        pipeline.fit(x_train, y_train)
        return pipeline, {}, None, "inner_search_skipped_insufficient_groups_or_classes"
    cv = StratifiedGroupKFold(n_splits=viable_splits, shuffle=True, random_state=seed)
    search = GridSearchCV(
        pipeline,
        grid,
        scoring="balanced_accuracy",
        cv=cv,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    try:
        search.fit(x_train, y_train, groups=groups)
        return search.best_estimator_, dict(search.best_params_), float(search.best_score_), None
    except Exception as exc:  # A model can be unsupported for a small fold.
        pipeline.fit(x_train, y_train)
        return pipeline, {}, None, f"inner_search_fallback:{type(exc).__name__}"


def score_vector(model: Pipeline, x: np.ndarray) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(x)
        if probability.ndim == 2 and probability.shape[1] >= 2:
            return probability[:, 1]
    if hasattr(model, "decision_function"):
        value = model.decision_function(x)
        value = np.asarray(value)
        if value.ndim == 1:
            return value
        if value.shape[1] >= 2:
            return value[:, 1]
    return None
