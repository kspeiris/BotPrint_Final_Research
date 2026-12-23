"""Small, leakage-controlled evidence-fusion helpers for Phase 3."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def weighted_evidence(behavior: np.ndarray, temporal: np.ndarray, session: np.ndarray | None = None, weights: tuple[float, float, float] = (0.5, 0.4, 0.1)) -> np.ndarray:
    """Return a bounded score; NaN temporal/session evidence is not zero evidence."""
    b = np.asarray(behavior, dtype=float)
    t = np.asarray(temporal, dtype=float)
    s = np.asarray(session, dtype=float) if session is not None else np.full_like(b, np.nan)
    parts, active_weights = [], []
    for values, weight in ((b, weights[0]), (t, weights[1]), (s, weights[2])):
        if np.isfinite(values).all():
            parts.append(values)
            active_weights.append(weight)
    if not parts:
        return np.full(len(b), np.nan)
    result = np.average(np.vstack(parts), axis=0, weights=active_weights)
    return np.clip(result, 0.0, 1.0)


def fit_logistic_fusion(x: np.ndarray, y: np.ndarray, seed: int = 20261222) -> Pipeline:
    """Fit fusion only on a training partition; callers must supply inner-fold data."""
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed, C=1.0)),
    ])
    model.fit(np.asarray(x, dtype=float), np.asarray(y, dtype=int))
    return model


def fusion_metadata(weights: tuple[float, float, float], threshold: float, eligible_only: bool = True) -> dict[str, Any]:
    return {"weights": list(weights), "threshold": float(threshold), "temporal_eligibility_required": bool(eligible_only), "tuning_scope": "grouped_inner_development_only"}
