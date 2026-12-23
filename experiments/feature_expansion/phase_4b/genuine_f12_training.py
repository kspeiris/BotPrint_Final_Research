"""Candidate B training primitives for Phase 4B.2.

Only the verified canonical Candidate B matrix may be passed to these helpers.
The scaler is part of the pipeline and is fitted only by the caller's training
partition.
"""
from __future__ import annotations

from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from canonical_feature_transform import CONTRACTS

CONTRACT_KEY = "B"
CONTRACT_HASH = None  # resolved from canonical_feature_transform at runtime


def build_pipeline(C: float, class_weight: str | None, seed: int) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            C=float(C), class_weight=class_weight, max_iter=2000,
            random_state=int(seed), solver="lbfgs",
        )),
    ])


def candidate_contract() -> dict[str, Any]:
    return CONTRACTS[CONTRACT_KEY]


def fit_pipeline(X, y, C: float, class_weight: str | None, seed: int) -> Pipeline:
    model = build_pipeline(C, class_weight, seed)
    model.fit(X, y)
    return model
