"""Diagnostic analyses for collector, batch and feature confounding."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def summarize_confounds(frame: pd.DataFrame, feature_names: list[str]) -> dict[str, Any]:
    output: dict[str, Any] = {
        "participant_identity_available": False,
        "collector_target_is_diagnostic_only": True,
        "feature_metadata_not_used_as_bot_classifier_input": True,
        "collector_distribution": frame["collector_version"].value_counts(dropna=False).to_dict(),
        "batch_distribution": frame["batch_id"].value_counts(dropna=False).to_dict(),
        "role_by_collector": pd.crosstab(frame["collector_version"], frame["role"]).to_dict(),
        "feature_distributions_by_collector": {},
        "collector_predictability": None,
    }
    for feature in feature_names:
        if feature not in frame:
            continue
        values = frame.groupby("collector_version")[feature].agg(["count", "mean", "std", "median"]).replace({np.nan: None})
        output["feature_distributions_by_collector"][feature] = values.to_dict("index")
    collectors = frame["collector_version"].dropna().unique().tolist()
    if len(collectors) == 2:
        data = frame.dropna(subset=feature_names).copy()
        y = data["collector_version"].map({collectors[0]: 0, collectors[1]: 1}).to_numpy()
        groups = data["batch_id"].astype(str).to_numpy()
        if len(data) >= 10 and len(set(y)) == 2 and len(set(groups)) >= 2:
            n_splits = min(3, len(set(groups)), int(np.bincount(y).min()))
            if n_splits >= 2:
                model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=20261222))
                cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=20261222)
                scores = cross_val_score(model, data[feature_names].astype(float), y, groups=groups, cv=cv, scoring="balanced_accuracy")
                output["collector_predictability"] = {"n": len(data), "folds": n_splits, "balanced_accuracy_mean": float(scores.mean()), "balanced_accuracy_sd": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0, "interpretation": "diagnostic evidence of collector separability; not a bot-classifier result"}
    return output
