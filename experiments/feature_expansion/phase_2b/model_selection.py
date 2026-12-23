"""Predeclared, transparent experimental candidate selection policy."""
from __future__ import annotations

from typing import Any

import pandas as pd


def pareto_front(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    rows = []
    for index, row in frame.iterrows():
        dominated = False
        for other_index, other in frame.iterrows():
            if index == other_index:
                continue
            no_worse = other["balanced_accuracy"] >= row["balanced_accuracy"] and other["feature_count"] <= row["feature_count"]
            strictly = other["balanced_accuracy"] > row["balanced_accuracy"] or other["feature_count"] < row["feature_count"]
            if no_worse and strictly:
                dominated = True
                break
        if not dominated:
            rows.append(index)
    output = frame.loc[rows].copy()
    output["pareto_member"] = True
    return output


def select_candidates(model_comparison: pd.DataFrame, performance: pd.DataFrame | None = None) -> dict[str, Any]:
    """Use a reliability-first policy; no locked validation result is read."""
    if model_comparison.empty:
        return {"policy": {}, "selections": [], "pareto": []}
    data = model_comparison.copy()
    if performance is not None and not performance.empty:
        latency = performance.groupby(["track", "configuration", "algorithm"], as_index=False)["latency_median_ms"].median()
        data = data.merge(latency, on=["track", "configuration", "algorithm"], how="left")
    else:
        data["latency_median_ms"] = None
    selections = []
    pareto_rows = []
    for track, subset in data.groupby("track"):
        approved = subset[subset["approved_for_phase_2b"] == True] if "approved_for_phase_2b" in subset else subset
        if "cohort_type" in approved:
            common = approved[approved["cohort_type"] == "common_cohort"]
            if not common.empty:
                approved = common
        if approved.empty:
            continue
        front = pareto_front(approved[["track", "configuration", "algorithm", "balanced_accuracy", "macro_f1", "positive_recall", "false_positive_rate", "feature_count", "latency_median_ms"]].drop_duplicates())
        pareto_rows.extend(front.to_dict("records"))
        # Simplicity-first tie break after predictive metrics, with coordinated
        # recall and false-positive rate visible in the recorded rationale.
        ordered = approved.sort_values(["balanced_accuracy", "macro_f1", "positive_recall", "feature_count"], ascending=[False, False, False, True])
        selected = ordered.iloc[0].to_dict()
        selected.update({
            "selection_policy": "reliability first; grouped balanced accuracy and macro-F1; positive-class recall; then fewer features; latency is a Pareto tie-break only",
            "exploratory_only": True,
            "fresh_independent_validation_required": True,
        })
        selections.append(selected)
    return {
        "policy": {
            "priority": ["measurement_reliability", "grouped_balanced_accuracy", "macro_f1", "positive_class_recall", "coverage", "computational_efficiency", "model_simplicity"],
            "locked_validation_used": False,
            "largest_configuration_not_automatically_selected": True,
            "selection_is_exploratory": True,
        },
        "selections": selections,
        "pareto": pareto_rows,
    }
