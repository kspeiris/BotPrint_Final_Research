"""Build exhaustive Phase 3 pair tables after session partitions are defined."""
from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from pair_feature_extraction import build_pair_features


def pair_label(left: pd.Series, right: pd.Series) -> tuple[int, str]:
    same_group = (
        left.get("role") == "coordinated_bot"
        and right.get("role") == "coordinated_bot"
        and str(left.get("coordination_group_id")) == str(right.get("coordination_group_id"))
        and str(left.get("coordination_group_id")) not in {"", "nan", "None"}
    )
    if same_group:
        return 1, "same_coordination_group"
    if left.get("role") == "independent_bot" and right.get("role") == "independent_bot":
        return 0, "independent_independent_negative"
    if left.get("role") == "coordinated_bot" and right.get("role") == "coordinated_bot":
        return 0, "different_coordination_group_negative"
    return 0, "independent_coordinated_negative"


def build_pair_dataset(frame: pd.DataFrame, features: list[str], event_summaries: dict[str, dict[str, Any]], session_scores: dict[str, float] | None = None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    records = list(frame.to_dict("records"))
    scores = session_scores or {}
    for pair_index, (left, right) in enumerate(combinations(records, 2)):
        label, pair_type = pair_label(pd.Series(left), pd.Series(right))
        left_id, right_id = str(left["record_id"]), str(right["record_id"])
        extracted = build_pair_features(
            pd.Series(left), pd.Series(right), features,
            event_summaries.get(left_id) or event_summaries.get(str(left["session_id"])),
            event_summaries.get(right_id) or event_summaries.get(str(right["session_id"])),
            scores.get(left_id), scores.get(right_id),
        )
        rows.append({
            "pair_id": f"pair-{pair_index:06d}",
            "left_record_id": left_id, "right_record_id": right_id,
            "left_session_id": str(left["session_id"]), "right_session_id": str(right["session_id"]),
            "left_session_group": str(left["matched_pair_id"]), "right_session_group": str(right["matched_pair_id"]),
            "left_role": left["role"], "right_role": right["role"],
            "left_coordination_group_id": left.get("coordination_group_id"), "right_coordination_group_id": right.get("coordination_group_id"),
            "same_run": bool(str(left.get("run_id")) == str(right.get("run_id"))),
            "target": label, "pair_type": pair_type,
            **extracted,
        })
    return pd.DataFrame(rows)


def pair_cohort_summary(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "sessions": int(len(frame)),
        "matched_groups": int(frame["matched_pair_id"].nunique()),
        "coordination_groups": int(frame["coordination_group_id"].nunique()),
        "role_counts": frame["role"].value_counts().to_dict(),
        "group_sizes": frame.groupby("coordination_group_id").size().value_counts().to_dict(),
    }
