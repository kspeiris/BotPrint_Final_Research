"""Common-cohort and feature-group contribution definitions for Phase 2B."""
from __future__ import annotations

from typing import Any

from feature_eligibility import CONFIGURATIONS


FEATURE_GROUPS = {
    "interval_variability": ["click_interval_sd_ms", "click_interval_cv", "interkey_interval_sd_ms", "interkey_interval_cv"],
    "interaction_frequency": ["click_frequency_hz", "typing_frequency_hz", "scroll_frequency_hz", "session_duration_recovered_ms"],
    "mouse_speed": ["mouse_speed_mean_px_s", "mouse_speed_median_px_s", "mouse_speed_sd_px_s", "mouse_speed_p95_px_s"],
    "acceleration": ["acceleration_abs_mean_px_s2", "acceleration_abs_median_px_s2", "acceleration_abs_sd_px_s2", "deceleration_abs_mean_px_s2"],
    "scroll_speed": ["scroll_speed_mean_px_s", "scroll_speed_median_px_s"],
    "mouse_geometry": ["mouse_distance_px", "mouse_direction_change_mean_rad", "mouse_straightness", "mouse_pause_ratio"],
    "scrolling": ["scroll_delta_abs_mean_raw", "scroll_delta_abs_sd_raw", "scroll_direction_change_count", "scroll_frequency_hz", "scroll_speed_mean_px_s", "scroll_speed_median_px_s"],
}


def common_cohort_ids(frame, feature_names: list[str]) -> set[str]:
    data = frame.dropna(subset=feature_names)
    return set(data["record_id"].astype(str))


def group_experiments() -> dict[str, dict[str, Any]]:
    f04 = list(CONFIGURATIONS["F04"])
    f38 = list(CONFIGURATIONS["F38"])
    output = {}
    for name, additions in FEATURE_GROUPS.items():
        if name == "interval_variability":
            features = list(CONFIGURATIONS["F08"])
        elif name == "interaction_frequency":
            features = f04 + additions
        else:
            features = f04 + additions
        output[f"F04_plus_{name}"] = {"base": "F04", "addition": name, "features": features}
    output["F38_minus_mouse_speed"] = {"base": "F38", "removal": "mouse_speed", "features": [item for item in f38 if item not in FEATURE_GROUPS["mouse_speed"]]}
    output["F38_minus_acceleration"] = {"base": "F38", "removal": "acceleration", "features": [item for item in f38 if item not in FEATURE_GROUPS["acceleration"]]}
    output["F38_minus_scrolling"] = {"base": "F38", "removal": "scrolling", "features": [item for item in f38 if item not in FEATURE_GROUPS["scrolling"]]}
    return output
