"""Phase 2A feature eligibility and configuration policy.

Recoverability, comparability and predictive eligibility are deliberately kept
as separate fields.  This module does not fit models, impute values or select a
winning configuration.
"""
from __future__ import annotations

from typing import Any

from feature_recovery import FEATURE_DEFINITIONS


QUALITY_FEATURES = {"timestamp_valid_ratio", "event_sequence_contiguous"}
PREDICTIVE_FEATURES = [name for name, *_ in FEATURE_DEFINITIONS if name not in QUALITY_FEATURES]

F04 = [
    "click_interval_mean_ms", "click_interval_median_ms",
    "interkey_interval_mean_ms", "interkey_interval_median_ms",
]
F08 = F04 + [
    "click_interval_sd_ms", "click_interval_cv",
    "interkey_interval_sd_ms", "interkey_interval_cv",
]
F12 = F08 + [
    "click_frequency_hz", "typing_frequency_hz", "scroll_frequency_hz",
    "session_duration_recovered_ms",
]
F16 = F12 + [
    "mouse_speed_mean_px_s", "mouse_speed_median_px_s",
    "mouse_speed_sd_px_s", "mouse_speed_p95_px_s",
]
F20 = F16 + [
    "acceleration_abs_mean_px_s2", "acceleration_abs_median_px_s2",
    "acceleration_abs_sd_px_s2", "deceleration_abs_mean_px_s2",
]
F22 = F20 + ["scroll_speed_mean_px_s", "scroll_speed_median_px_s"]
F26 = F22 + [
    "mouse_distance_px", "mouse_direction_change_mean_rad",
    "mouse_straightness", "mouse_pause_ratio",
]

CONFIGURATIONS = {
    "F04": F04,
    "F08": F08,
    "F12": F12,
    "F16": F16,
    "F20": F20,
    "F22": F22,
    "F26": F26,
    "F38": PREDICTIVE_FEATURES,
}

FEATURE_GROUPS = {
    "click_interval_sd_ms": "timing_variability", "click_interval_cv": "timing_variability",
    "interkey_interval_sd_ms": "timing_variability", "interkey_interval_cv": "timing_variability",
    "click_frequency_hz": "interaction_frequency", "typing_frequency_hz": "interaction_frequency",
    "scroll_frequency_hz": "interaction_frequency", "session_duration_recovered_ms": "interaction_frequency",
    "mouse_speed_mean_px_s": "mouse_speed", "mouse_speed_median_px_s": "mouse_speed",
    "mouse_speed_sd_px_s": "mouse_speed", "mouse_speed_p95_px_s": "mouse_speed",
    "acceleration_abs_mean_px_s2": "acceleration", "acceleration_abs_median_px_s2": "acceleration",
    "acceleration_abs_sd_px_s2": "acceleration", "deceleration_abs_mean_px_s2": "acceleration",
    "scroll_speed_mean_px_s": "scroll_speed", "scroll_speed_median_px_s": "scroll_speed",
    "mouse_distance_px": "mouse_geometry", "mouse_direction_change_mean_rad": "mouse_geometry",
    "mouse_straightness": "mouse_geometry", "mouse_pause_ratio": "mouse_geometry",
}

HUMAN_SAFE_FEATURES = set(F12)


def feature_assessment(feature: str, reliability: dict[str, Any]) -> dict[str, Any]:
    status = reliability.get("status", "UNRECOVERABLE")
    category = reliability.get("category", "unknown")
    confounding = str(reliability.get("distribution_confounding", ""))
    if feature in QUALITY_FEATURES:
        scope = "quality_only"
        human_eligible = False
        bot_eligible = False
        pair_candidate = False
        decision = "excluded_from_predictive_sets"
    elif "unknown" in confounding.lower() or feature.startswith("scroll_speed"):
        scope = "documented_collector_only"
        human_eligible = False
        bot_eligible = status != "UNRECOVERABLE"
        pair_candidate = status != "UNRECOVERABLE"
        decision = "bot_only_or_same_collector_experiment"
    elif category in {"mouse", "navigation"} or feature.startswith("mouse_"):
        scope = "within_collector_and_workflow_only"
        human_eligible = feature in HUMAN_SAFE_FEATURES
        bot_eligible = status != "UNRECOVERABLE"
        pair_candidate = status != "UNRECOVERABLE"
        decision = "conditional_due_to_collector_or_workflow_confounding"
    elif status == "CONDITIONALLY_RELIABLE":
        scope = "conditional"
        human_eligible = False
        bot_eligible = True
        pair_candidate = True
        decision = "conditional_experimental_only"
    else:
        scope = "cross_collector_candidate"
        human_eligible = status == "RELIABLE"
        bot_eligible = status == "RELIABLE"
        pair_candidate = status == "RELIABLE"
        decision = "candidate_for_controlled_ablation"
    return {
        "feature_name": feature,
        "audit_status": status,
        "comparability_scope": scope,
        "human_vs_bot_eligible": human_eligible,
        "independent_vs_coordinated_eligible": bot_eligible,
        "pair_level_candidate": pair_candidate,
        "eligibility_decision": decision,
        "quality_feature": feature in QUALITY_FEATURES,
        "feature_group": FEATURE_GROUPS.get(feature, "baseline_or_other"),
        "ground_truth_metadata_excluded": True,
        "missing_value_policy": "retain missing; no unsupported zero encoding",
    }


def build_feature_registry(reliability_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name = {row["feature_name"]: row for row in reliability_rows}
    output = []
    for name, category, definition, unit, minimum, missing_policy in FEATURE_DEFINITIONS:
        row = {
            "feature_name": name,
            "category": category,
            "mathematical_definition": definition,
            "unit": unit,
            "minimum_sample_requirements": minimum,
            "phase1_missing_value_policy": missing_policy,
        }
        row.update(feature_assessment(name, by_name.get(name, {})))
        output.append(row)
    return output


def feature_configurations() -> dict[str, Any]:
    proposed = {
        name: {
            "feature_count": len(features),
            "features": list(features),
            "quality_features_excluded": sorted(QUALITY_FEATURES),
            "proposal_status": "experimental_proposal",
        }
        for name, features in CONFIGURATIONS.items()
    }
    return {
        "quality_features_excluded_from_all_predictive_sets": sorted(QUALITY_FEATURES),
        "predictive_candidate_count": len(PREDICTIVE_FEATURES),
        "configurations": proposed,
        "track_policies": {
            "human_vs_bot": {
                "approved_configurations": ["F04", "F08", "F12"],
                "conditional_configurations": ["F16", "F20", "F26"],
                "rejected_for_now": ["F22", "F38"],
                "approved_feature_scope": "intervals, click/key frequency and recovered duration; scroll frequency is retained because human coverage is broad, but collector confounding remains",
                "decision": "CONDITIONAL_GO_EXPLORATORY_ONLY",
            },
            "independent_vs_coordinated_bot": {
                "approved_configurations": ["F04", "F08", "F12", "F16", "F20", "F22", "F26", "F38"],
                "approved_feature_scope": "same documented V3.1/V4 collector environment; evaluate coverage and missingness per configuration",
                "decision": "CONDITIONAL_GO_BOT_ONLY_DEVELOPMENT",
            },
            "pair_level_coordination": {
                "candidate_configurations": ["F04", "F08", "F12", "F16", "F20", "F22", "F26", "F38"],
                "training_status": "not performed in Phase 2A",
                "evidence_separation": "behavioural features remain separate from statistical temporal evidence",
                "decision": "DESIGN_READY_NOT_TRAINED",
            },
        },
    }
