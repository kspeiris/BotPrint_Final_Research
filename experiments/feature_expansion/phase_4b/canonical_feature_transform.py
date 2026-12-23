"""Canonical Phase 4B.1 pair-feature contracts.

This module is the single train/serve implementation for the three experimental
representations. Candidate A deliberately preserves the Phase 3 semantics:
the pair table was built from all 38 F38 session measurements and only then
selected the 42 columns labelled as the F12 model input. Candidate B is the
corrected, genuinely F12-only representation. Candidate C is the symmetric
12-dimensional absolute-difference representation.

The module does not fit a model and does not access validation data.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


F12 = [
    "click_interval_mean_ms", "click_interval_median_ms",
    "interkey_interval_mean_ms", "interkey_interval_median_ms",
    "click_interval_sd_ms", "click_interval_cv",
    "interkey_interval_sd_ms", "interkey_interval_cv",
    "click_frequency_hz", "typing_frequency_hz", "scroll_frequency_hz",
    "session_duration_recovered_ms",
]

F38 = [
    "mouse_speed_mean_px_s", "mouse_speed_median_px_s", "mouse_speed_sd_px_s",
    "mouse_speed_p95_px_s", "mouse_distance_px",
    "mouse_direction_change_mean_rad", "mouse_direction_change_sd_rad",
    "mouse_straightness", "mouse_pause_count", "mouse_pause_ratio",
    "acceleration_abs_mean_px_s2", "acceleration_abs_median_px_s2",
    "acceleration_abs_sd_px_s2", "deceleration_abs_mean_px_s2",
    "scroll_delta_abs_mean_raw", "scroll_delta_abs_sd_raw",
    "scroll_direction_change_count", "scroll_frequency_hz",
    "scroll_speed_mean_px_s", "scroll_speed_median_px_s",
    "click_frequency_hz", "click_interval_mean_ms", "click_interval_median_ms",
    "click_interval_sd_ms", "click_interval_cv", "typing_frequency_hz",
    "interkey_interval_mean_ms", "interkey_interval_median_ms",
    "interkey_interval_sd_ms", "interkey_interval_cv",
    "navigation_transition_count", "unique_page_count", "page_dwell_mean_ms",
    "page_dwell_sd_ms", "idle_mean_ms", "idle_p95_ms",
    "session_duration_recovered_ms", "event_type_entropy",
]

# These memberships mirror pair_feature_extraction.FEATURE_GROUPS. Lists are
# intentional: their order is part of the contract registry and audit trail.
GROUP_MEMBERS = {
    "timing_similarity": [
        "click_interval_mean_ms", "click_interval_median_ms",
        "click_interval_sd_ms", "click_interval_cv",
        "interkey_interval_mean_ms", "interkey_interval_median_ms",
        "interkey_interval_sd_ms", "interkey_interval_cv",
    ],
    "interaction_frequency_similarity": [
        "click_frequency_hz", "typing_frequency_hz", "scroll_frequency_hz",
        "session_duration_recovered_ms",
    ],
    "scroll_similarity": [
        "scroll_delta_abs_mean_raw", "scroll_delta_abs_sd_raw",
        "scroll_direction_change_count", "scroll_frequency_hz",
        "scroll_speed_mean_px_s", "scroll_speed_median_px_s",
    ],
}


def _full_names(source: Sequence[str]) -> list[str]:
    names = [f"{prefix}__{feature}" for feature in source for prefix in (
        "abs_diff", "relative_diff", "pair_mean"
    )]
    names.extend(["euclidean_distance", "manhattan_distance", "cosine_similarity"])
    names.extend(name for name, members in GROUP_MEMBERS.items()
                 if any(feature in source for feature in members))
    return names


def input_names(source: Sequence[str], representation: str = "full") -> list[str]:
    """Return the deterministic output ordering for a source representation."""
    source = list(source)
    if representation == "minimal_abs":
        if source != F12:
            raise ValueError("minimal_abs is defined only for the ordered F12 source")
        return [f"abs_diff__{feature}" for feature in F12]
    if representation != "full":
        raise ValueError(f"unknown pair representation: {representation}")
    return _full_names(source)


# The Phase 3 frozen artefact has this exact order. Keep it explicit so a
# reordered source configuration cannot silently change the frozen input.
A_MODEL_INPUTS = input_names(F12, "full")


def _contract(
    candidate: str,
    source_features: Sequence[str],
    representation: str,
    pair_inputs: Sequence[str],
    aggregate_source_members: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    return {
        "contract_id": f"botprint.phase4b1.{candidate.lower()}",
        "version": "4B.1",
        "candidate": candidate,
        "session_source_features": list(source_features),
        "pair_representation": representation,
        "pair_inputs": list(pair_inputs),
        "aggregate_source_members": {
            key: list(value) for key, value in aggregate_source_members.items()
        },
        "formulas": {
            "abs_diff": "abs(left - right)",
            "relative_diff": "abs_diff / (abs(left) + abs(right)); 0 when denominator is zero",
            "pair_mean": "(left + right) / 2",
            "euclidean_distance": "L2 norm of left-right over the contract source vector",
            "manhattan_distance": "L1 norm of left-right over the contract source vector",
            "cosine_similarity": "dot(left,right) / (norm(left) * norm(right))",
            "group_similarity": "1 / (1 + mean(relative_diff) over available group members)",
        },
        "missing_value_policy": {
            "source": "no imputation; non-finite endpoint measurements propagate to dependent pair fields",
            "aggregate": "available finite members only; NaN when no member is available",
            "model_eligibility": "all declared pair inputs must be finite",
        },
        "units": {
            "intervals_and_duration": "ms",
            "frequencies": "Hz",
            "distance_and_pair_mean": "source feature units",
            "relative_and_similarity": "unitless",
        },
        "numeric_dtype": "float64",
        "scaling": "StandardScaler fitted inside each development training fold; no scaling in the transform contract",
    }


CONTRACTS: dict[str, dict[str, Any]] = {
    "A": _contract(
        "A_F38_restored", F38, "phase3_f12_selection_from_f38",
        A_MODEL_INPUTS, {name: members for name, members in GROUP_MEMBERS.items()},
    ),
    "B": _contract(
        "B_genuine_F12", F12, "full_symmetric_f12",
        input_names(F12, "full"), {
            name: [feature for feature in members if feature in F12]
            for name, members in GROUP_MEMBERS.items()
        },
    ),
    "C": _contract(
        "C_minimal_abs", F12, "symmetric_absolute_difference_f12",
        input_names(F12, "minimal_abs"), {},
    ),
}


def contract_hash(contract: Mapping[str, Any]) -> str:
    """Hash a contract without relying on dictionary insertion order."""
    payload = json.dumps(
        dict(contract), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def contracts_with_hashes() -> dict[str, dict[str, Any]]:
    result = {}
    for key, contract in CONTRACTS.items():
        item = json.loads(json.dumps(contract))
        item["contract_sha256"] = contract_hash(item)
        result[key] = item
    return result


def validate_source_contract(
    left: Mapping[str, Any], right: Mapping[str, Any], contract: Mapping[str, Any]
) -> None:
    """Reject absent source columns, while allowing observed missing values."""
    required = list(contract["session_source_features"])
    missing_left = [name for name in required if name not in left]
    missing_right = [name for name in required if name not in right]
    if missing_left or missing_right:
        raise ValueError(
            "incompatible feature contract: missing source columns "
            f"left={missing_left} right={missing_right}"
        )


def _value(row: Mapping[str, Any], feature: str) -> float | None:
    try:
        value = float(row[feature])
    except (KeyError, TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _transform_all(
    left: Mapping[str, Any], right: Mapping[str, Any], source: Sequence[str],
    aggregate_source_members: Mapping[str, Sequence[str]],
) -> dict[str, float]:
    values: list[tuple[str, float, float, float, float]] = []
    output: dict[str, float] = {}
    for feature in source:
        a, b = _value(left, feature), _value(right, feature)
        if a is None or b is None:
            output[f"abs_diff__{feature}"] = np.nan
            output[f"relative_diff__{feature}"] = np.nan
            output[f"pair_mean__{feature}"] = np.nan
            continue
        absolute = abs(a - b)
        denominator = abs(a) + abs(b)
        relative = absolute / denominator if denominator > 0 else 0.0
        output[f"abs_diff__{feature}"] = absolute
        output[f"relative_diff__{feature}"] = relative
        output[f"pair_mean__{feature}"] = (a + b) / 2.0
        values.append((feature, a, b, absolute, relative))

    left_values = np.asarray([item[1] for item in values], dtype=np.float64)
    right_values = np.asarray([item[2] for item in values], dtype=np.float64)
    output["euclidean_distance"] = (
        float(np.linalg.norm(left_values - right_values)) if len(values) else np.nan
    )
    output["manhattan_distance"] = (
        float(np.abs(left_values - right_values).sum()) if len(values) else np.nan
    )
    denominator = np.linalg.norm(left_values) * np.linalg.norm(right_values)
    output["cosine_similarity"] = (
        float(np.dot(left_values, right_values) / denominator)
        if denominator > 0 else np.nan
    )
    for name, members in aggregate_source_members.items():
        relative_values = [item[4] for item in values if item[0] in members]
        output[name] = (
            1.0 / (1.0 + float(np.mean(relative_values)))
            if relative_values else np.nan
        )
    return output


def transform_pair(
    left: Mapping[str, Any], right: Mapping[str, Any],
    contract: Mapping[str, Any] | str,
) -> dict[str, float]:
    """Transform one endpoint pair using the selected canonical contract."""
    if isinstance(contract, str):
        try:
            contract = CONTRACTS[contract]
        except KeyError as exc:
            raise ValueError(f"unknown contract key: {contract}") from exc
    validate_source_contract(left, right, contract)
    all_values = _transform_all(
        left, right, contract["session_source_features"],
        contract["aggregate_source_members"],
    )
    return {name: all_values.get(name, np.nan) for name in contract["pair_inputs"]}


def transform(
    left: Mapping[str, Any], right: Mapping[str, Any], source: Sequence[str] | None = None,
    representation: str = "full",
) -> dict[str, float]:
    """Compatibility wrapper for the old partial runner.

    New code should call :func:`transform_pair` with an explicit contract. The
    wrapper uses the correct group membership for the supplied source and is
    retained so old audit scripts fail loudly only on absent source columns.
    """
    source = list(source or F12)
    members = {
        name: [feature for feature in values if feature in source]
        for name, values in GROUP_MEMBERS.items()
    }
    contract = {
        "session_source_features": source,
        "aggregate_source_members": members,
        "pair_inputs": input_names(source, representation),
    }
    return transform_pair(left, right, contract)


def guarded_predict(
    model: Any, supplied_contract_hash: str, required_contract_hash: str, matrix: Any,
    threshold: float | None = None,
) -> dict[str, np.ndarray] | np.ndarray:
    """Run inference only when the feature contract matches.

    The returned score always indexes class ``1`` explicitly; it never assumes
    that the positive class happens to be column one.
    """
    if supplied_contract_hash != required_contract_hash:
        raise ValueError("feature contract hash mismatch")
    classes = np.asarray(model.classes_)
    if 1 not in classes:
        raise ValueError("model has no class 1 probability")
    positive_index = int(np.flatnonzero(classes == 1)[0])
    probabilities = model.predict_proba(matrix)[:, positive_index]
    if threshold is None:
        return probabilities
    return {"probability": probabilities, "prediction": probabilities >= float(threshold)}


__all__ = [
    "F12", "F38", "GROUP_MEMBERS", "A_MODEL_INPUTS", "CONTRACTS",
    "contracts_with_hashes", "contract_hash", "input_names", "transform",
    "transform_pair", "validate_source_contract", "guarded_predict",
]
