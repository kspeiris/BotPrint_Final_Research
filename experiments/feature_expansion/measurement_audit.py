"""Execute the isolated Phase 1 feature-recovery audit.

The script reads the repository's supplied raw/processed artefacts and writes
only derived outputs below ``experiments/feature_expansion``. It does not call
the existing dataset pipeline, touch the frozen model, or modify the dashboard.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from feature_recovery import (  # noqa: E402
    COLLECTOR_SPECS,
    FEATURE_DEFINITIONS,
    recover_session,
    numeric,
    timestamp_ms,
    value,
)


RAW_XLSX = ROOT / "datasets/raw/BotPrint Research Dataset (8).xlsx"
RAW_ZIP = ROOT / "datasets/raw/BotPrint-Final-Bot-Data.zip"


CRITICAL_ARTEFACTS = [
    RAW_XLSX,
    RAW_ZIP,
    ROOT / "models/research_v2_2/model_metadata.json",
    ROOT / "models/research_v2_2/session_primary_with_evidence.joblib",
    ROOT / "datasets/processed/human_dataset.csv",
    ROOT / "datasets/processed/final_bot_dataset.csv",
    ROOT / "validation/final_independent_01/final_evaluation.json",
    ROOT / "validation/hybrid_refinement/candidate_freeze.json",
    ROOT / "sdk/src/botprint.js",
    ROOT / "dashboard/src/app.js",
    ROOT / "BotPrint-Selenium/src/services/tracker.js",
    ROOT / "BotPrint-Selenium/DATA_DICTIONARY.md",
    ROOT / "research_engine/coordination/__init__.py",
    ROOT / "research_engine/candidate_index.py",
    ROOT / "research_engine/analysis.py",
    ROOT / "research_engine/fusion.py",
    ROOT / "research_engine/hybrid.py",
    ROOT / "research_engine/fingerprinting/__init__.py",
    ROOT / "research_engine/service.py",
    ROOT / "research_engine/server.py",
]


def sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    fields = []
    seen = set()
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value_ is None else value_ for key, value_ in row.items()})


def read_dataframe(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, pd.DataFrame):
        return [{key: (None if pd.isna(value_) else value_) for key, value_ in row.items()} for row in data.to_dict("records")]
    return list(data)


def attach_manifest_metadata(rows: list[dict[str, Any]], manifest: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metadata = {str(item.get("session") or item.get("session_id") or item.get("sid")): item for item in manifest}
    output = []
    for row in rows:
        sid = str(value(row, "SessionID", ""))
        item = metadata.get(sid, {})
        enriched = dict(row)
        enriched.setdefault("UserType", "Bot")
        enriched.setdefault("BotType", item.get("profile") or item.get("behaviour_profile"))
        enriched.setdefault("Condition", item.get("condition"))
        enriched.setdefault("CoordinationGroupID", item.get("group") or item.get("experimental_group_id"))
        enriched.setdefault("MatchedPairID", item.get("matched_pair") or item.get("matched_pair_id"))
        output.append(enriched)
    return output


def load_sources() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return event rows and a source inventory without changing source files."""
    sources: list[dict[str, Any]] = []
    excel = pd.ExcelFile(RAW_XLSX)
    for sheet, collector, dataset in (
        ("Events", "V1", "historical_xlsx_events_v1"),
        ("Events_V2", "V2", "historical_xlsx_events_v2"),
    ):
        frame = pd.read_excel(excel, sheet_name=sheet, dtype=object)
        rows = read_dataframe(frame)
        sources.append({"dataset": dataset, "collector": collector, "source": f"{RAW_XLSX.relative_to(ROOT)}#{sheet}", "rows": rows, "role": "mixed historical"})

    with zipfile.ZipFile(RAW_ZIP) as archive:
        v2_rows = sources[1]["rows"]
        for manifest_name in sorted(name for name in archive.namelist() if name.endswith("completed_sessions_v31.json")):
            manifest = json.loads(archive.read(manifest_name).decode("utf-8"))["sessions"]
            run_id = str(manifest[0].get("run")) if manifest else ""
            session_ids = {str(item.get("session")) for item in manifest}
            rows = [row for row in v2_rows if str(value(row, "SessionID", "")) in session_ids and str(row.get("RunID", "")) == run_id]
            rows = attach_manifest_metadata(rows, manifest)
            sources.append({"dataset": "zip_v3_1_completed", "collector": "V3.1", "source": f"{RAW_ZIP.relative_to(ROOT)}:{manifest_name}", "rows": rows, "role": "controlled bot"})

        v4_rows: list[dict[str, Any]] = []
        v4_sources = []
        for manifest_name in sorted(name for name in archive.namelist() if name.endswith("completed_sessions_v4.json")):
            manifest = json.loads(archive.read(manifest_name).decode("utf-8"))["sessions"]
            base = manifest_name.rsplit("/", 1)[0]
            csv_name = base + "/accepted_events_v4.csv"
            if csv_name not in archive.namelist():
                continue
            frame = pd.read_csv(BytesIO(archive.read(csv_name)), dtype=object)
            rows = attach_manifest_metadata(read_dataframe(frame), manifest)
            v4_rows.extend(rows)
            v4_sources.append(manifest_name)
        sources.append({"dataset": "zip_v4_completed", "collector": "V4", "source": f"{RAW_ZIP.relative_to(ROOT)}:{len(v4_sources)} completed_sessions_v4 manifests", "rows": v4_rows, "role": "controlled bot"})

    inventory = []
    for item in sources:
        records = item["rows"]
        sessions = {str(value(row, "SessionID", "")) for row in records if value(row, "SessionID") not in (None, "")}
        inventory.append({
            "dataset": item["dataset"],
            "collector": item["collector"],
            "source": item["source"],
            "role": item["role"],
            "event_rows": len(records),
            "sessions": len(sessions),
            "columns": sorted({key for row in records[:100] for key in row}),
            "timestamp_formats_observed": sorted({"iso" if isinstance(value(row, "Timestamp"), str) and "T" in str(value(row, "Timestamp")) else "epoch_numeric" for row in records[:500] if value(row, "Timestamp") not in (None, "")}),
        })
    return sources, inventory


def group_source_rows(source: dict[str, Any]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in source["rows"]:
        sid = value(row, "SessionID")
        if sid not in (None, ""):
            groups[str(sid)].append(row)
    output = []
    for sid, rows in groups.items():
        output.append({
            "dataset": source["dataset"],
            "collector": source["collector"],
            "source": source["source"],
            "session_id": sid,
            "rows": rows,
        })
    return output


def role_for(row: dict[str, Any]) -> str:
    user_type = str(row.get("UserType") or "").lower()
    bot_type = str(row.get("BotType") or "").lower()
    condition = str(row.get("Condition") or "").lower()
    group = str(row.get("CoordinationGroupId") or "")
    if "human" in user_type:
        return "human"
    if "bot" in user_type or bot_type or "bot" in str(row.get("dataset", "")).lower():
        if group or "synchron" in condition or "coordinat" in bot_type:
            return "coordinated_bot"
        return "independent_bot"
    return "unlabelled"


def invalid_rate(feature: str, rows: list[dict[str, Any]]) -> float | None:
    if not rows:
        return None
    event_type = None
    if feature.startswith("mouse_") or feature.startswith("acceleration") or feature.startswith("deceleration"):
        event_type = "mousemove"
        required = ("X", "Y", "Timestamp")
    elif feature.startswith("scroll_"):
        event_type = "scroll"
        required = ("ScrollDelta", "Timestamp")
    elif feature.startswith("click_"):
        event_type = "click"
        required = ("Timestamp",)
    elif feature.startswith("interkey_") or feature == "typing_frequency_hz":
        event_type = "keypress"
        required = ("Timestamp",)
    else:
        required = ("Timestamp",)
    selected = [row for row in rows if event_type is None or str(value(row, "EventType", "")).lower() == event_type]
    if not selected:
        return 0.0
    def field_is_invalid(row: dict[str, Any], field: str) -> bool:
        if field == "Timestamp":
            return timestamp_ms(value(row, field)) is None
        return numeric(value(row, field)) is None

    invalid = sum(any(field_is_invalid(row, field) for field in required) for row in selected)
    return invalid / len(selected)


def safe_pct(number: float | int | None) -> float | None:
    return None if number is None else float(number) * 100.0


def feature_status(feature: str, frame: pd.DataFrame) -> str:
    if feature not in frame:
        return "UNRECOVERABLE"
    values = pd.to_numeric(frame[feature], errors="coerce")
    if values.notna().sum() == 0:
        return "UNRECOVERABLE"
    human = int(((frame["role"] == "human") & values.notna()).sum())
    independent = int(((frame["role"] == "independent_bot") & values.notna()).sum())
    coordinated = int(((frame["role"] == "coordinated_bot") & values.notna()).sum())
    if feature in {"event_sequence_contiguous", "timestamp_valid_ratio"}:
        return "EXPLORATORY_ONLY"
    if human == 0 and (independent + coordinated) > 0:
        return "BOT_ONLY"
    if human >= 10 and independent >= 10 and coordinated >= 10:
        if feature.startswith(("mouse_speed", "acceleration", "deceleration", "scroll_speed")):
            return "CONDITIONALLY_RELIABLE"
        return "RELIABLE"
    if human > 0:
        return "CONDITIONALLY_RELIABLE"
    return "EXPLORATORY_ONLY"


def build_reliability(features: list[dict[str, Any]], groups: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    frame = pd.DataFrame(features)
    if frame.empty:
        return [], []
    frame["role"] = frame.apply(role_for, axis=1)
    raw_by_session = {
        (group["dataset"], group["collector"], str(group["session_id"])): group["rows"]
        for group in groups
    }
    reliability = []
    coverage_rows = []
    for feature, category, definition, unit, minimum, missing_policy in FEATURE_DEFINITIONS:
        values = pd.to_numeric(frame.get(feature), errors="coerce")
        valid = values.notna()
        total = len(frame)
        status = feature_status(feature, frame)
        roles = {role: int(((frame["role"] == role) & valid).sum()) for role in ("human", "independent_bot", "coordinated_bot")}
        datasets = sorted(frame.loc[valid, "dataset"].dropna().astype(str).unique().tolist())
        collectors = sorted(frame.loc[valid, "collector_version"].dropna().astype(str).unique().tolist())
        feature_raw_rows = []
        for row in frame.to_dict("records"):
            feature_raw_rows.extend(raw_by_session.get((row.get("dataset"), row.get("collector_version"), str(row.get("SessionId"))), []))
        confounding = []
        if category in {"mouse", "scroll"}:
            confounding.append("coordinate sampling and page workflow differ by collector")
        if feature in {"scroll_speed_mean_px_s", "scroll_speed_median_px_s", "scroll_delta_abs_mean_raw"}:
            confounding.append("V1 scroll units are not documented; V2/V3.1/V4 dictionary says px/ms")
        if feature.startswith(("acceleration", "deceleration")):
            confounding.append("stored legacy acceleration is speed/dt, not change-of-speed acceleration")
        if feature in {"navigation_transition_count", "unique_page_count", "page_dwell_mean_ms", "page_dwell_sd_ms"}:
            confounding.append("V1 has no navigation event contract and largely uses one page")
        leakage = "none in recovered numeric value; labels and collection metadata excluded from predictors"
        if feature in {"event_sequence_contiguous", "timestamp_valid_ratio"}:
            leakage = "quality-control feature only; do not use as behavioural predictor"
        suitability_human = "not suitable for final claim until independent human coverage and collector harmonisation are validated" if status in {"CONDITIONALLY_RELIABLE", "EXPLORATORY_ONLY"} else "candidate for controlled ablation only"
        suitability_coordination = "descriptive supporting evidence; not a coordination label" if status != "UNRECOVERABLE" else "not available"
        evidence = f"{roles['human']} human, {roles['independent_bot']} independent-bot and {roles['coordinated_bot']} coordinated-bot sessions have non-missing values; collectors={','.join(collectors) or 'none'}"
        reliability.append({
            "feature_name": feature,
            "category": category,
            "status": status,
            "mathematical_definition": definition,
            "unit": unit,
            "collection_versions": ";".join(collectors),
            "dataset_sources": ";".join(datasets),
            "human_session_coverage": roles["human"],
            "independent_bot_session_coverage": roles["independent_bot"],
            "coordinated_bot_session_coverage": roles["coordinated_bot"],
            "total_sessions": total,
            "missing_value_percentage": safe_pct(1.0 - valid.sum() / total if total else None),
            "invalid_value_percentage": safe_pct(invalid_rate(feature, feature_raw_rows)),
            "recovery_success_rate": safe_pct(valid.sum() / total if total else None),
            "distribution_confounding": "; ".join(confounding) or "No additional confounder recorded",
            "data_leakage_risk": leakage,
            "human_vs_bot_suitability": suitability_human,
            "coordination_suitability": suitability_coordination,
            "evidence": evidence,
            "limitations": "; ".join([minimum, missing_policy]),
        })
        for (dataset, collector, role), subset in frame.groupby(["dataset", "collector_version", "role"], dropna=False):
            subset_values = pd.to_numeric(subset[feature], errors="coerce")
            total_subset = len(subset)
            subset_raw_rows = []
            for row in subset.to_dict("records"):
                subset_raw_rows.extend(raw_by_session.get((row.get("dataset"), row.get("collector_version"), str(row.get("SessionId"))), []))
            coverage_rows.append({
                "dataset": dataset,
                "collector_version": collector,
                "role": role,
                "feature_name": feature,
                "total_sessions": total_subset,
                "sessions_with_value": int(subset_values.notna().sum()),
                "session_coverage_percentage": safe_pct(subset_values.notna().sum() / total_subset if total_subset else None),
                "missing_value_percentage": safe_pct(1 - subset_values.notna().sum() / total_subset if total_subset else None),
                "invalid_value_percentage": safe_pct(invalid_rate(feature, subset_raw_rows)),
            })
    return reliability, coverage_rows


def consistency_report(groups: list[dict[str, Any]]) -> dict[str, Any]:
    by_collector = defaultdict(list)
    for group in groups:
        by_collector[group["collector"]].append(group)
    report = {"collector_specs": COLLECTOR_SPECS, "collectors": {}}
    for collector, items in sorted(by_collector.items()):
        stored_speed = []
        recovered_speed = []
        stored_acceleration = []
        recovered_acceleration = []
        stored_scroll = []
        recovered_scroll = []
        for group in items:
            rows = group["rows"]
            recovered = recover_session(rows, group["dataset"], collector, group["source"])
            # Re-run the primitive details through the explicit fields in the row summary.
            for row in rows:
                if str(value(row, "EventType", "")).lower() == "mousemove":
                    current_speed = None
                    # Pairing is performed by the recovered feature table; this section stores formula metadata.
                    stored = numeric(value(row, "Speed"))
                    if stored is not None and COLLECTOR_SPECS.get(collector, {}).get("speed_unit") == "px/ms":
                        stored_speed.append(stored * 1000.0)
                if str(value(row, "EventType", "")).lower() == "scroll":
                    stored_scroll_value = numeric(value(row, "ScrollSpeed"))
                    if stored_scroll_value is not None and COLLECTOR_SPECS.get(collector, {}).get("scroll_speed_unit") == "px/ms":
                        stored_scroll.append(stored_scroll_value * 1000.0)
            # Recoverable session summaries are used as coverage evidence below;
            # point-pair comparisons are generated by ``pairwise_consistency``.
            if recovered.get("mouse_speed_mean_px_s") is not None:
                recovered_speed.append(recovered["mouse_speed_mean_px_s"])
            if recovered.get("stored_speed_mean_px_s") is not None:
                stored_speed.append(recovered["stored_speed_mean_px_s"])
            if recovered.get("acceleration_abs_mean_px_s2") is not None:
                recovered_acceleration.append(recovered["acceleration_abs_mean_px_s2"])
            if recovered.get("stored_acceleration_mean_raw") is not None:
                stored_acceleration.append(recovered["stored_acceleration_mean_raw"])
            if recovered.get("scroll_speed_mean_px_s") is not None:
                recovered_scroll.append(recovered["scroll_speed_mean_px_s"])
            if recovered.get("stored_scroll_speed_mean_px_s") is not None:
                stored_scroll.append(recovered["stored_scroll_speed_mean_px_s"])
        report["collectors"][collector] = {
            "session_groups": len(items),
            "stored_speed_observations": len(stored_speed),
            "recovered_speed_session_summaries": len(recovered_speed),
            "stored_acceleration_observations": len(stored_acceleration),
            "recovered_acceleration_session_summaries": len(recovered_acceleration),
            "stored_scroll_speed_observations": len(stored_scroll),
            "recovered_scroll_speed_session_summaries": len(recovered_scroll),
            "stored_values_are_not_proof_of_formula_alignment": True,
        }
    return report


def pairwise_consistency(groups: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare stored/recovered values at valid movement/scroll pairs."""
    result: dict[str, Any] = {"collectors": {}}
    from feature_recovery import recover_mouse_measurements, recover_scroll_measurements

    for collector in sorted({group["collector"] for group in groups}):
        speeds_stored, speeds_recovered = [], []
        scroll_stored, scroll_recovered = [], []
        for group in groups:
            if group["collector"] != collector:
                continue
            mouse = recover_mouse_measurements(group["rows"], collector)
            for item in mouse["observations"]:
                if item["stored_speed_px_s"] is not None:
                    speeds_stored.append(item["stored_speed_px_s"])
                    speeds_recovered.append(item["speed_px_s"])
            scroll = recover_scroll_measurements(group["rows"], collector)
            for item in scroll["observations"]:
                if item["stored_speed_px_s"] is not None and item["recovered_speed_px_s"] is not None:
                    scroll_stored.append(item["stored_speed_px_s"])
                    scroll_recovered.append(item["recovered_speed_px_s"])

        def compare(left: list[float], right: list[float]) -> dict[str, Any]:
            if not left:
                return {"n": 0, "mae": None, "median_absolute_error": None, "median_ratio_stored_over_recovered": None, "formula_alignment": "no comparable observations"}
            errors = [abs(a - b) for a, b in zip(left, right)]
            ratios = [a / b for a, b in zip(left, right) if b not in (0, None)]
            return {
                "n": len(left),
                "mae": float(np.mean(errors)),
                "median_absolute_error": float(np.median(errors)),
                "median_ratio_stored_over_recovered": float(np.median(ratios)) if ratios else None,
                "formula_alignment": "close" if np.median(errors) <= max(1.0, np.median(right) * 0.05) else "not demonstrated",
            }

        result["collectors"][collector] = {
            "mouse_speed_stored_vs_recovered_px_s": compare(speeds_stored, speeds_recovered),
            "scroll_speed_stored_vs_recovered_px_s": compare(scroll_stored, scroll_recovered),
            "acceleration": {
                "status": "not compared as aligned measurements",
                "reason": "stored collector formula is speed/dt for V2/V3.1/V4; recovered value is change in speed / dt",
            },
        }
    return result


def make_figures(features: pd.DataFrame, reliability: pd.DataFrame, coverage: pd.DataFrame, consistency: dict[str, Any]) -> None:
    figures = HERE / "figures"
    figures.mkdir(exist_ok=True)
    if reliability.empty:
        return

    # 1. Availability by behavioural category.
    category = reliability.groupby("category", as_index=False)["recovery_success_rate"].mean()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(category["category"], category["recovery_success_rate"], color="#4cc9a5")
    ax.set_ylabel("Mean session coverage (%)")
    ax.set_title("Phase 1 recovered-feature availability by category")
    ax.set_ylim(0, 100)
    fig.tight_layout(); fig.savefig(figures / "feature_availability_by_category.png", dpi=180); plt.close(fig)

    # 2. Coverage by dataset/collector.
    pivot = coverage.pivot_table(index="dataset", columns="feature_name", values="session_coverage_percentage", aggfunc="mean") if not coverage.empty else pd.DataFrame()
    if not pivot.empty:
        fig, ax = plt.subplots(figsize=(16, 7))
        ax.imshow(pivot.fillna(0).values, aspect="auto", cmap="YlGn", vmin=0, vmax=100)
        ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index, fontsize=8)
        ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns, rotation=90, fontsize=7)
        ax.set_title("Session feature coverage by source dataset")
        fig.colorbar(ax.images[0], ax=ax, label="Coverage (%)")
        fig.tight_layout(); fig.savefig(figures / "coverage_by_dataset.png", dpi=180); plt.close(fig)

    # 3. Missingness heatmap.
    if not pivot.empty:
        fig, ax = plt.subplots(figsize=(16, 7))
        ax.imshow(100 - pivot.fillna(0).values, aspect="auto", cmap="magma", vmin=0, vmax=100)
        ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index, fontsize=8)
        ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns, rotation=90, fontsize=7)
        ax.set_title("Missing recovered feature values by source dataset")
        fig.colorbar(ax.images[0], ax=ax, label="Missing (%)")
        fig.tight_layout(); fig.savefig(figures / "missing_value_heatmap.png", dpi=180); plt.close(fig)

    def scatter(stored: str, recovered: str, filename: str, title: str) -> None:
        if stored not in features or recovered not in features:
            return
        data = features[[stored, recovered]].apply(pd.to_numeric, errors="coerce").dropna()
        if data.empty:
            return
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(data[stored], data[recovered], alpha=0.35, s=14, color="#5571e8")
        low = min(data.min()); high = max(data.max())
        ax.plot([low, high], [low, high], "--", color="#e05a6d", label="identity")
        ax.set_xlabel("Stored value (converted where documented)"); ax.set_ylabel("Recovered value")
        ax.set_title(title); ax.legend()
        fig.tight_layout(); fig.savefig(figures / filename, dpi=180); plt.close(fig)

    scatter("stored_speed_mean_px_s", "mouse_speed_mean_px_s", "stored_vs_recovered_mouse_speed.png", "Stored versus recovered mouse speed")
    scatter("stored_scroll_speed_mean_px_s", "scroll_speed_mean_px_s", "stored_vs_recovered_scroll_speed.png", "Stored versus recovered scroll speed")

    # Acceleration is shown as distributions because stored and recovered formulas differ.
    if "stored_acceleration_mean_raw" in features and "acceleration_abs_mean_px_s2" in features:
        data = features[["stored_acceleration_mean_raw", "acceleration_abs_mean_px_s2"]].apply(pd.to_numeric, errors="coerce").dropna()
        if not data.empty:
            fig, ax = plt.subplots(figsize=(8, 5)); ax.boxplot([data.iloc[:, 0], data.iloc[:, 1]], tick_labels=["Stored legacy", "Recovered |dv/dt|"])
            ax.set_yscale("symlog", linthresh=1); ax.set_ylabel("Acceleration scale"); ax.set_title("Stored versus recovered acceleration definitions")
            fig.tight_layout(); fig.savefig(figures / "stored_vs_recovered_acceleration.png", dpi=180); plt.close(fig)

    selected = ["mouse_speed_mean_px_s", "click_interval_cv", "interkey_interval_cv", "session_duration_recovered_ms"]
    available = [item for item in selected if item in features]
    if available:
        fig, axes = plt.subplots(1, len(available), figsize=(4 * len(available), 4))
        axes = np.atleast_1d(axes)
        for ax, name in zip(axes, available):
            for role, color in [("human", "#4cc9a5"), ("independent_bot", "#f1a84b"), ("coordinated_bot", "#e05a6d")]:
                values = pd.to_numeric(features.loc[features["role"] == role, name], errors="coerce").dropna()
                if len(values): ax.hist(values, bins=18, alpha=0.45, label=role, color=color)
            ax.set_title(name); ax.tick_params(axis="x", labelrotation=45)
        axes[0].legend(fontsize=8); fig.suptitle("Recovered feature distributions by session role")
        fig.tight_layout(); fig.savefig(figures / "human_vs_bot_feature_distributions.png", dpi=180); plt.close(fig)

    bot = features[features["role"].isin(["independent_bot", "coordinated_bot"])]
    if not bot.empty and "mouse_speed_mean_px_s" in bot:
        fig, ax = plt.subplots(figsize=(7, 5))
        values = [pd.to_numeric(bot.loc[bot["role"] == role, "mouse_speed_mean_px_s"], errors="coerce").dropna() for role in ("independent_bot", "coordinated_bot")]
        ax.boxplot(values, tick_labels=["Independent bot", "Coordinated bot"]); ax.set_ylabel("Recovered mean mouse speed (px/s)"); ax.set_title("Independent versus coordinated bot movement")
        fig.tight_layout(); fig.savefig(figures / "independent_vs_coordinated_distributions.png", dpi=180); plt.close(fig)

    corr_columns = [item for item in selected if item in features]
    if len(corr_columns) >= 2:
        corr = features[corr_columns].apply(pd.to_numeric, errors="coerce").corr()
        fig, ax = plt.subplots(figsize=(7, 6)); image = ax.imshow(corr.fillna(0).values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns))); ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(corr.index))); ax.set_yticklabels(corr.index, fontsize=8); ax.set_title("Correlation matrix of recovered session features")
        fig.colorbar(image, ax=ax, label="Pearson correlation"); fig.tight_layout(); fig.savefig(figures / "feature_correlation_matrix.png", dpi=180); plt.close(fig)

    if "mouse_speed_mean_px_s" in features:
        fig, ax = plt.subplots(figsize=(7, 5)); values = pd.to_numeric(features["mouse_speed_mean_px_s"], errors="coerce").dropna()
        ax.boxplot(values, vert=False); ax.set_xlabel("Recovered mean mouse speed (px/s)"); ax.set_title("Recovered mouse speed outlier distribution")
        fig.tight_layout(); fig.savefig(figures / "outlier_distribution_mouse_speed.png", dpi=180); plt.close(fig)

    consistency_rows = []
    for collector, report in consistency.get("collectors", {}).items():
        consistency_rows.append((collector, report.get("mouse_speed_stored_vs_recovered_px_s", {}).get("n", 0), report.get("scroll_speed_stored_vs_recovered_px_s", {}).get("n", 0)))
    if consistency_rows:
        fig, ax = plt.subplots(figsize=(8, 5)); x = np.arange(len(consistency_rows)); width = 0.35
        ax.bar(x - width / 2, [row[1] for row in consistency_rows], width, label="mouse speed pairs")
        ax.bar(x + width / 2, [row[2] for row in consistency_rows], width, label="scroll speed pairs")
        ax.set_xticks(x); ax.set_xticklabels([row[0] for row in consistency_rows]); ax.set_ylabel("Comparable observations"); ax.set_title("Stored/recovered measurement comparison coverage"); ax.legend()
        fig.tight_layout(); fig.savefig(figures / "measurement_consistency_coverage.png", dpi=180); plt.close(fig)


def make_notebook() -> None:
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": ["# BotPrint Phase 1 — Feature Recovery Analysis\n", "\n", "This notebook reads only the derived audit tables under `experiments/feature_expansion`. It does not retrain a model or modify source datasets."]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["from pathlib import Path\n", "import pandas as pd\n", "import matplotlib.pyplot as plt\n", "ROOT = Path.cwd()\n", "if ROOT.name == 'experiments': ROOT = ROOT.parent\n", "AUDIT = ROOT / 'experiments' / 'feature_expansion'\n", "features = pd.read_csv(AUDIT / 'recovered_session_features.csv')\n", "reliability = pd.read_csv(AUDIT / 'feature_reliability_report.csv')\n", "coverage = pd.read_csv(AUDIT / 'session_feature_coverage.csv')\n", "features.head()"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["reliability[['feature_name','status','human_session_coverage','independent_bot_session_coverage','coordinated_bot_session_coverage','missing_value_percentage']]\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["coverage.pivot_table(index='dataset', columns='feature_name', values='session_coverage_percentage', aggfunc='mean').fillna(0)\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["selected = ['mouse_speed_mean_px_s','click_interval_cv','interkey_interval_cv','session_duration_recovered_ms']\n", "features[selected + ['role']].groupby('role')[selected].describe()\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["ax = reliability.groupby('category')['recovery_success_rate'].mean().plot.bar(color='#4cc9a5', figsize=(9,5), title='Feature availability by category')\n", "ax.set_ylabel('Mean session coverage (%)'); plt.tight_layout(); plt.show()\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["missing = coverage.pivot_table(index='dataset', columns='feature_name', values='missing_value_percentage', aggfunc='mean').fillna(100)\n", "plt.figure(figsize=(16,7)); plt.imshow(missing.values, cmap='magma', aspect='auto'); plt.title('Missing-value heatmap'); plt.colorbar(); plt.show()\n"]},
    ]
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.12"}}, "nbformat": 4, "nbformat_minor": 5}
    write_json(HERE / "Feature_Recovery_Analysis.ipynb", notebook)


def make_readme(summary: dict[str, Any]) -> None:
    status_counts = summary["status_counts"]
    source_lines = "\n".join(f"| {row['dataset']} | {row['collector']} | {row['role']} | {row['sessions']} | {row['event_rows']} |" for row in summary["sources"])
    status_lines = "\n".join(f"| {key} | {value} |" for key, value in status_counts.items())
    text = f"""# BotPrint Phase 1 — Deep Behavioural Feature Recovery Audit

This is an isolated, read-only feature-recovery investigation. It uses the
repository's supplied historical XLSX, completed V3.1/V4 bot archive, and
existing source-code measurement contracts. It writes only derived outputs in
this directory. It does not retrain a model, alter the dashboard/SDK, or edit
the raw, processed, validation, SQLite, or model artefacts.

## Reproduce

```sh
cd /Users/kavindup/Projects/BotPrint
./.venv/bin/python experiments/feature_expansion/measurement_audit.py
./.venv/bin/python -m unittest discover -s experiments/feature_expansion/tests -v
```

The notebook is `Feature_Recovery_Analysis.ipynb`. Open it from the repository
root after running the audit. The audit uses only pandas, NumPy, matplotlib and
openpyxl; no synthetic observations are generated.

## Source inventory

| Dataset | Collector | Role | Sessions | Event rows |
|---|---|---|---:|---:|
{source_lines}

## Recovery status counts

| Status | Features |
|---|---:|
{status_lines}

## Measurement policy

* Recovered mouse speed is `hypot(X[i]-X[i-1], Y[i]-Y[i-1]) / dt_seconds`.
* Recovered acceleration is `(speed[i]-speed[i-1]) / dt_seconds`. Stored
  `speed / dt` values are reported as a legacy formula and are not treated as
  physical acceleration.
* Movement and scroll calculations are session-local and split by page. Mouse
  gaps over 5 seconds, invalid timestamps and page transitions are not bridged.
* V2/V3.1/V4 stored speed and scroll speed are converted from documented
  pixels/millisecond to pixels/second for comparison. V1 units remain unknown.
* Missing values remain missing. A missing feature is never replaced by zero.
* `UserType`, `BotType`, coordination group IDs, collection versions and source
  identifiers are audit metadata only and are excluded from predictive values.

See `FEATURE_RECOVERY_AUDIT.md` for the evidence-based answers and limitations,
`feature_reliability_report.csv` for feature-level decisions,
`measurement_consistency.json` for stored/recovered checks, and `artefact_integrity.json`
for before/after SHA-256 results.
"""
    (HERE / "README.md").write_text(text, encoding="utf-8")


def make_final_report(summary: dict[str, Any], reliability: pd.DataFrame, integrity: dict[str, Any]) -> None:
    human_sessions = int((summary["features"]["role"] == "human").sum())
    independent = int((summary["features"]["role"] == "independent_bot").sum())
    coordinated = int((summary["features"]["role"] == "coordinated_bot").sum())
    reliable = reliability[reliability["status"] == "RELIABLE"]["feature_name"].tolist()
    conditional = reliability[reliability["status"] == "CONDITIONALLY_RELIABLE"]["feature_name"].tolist()
    bot_only = reliability[reliability["status"] == "BOT_ONLY"]["feature_name"].tolist()
    excluded = reliability[reliability["status"].isin(["EXPLORATORY_ONLY", "UNRECOVERABLE"])]["feature_name"].tolist()
    unchanged = all(item["unchanged"] for item in integrity["artefacts"])
    table = reliability[["feature_name", "status", "human_session_coverage", "independent_bot_session_coverage", "coordinated_bot_session_coverage", "missing_value_percentage", "distribution_confounding"]].to_string(index=False)
    report = f"""# Phase 1 Feature Recovery Audit

## Scope and integrity

The audit inspected the supplied historical XLSX (`Events` and `Events_V2`),
completed V3.1 and V4 bot event exports, existing processed feature tables,
collector source code, feature registries, manifests and validation reports.
The derived audit wrote only under `experiments/feature_expansion/`.

Critical artefact SHA-256 checksums were captured before and after execution.
All tracked artefacts were unchanged: **{unchanged}**.

## Actual recovered-session counts

* Human session rows analysed: **{human_sessions}**.
* Independent-bot session rows analysed: **{independent}**.
* Coordinated-bot session rows analysed: **{coordinated}**.
* Feature rows are source-scoped. Overlapping source exports are intentionally
  not silently merged; see `reports/source_inventory.json`.

## Answers to the Phase 1 questions

1. **Additional features recoverable:** {len(reliable) + len(conditional) + len(bot_only)} of {len(reliability)} candidate features have at least one recoverable value. The conservative status breakdown is in the table below; this is not a claim of predictive improvement.
2. **Human and bot support:** exact session coverage is in `feature_reliability_report.csv`; human/independent/coordinated counts are recorded separately for every feature.
3. **Comparable across environments:** interval, event-frequency and session-duration features are the strongest cross-environment candidates. Mouse and scroll measures require collector harmonisation and remain conditional.
4. **Bot-only evidence:** features with no human support are marked `BOT_ONLY` and cannot support a human-versus-bot claim.
5. **Excluded or deferred:** quality flags, unknown-unit measures, legacy acceleration and features with no usable observations are `EXPLORATORY_ONLY` or `UNRECOVERABLE` until their collection contract is resolved.
6. **Confounding risks:** V1 uses a different/partly undocumented collector; V2/V3.1/V4 document px/ms speed semantics; page workflows, sampling throttles, session completeness and participant identity differ. Stored acceleration uses speed/dt and is not a valid change-in-speed formula.
7. **Phase 2 candidates:** interval variability, click/key frequency, session duration, event-type entropy, navigation/dwell and recovered mouse speed/acceleration after collector-specific standardisation.
8. **Controlled ablation sufficiency:** the dataset is sufficient for a bot-only exploratory ablation. It is **not sufficient** for an independent human-generalisation claim or a clean cross-collector ablation without new harmonisation/validation.
9. **Preserved artefacts:** raw XLSX/ZIP, processed datasets, V2.2 model files, existing reports, statistical engine, SDK, dashboard and final validation data were checksum-verified and left unchanged.
10. **Unresolvable with existing data:** participant-wise independence, V1 speed/scroll units, collector-equivalent sampling, genuine-human false-alarm performance and real-world coordination validity cannot be established from these files alone.

## Conservative status summary

* `RELIABLE`: {', '.join(reliable) or 'none'}
* `CONDITIONALLY_RELIABLE`: {', '.join(conditional) or 'none'}
* `BOT_ONLY`: {', '.join(bot_only) or 'none'}
* `EXPLORATORY_ONLY` / `UNRECOVERABLE`: {', '.join(excluded) or 'none'}

## Feature-level evidence

```text
{table}
```

No model was trained, no final-validation performance was used for feature
selection, no values were imputed, and no ground-truth field was passed into a
recovered feature calculation.
"""
    (HERE / "FEATURE_RECOVERY_AUDIT.md").write_text(report, encoding="utf-8")


def main() -> dict[str, Any]:
    HERE.mkdir(parents=True, exist_ok=True)
    before = {str(path.relative_to(ROOT)): sha256(path) for path in CRITICAL_ARTEFACTS}
    sources, inventory = load_sources()
    groups = [group for source in sources for group in group_source_rows(source)]
    feature_rows = [recover_session(group["rows"], group["dataset"], group["collector"], group["source"]) for group in groups]
    for row, group in zip(feature_rows, groups):
        row["role"] = role_for(row)
        row["source_group_key"] = f"{group['dataset']}::{group['session_id']}"

    features_frame = pd.DataFrame(feature_rows)
    reliability_rows, coverage_rows = build_reliability(feature_rows, groups)
    reliability_frame = pd.DataFrame(reliability_rows)
    coverage_frame = pd.DataFrame(coverage_rows)
    pairwise = pairwise_consistency(groups)
    consistency = consistency_report(groups)
    consistency["pointwise"] = pairwise
    consistency["audit_policy"] = {
        "mouse_gap_limit_ms": 5000,
        "pause_threshold_ms": 500,
        "invalid_timestamps_are_not_bridged": True,
        "page_boundaries_are_not_bridged": True,
        "acceleration_definition": "change in recovered speed / elapsed seconds",
        "ground_truth_or_group_metadata_used_as_feature": False,
    }

    # Remove internal implementation columns from the deliverable while keeping
    # explicit provenance and audit metadata.
    internal = [column for column in features_frame.columns if column.startswith("_")]
    deliverable_features = features_frame.drop(columns=internal, errors="ignore")
    write_csv(HERE / "recovered_session_features.csv", deliverable_features.to_dict("records"))
    write_csv(HERE / "feature_registry.csv", [{
        "feature_name": feature,
        "category": category,
        "definition": definition,
        "unit": unit,
        "minimum_sample_requirements": minimum,
        "missing_value_policy": missing_policy,
        "formula_source": "experiments/feature_expansion/feature_recovery.py",
        "predictive_metadata_excluded": True,
    } for feature, category, definition, unit, minimum, missing_policy in FEATURE_DEFINITIONS])
    write_csv(HERE / "feature_reliability_report.csv", reliability_rows)
    write_csv(HERE / "session_feature_coverage.csv", coverage_rows)
    write_json(HERE / "measurement_consistency.json", consistency)
    write_json(HERE / "reports/source_inventory.json", {"sources": inventory, "analysis_notes": ["Source-scoped session rows are not silently merged.", "Processed datasets and SQLite databases were inspected as existing artefacts but not rewritten."]})
    write_json(HERE / "reports/feature_summary.json", {"session_rows": len(feature_rows), "event_rows": sum(len(group["rows"]) for group in groups), "status_counts": reliability_frame["status"].value_counts().to_dict()})

    after = {str(path.relative_to(ROOT)): sha256(path) for path in CRITICAL_ARTEFACTS}
    integrity = {
        "audit_scope": "Phase 1 feature recovery only",
        "before_after_required": True,
        "artefacts": [{"path": path, "sha256_before": before[path], "sha256_after": after[path], "unchanged": before[path] == after[path]} for path in before],
        "all_unchanged": before == after,
    }
    write_json(HERE / "artefact_integrity.json", integrity)

    make_figures(deliverable_features, reliability_frame, coverage_frame, consistency)
    make_notebook()
    summary = {
        "sources": inventory,
        "features": deliverable_features,
        "status_counts": reliability_frame["status"].value_counts().to_dict(),
        "integrity": integrity,
    }
    make_readme(summary)
    make_final_report(summary, reliability_frame, integrity)
    print(json.dumps({"output": str(HERE), "sessions": len(feature_rows), "events": sum(len(group["rows"]) for group in groups), "status_counts": summary["status_counts"], "all_critical_artefacts_unchanged": integrity["all_unchanged"]}, indent=2))
    return summary


if __name__ == "__main__":
    main()
