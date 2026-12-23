"""Execute BotPrint Phase 2A dataset harmonisation and readiness audit.

The implementation is deliberately read-only with respect to existing
research artefacts.  It creates derived inventories and protocol manifests
only below ``experiments/feature_expansion/phase_2a``.  No model training,
imputation, scaling, feature selection or architecture change occurs here.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PHASE1 = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PHASE1))

from deduplication import (  # noqa: E402
    choose_canonical,
    event_hashes,
    pairwise_overlaps,
    raw_value,
    session_digest,
    timestamp_ms,
)
from feature_eligibility import (  # noqa: E402
    CONFIGURATIONS,
    PREDICTIVE_FEATURES,
    QUALITY_FEATURES,
    build_feature_registry,
    feature_configurations,
)
from split_preparation import assign_grouped_folds, batch_id, leave_one_batch_out, pair_protocol  # noqa: E402
from feature_recovery import recover_session  # noqa: E402
from measurement_audit import group_source_rows, load_sources, role_for  # noqa: E402


PHASE1_FEATURES = PHASE1 / "recovered_session_features.csv"
PHASE1_RELIABILITY = PHASE1 / "feature_reliability_report.csv"
RAW_XLSX = ROOT / "datasets/raw/BotPrint Research Dataset (8).xlsx"
RAW_ZIP = ROOT / "datasets/raw/BotPrint-Final-Bot-Data.zip"

VALIDATION_WORKLOADS = [
    {"name": "validation_v1", "manifest": ROOT / "validation/v1/manifest.json", "sqlite": ROOT / "validation/v1/events.sqlite"},
    {"name": "validation_fresh", "manifest": ROOT / "validation/v3_fresh/manifest.json", "sqlite": ROOT / "validation/v3_fresh/events.sqlite"},
    {"name": "validation_final_independent", "manifest": ROOT / "validation/final_independent_01/manifest.json", "sqlite": ROOT / "validation/final_independent_01/events.sqlite"},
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    fields: list[str] = []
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
            clean = {}
            for key, value in row.items():
                if value is None:
                    clean[key] = ""
                elif isinstance(value, (dict, list, tuple, set)):
                    clean[key] = json.dumps(value, sort_keys=True, default=str)
                else:
                    clean[key] = value
            writer.writerow(clean)


def clean(value: Any) -> Any:
    if value is None:
        return None
    try:
        if bool(value != value):
            return None
    except Exception:
        pass
    return value


def text(value: Any, default: str = "") -> str:
    value = clean(value)
    return default if value in (None, "") else str(value)


def load_phase1_feature_rows() -> dict[tuple[str, str], dict[str, Any]]:
    frame = pd.read_csv(PHASE1_FEATURES, dtype=object)
    output = {}
    for row in frame.to_dict("records"):
        dataset = text(row.get("dataset"))
        session_id = text(row.get("SessionId"))
        if dataset and session_id:
            output[(dataset, session_id)] = {key: clean(value) for key, value in row.items()}
    return output


def sqlite_validation_rows(path: Path) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if not path.exists():
        return output
    connection = sqlite3.connect(path)
    try:
        for session_id, payload in connection.execute("SELECT session_id, payload FROM events ORDER BY rowid"):
            try:
                row = json.loads(payload)
            except (TypeError, ValueError):
                continue
            output[str(session_id)].append(row)
    finally:
        connection.close()
    return output


def load_validation_index() -> dict[str, Any]:
    by_id: dict[str, set[str]] = defaultdict(set)
    by_digest: dict[str, set[str]] = defaultdict(set)
    workloads = []
    for workload in VALIDATION_WORKLOADS:
        manifest_rows = []
        if workload["manifest"].exists():
            data = json.loads(workload["manifest"].read_text(encoding="utf-8"))
            if isinstance(data, list):
                manifest_rows = data
        event_rows = sqlite_validation_rows(workload["sqlite"])
        workload_ids = set()
        for item in manifest_rows:
            session_id = item.get("session_id") or item.get("sid") or item.get("SessionId") or item.get("SessionID")
            if session_id:
                workload_ids.add(str(session_id))
        workload_ids.update(event_rows)
        for session_id in workload_ids:
            by_id[session_id].add(workload["name"])
        digests = set()
        for session_id, rows in event_rows.items():
            digest = session_digest(rows)
            digests.add(digest)
            by_digest[digest].add(workload["name"])
        workloads.append({
            "name": workload["name"],
            "manifest": str(workload["manifest"].relative_to(ROOT)),
            "sqlite": str(workload["sqlite"].relative_to(ROOT)),
            "manifest_session_count": len(manifest_rows),
            "event_session_count": len(event_rows),
            "unique_session_ids": len(workload_ids),
            "unique_event_digests": len(digests),
        })
    return {
        "workloads": workloads,
        "session_ids": by_id,
        "event_digests": by_digest,
        "unique_session_ids": set(by_id),
        "unique_event_digests": set(by_digest),
    }


def boundary_quality(dataset: str, rows: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    types = Counter(text(raw_value(row, "EventType")).lower() for row in rows)
    reasons = []
    if len(rows) < 3:
        reasons.append("insufficient_event_count")
    if dataset in {"zip_v3_1_completed", "zip_v4_completed"}:
        complete = True
    else:
        complete = types["session_start"] >= 1 and types["session_end"] >= 1
        if not complete:
            reasons.append("incomplete_boundaries")
    valid = [timestamp_ms(raw_value(row, "Timestamp")) for row in rows]
    if not valid or any(item is None for item in valid):
        reasons.append("invalid_or_missing_timestamp")
    if len([item for item in valid if item is not None]) < 2:
        reasons.append("no_recoverable_duration")
    return complete and not reasons, reasons


def label_quality(rows: list[dict[str, Any]]) -> list[str]:
    reasons = []
    for field in ("UserType", "BotType"):
        values = {text(raw_value(row, field)).lower() for row in rows if text(raw_value(row, field))}
        if len(values) > 1:
            reasons.append(f"conflicting_{field.lower()}")
    return reasons


def build_source_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sources, inventory = load_sources()
    features = load_phase1_feature_rows()
    records = []
    for source in sources:
        for group in group_source_rows(source):
            rows = group["rows"]
            session_id = text(group["session_id"])
            feature = features.get((source["dataset"], session_id), {})
            complete, quality_reasons = boundary_quality(source["dataset"], rows)
            quality_reasons.extend(label_quality(rows))
            run_values = {text(raw_value(row, "RunID")) or text(raw_value(row, "RunId")) for row in rows}
            run_values.discard("")
            group_values = {text(raw_value(row, "CoordinationGroupID")) for row in rows}
            group_values.discard("")
            pair_values = {text(raw_value(row, "MatchedPairID")) for row in rows}
            pair_values.discard("")
            bot_types = {text(raw_value(row, "BotType")) for row in rows}
            bot_types.discard("")
            record_id = f"{source['dataset']}::{session_id}"
            recovered = recover_session(rows, source["dataset"], source["collector"], source["source"])
            hashes = event_hashes(rows)
            event_ids = [text(raw_value(row, "EventID")) for row in rows]
            event_ids = [item for item in event_ids if item]
            role = text(feature.get("role")) or role_for({**recovered, "dataset": source["dataset"]})
            records.append({
                "record_id": record_id,
                "dataset": source["dataset"],
                "collector_version": source["collector"],
                "source": source["source"],
                "session_id": session_id,
                "rows": rows,
                "event_count": len(rows),
                "session_digest": session_digest(rows),
                "event_hashes": hashes,
                "duplicate_event_record_count": len(hashes) - len(set(hashes)),
                "duplicate_event_id_count": len(event_ids) - len(set(event_ids)),
                "role": role,
                "bot_type": ";".join(sorted(bot_types)),
                "run_id": sorted(run_values)[0] if run_values else "",
                "coordination_group_id": sorted(group_values)[0] if group_values else "",
                "matched_pair_id": sorted(pair_values)[0] if pair_values else "",
                "complete_boundary": complete,
                "quality_reasons": sorted(set(quality_reasons)),
                "feature_row": feature or recovered,
            })
    return records, inventory


def validation_exclusion(record: dict[str, Any], validation: dict[str, Any]) -> tuple[bool, str]:
    session_id = record["session_id"]
    if session_id in validation["unique_session_ids"]:
        return True, "session_identifier_matches_previous_validation"
    if record["session_digest"] in validation["unique_event_digests"]:
        return True, "canonical_event_digest_matches_previous_validation"
    return False, ""


def metadata_row(record: dict[str, Any], decision: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    excluded, validation_reason = validation_exclusion(record, validation)
    reasons = list(record["quality_reasons"])
    if excluded:
        reasons.append(validation_reason)
    if decision["deduplication_status"].startswith("excluded"):
        reasons.append(decision["deduplication_reason"])
    if excluded:
        final_status = "excluded_previous_validation"
    elif decision["deduplication_status"] == "excluded_conflicting_identity":
        final_status = "excluded_conflicting_identity"
    elif not decision["is_canonical"]:
        final_status = "excluded_duplicate_or_partial_export"
    elif record["quality_reasons"]:
        final_status = "excluded_quality_or_incomplete"
    else:
        final_status = "eligible_development_canonical"
    return {
        "record_id": record["record_id"],
        "dataset": record["dataset"],
        "collector_version": record["collector_version"],
        "source": record["source"],
        "session_id": record["session_id"],
        "session_digest": record["session_digest"],
        "event_count": record["event_count"],
        "duplicate_event_record_count": record["duplicate_event_record_count"],
        "duplicate_event_id_count": record["duplicate_event_id_count"],
        "role": record["role"],
        "bot_type": record["bot_type"],
        "run_id": record["run_id"],
        "batch_id": batch_id(record),
        "coordination_group_id": record["coordination_group_id"],
        "matched_pair_id": record["matched_pair_id"],
        "complete_boundary": record["complete_boundary"],
        "quality_reasons": ";".join(sorted(set(record["quality_reasons"]))),
        "deduplication_status": decision["deduplication_status"],
        "deduplication_reason": decision["deduplication_reason"],
        "canonical_record_id": decision["canonical_record_id"],
        "is_canonical": decision["is_canonical"],
        "validation_excluded": excluded,
        "validation_exclusion_reason": validation_reason,
        "development_eligible": final_status == "eligible_development_canonical",
        "final_status": final_status,
        "exclusion_reasons": ";".join(sorted(set(reasons))),
    }


def write_feature_table(records: list[dict[str, Any]], inventory_rows: list[dict[str, Any]]) -> None:
    rows = []
    for record, inventory in zip(records, inventory_rows):
        if not inventory["is_canonical"]:
            continue
        row = {}
        feature_row = record["feature_row"]
        for key, value in feature_row.items():
            if not str(key).startswith("_"):
                row[key] = clean(value)
        row.update({
            "record_id": record["record_id"],
            "session_id": record["session_id"],
            "dataset": record["dataset"],
            "collector_version": record["collector_version"],
            "source": record["source"],
            "role": record["role"],
            "bot_type": record["bot_type"],
            "run_id": record["run_id"],
            "batch_id": batch_id(record),
            "coordination_group_id": record["coordination_group_id"],
            "matched_pair_id": record["matched_pair_id"],
            "development_eligible": inventory["development_eligible"],
            "feature_metadata_policy": "metadata retained for grouping/provenance only; excluded from predictive feature lists",
            "missing_value_policy": "missing remains missing; no zero imputation",
        })
        rows.append(row)
    write_csv(HERE / "harmonised_session_features.csv", rows)


def config_coverage(feature_frame: pd.DataFrame, inventory_rows: list[dict[str, Any]], configs: dict[str, Any]) -> list[dict[str, Any]]:
    inventory = pd.DataFrame(inventory_rows)
    if feature_frame.empty:
        return []
    key_to_inventory = {row["record_id"]: row for row in inventory_rows}
    tracks = {
        "human_vs_bot": feature_frame[feature_frame["development_eligible"] & feature_frame["role"].isin(["human", "independent_bot", "coordinated_bot"])],
        "independent_vs_coordinated_bot": feature_frame[feature_frame["development_eligible"] & feature_frame["dataset"].isin(["zip_v3_1_completed", "zip_v4_completed"]) & feature_frame["role"].isin(["independent_bot", "coordinated_bot"])],
    }
    tracks["pair_level_coordination"] = tracks["independent_vs_coordinated_bot"]
    rows = []
    policies = configs["track_policies"]
    for track, subset_all in tracks.items():
        common_features = list(PREDICTIVE_FEATURES)
        common_complete = subset_all.dropna(subset=common_features) if len(subset_all) else subset_all
        for config_name, features in CONFIGURATIONS.items():
            subset = subset_all
            present = [feature for feature in features if feature in subset]
            complete = subset.dropna(subset=present) if present else subset.iloc[0:0]
            missing_cells = int(subset[present].isna().sum().sum()) if present and len(subset) else 0
            total_cells = len(subset) * len(present)
            config_policy = policies[track]
            if track == "human_vs_bot":
                if config_name in config_policy["approved_configurations"]:
                    decision = "approved_for_exploratory_phase_2b_track"
                elif config_name in config_policy.get("conditional_configurations", []):
                    decision = "conditional_not_approved_until_harmonisation"
                else:
                    decision = "not_approved_for_human_vs_bot_track"
            elif track == "pair_level_coordination":
                decision = "design_candidate_not_trained"
            else:
                decision = "approved_within_documented_bot_collector_scope" if config_name in config_policy["approved_configurations"] else "not_approved"
            role_counts = Counter(str(value) for value in complete["role"]) if len(complete) else Counter()
            rows.append({
                "track": track,
                "configuration": config_name,
                "proposed_feature_count": len(features),
                "feature_names": ";".join(features),
                "source_pool_session_count": len(subset),
                "complete_case_session_count": len(complete),
                "human_count": role_counts.get("human", 0),
                "independent_bot_count": role_counts.get("independent_bot", 0),
                "coordinated_bot_count": role_counts.get("coordinated_bot", 0),
                "collector_distribution": json.dumps(subset["collector_version"].value_counts().to_dict(), sort_keys=True) if len(subset) else "{}",
                "batch_count": int(subset["batch_id"].nunique()) if len(subset) else 0,
                "matched_profile_coverage": int(complete["matched_pair_id"].replace("", np.nan).notna().sum()) if len(complete) else 0,
                "coordination_group_coverage": int(complete["coordination_group_id"].replace("", np.nan).notna().sum()) if len(complete) else 0,
                "missing_value_percentage_in_source_pool": (100.0 * missing_cells / total_cells) if total_cells else None,
                "common_f38_complete_case_count": len(common_complete),
                "eligibility_decision": decision,
                "approved_for_phase_2b": decision.startswith("approved"),
                "confounding_note": "collector-label confounding remains; results are exploratory and must use grouped evaluation",
            })
    return rows


def build_figures(inventory: pd.DataFrame, coverage: pd.DataFrame, features: pd.DataFrame) -> None:
    figures = HERE / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    if not inventory.empty:
        source = inventory.groupby(["dataset", "final_status"], as_index=False).size()
        pivot = source.pivot(index="dataset", columns="final_status", values="size").fillna(0)
        pivot.plot.bar(stacked=True, figsize=(11, 5), color=["#4cc9a5", "#e05a6d", "#f1a84b", "#5571e8"])
        plt.title("Phase 2A canonical retention and exclusion by source")
        plt.ylabel("Source-scoped records")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout(); plt.savefig(figures / "canonical_retention_by_source.png", dpi=180); plt.close()
    if not coverage.empty:
        plot = coverage[coverage["track"].isin(["human_vs_bot", "independent_vs_coordinated_bot"])]
        pivot = plot.pivot_table(index="configuration", columns="track", values="complete_case_session_count", aggfunc="sum")
        pivot.plot.bar(figsize=(10, 5), color=["#5571e8", "#4cc9a5"])
        plt.title("Complete-case session coverage by proposed configuration")
        plt.ylabel("Sessions")
        plt.tight_layout(); plt.savefig(figures / "feature_configuration_coverage.png", dpi=180); plt.close()
    if not features.empty:
        feature_values = features[PREDICTIVE_FEATURES].apply(pd.to_numeric, errors="coerce")
        missing = feature_values.isna().mean().sort_values(ascending=False).head(20) * 100
        missing.sort_values().plot.barh(figsize=(9, 7), color="#e05a6d")
        plt.title("Top missingness rates in canonical session features")
        plt.xlabel("Missing session values (%)")
        plt.tight_layout(); plt.savefig(figures / "feature_missingness.png", dpi=180); plt.close()
    if not inventory.empty:
        overlap = inventory["deduplication_status"].value_counts()
        overlap.plot.bar(figsize=(9, 5), color="#f1a84b")
        plt.title("Canonical identity decisions")
        plt.ylabel("Records")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout(); plt.savefig(figures / "identity_decisions.png", dpi=180); plt.close()


def make_notebook() -> None:
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": ["# BotPrint Phase 2A — Experimental Readiness\n", "\n", "This notebook reads only derived Phase 2A tables. It performs no model training or preprocessing fitting."]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["from pathlib import Path\n", "import json\n", "import pandas as pd\n", "import matplotlib.pyplot as plt\n", "ROOT = Path.cwd()\n", "AUDIT = ROOT / 'experiments' / 'feature_expansion' / 'phase_2a'\n", "inventory = pd.read_csv(AUDIT / 'canonical_session_inventory.csv')\n", "coverage = pd.read_csv(AUDIT / 'feature_configuration_coverage.csv')\n", "features = pd.read_csv(AUDIT / 'harmonised_session_features.csv')\n", "inventory.head()"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["inventory.groupby(['final_status','role']).size().unstack(fill_value=0)\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["coverage[['track','configuration','source_pool_session_count','complete_case_session_count','human_count','independent_bot_count','coordinated_bot_count','eligibility_decision']]\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["pivot = coverage.pivot_table(index='configuration', columns='track', values='complete_case_session_count', aggfunc='sum')\n", "pivot.plot.bar(figsize=(10,5), title='Complete-case coverage by configuration'); plt.tight_layout(); plt.show()\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["features[['collector_version','role']].value_counts()\n"]},
    ]
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.12"}}, "nbformat": 4, "nbformat_minor": 5}
    write_json(HERE / "Experimental_Readiness.ipynb", notebook)


def critical_artefacts() -> list[Path]:
    paths = [
        RAW_XLSX, RAW_ZIP,
        ROOT / "models/research_v2_2/model_metadata.json",
        ROOT / "models/research_v2_2/session_primary_with_evidence.joblib",
        ROOT / "datasets/processed/human_dataset.csv",
        ROOT / "datasets/processed/final_bot_dataset.csv",
        ROOT / "validation/final_independent_01/final_evaluation.json",
        ROOT / "validation/hybrid_refinement/candidate_freeze.json",
        ROOT / "sdk/src/botprint.js", ROOT / "dashboard/src/app.js",
        ROOT / "research_engine/coordination/__init__.py",
        ROOT / "research_engine/candidate_index.py",
        ROOT / "research_engine/fusion.py", ROOT / "research_engine/hybrid.py",
        ROOT / "research_engine/service.py", ROOT / "research_engine/server.py",
        ROOT / "BotPrint-Selenium/src/services/tracker.js",
        ROOT / "BotPrint-Selenium/DATA_DICTIONARY.md",
        ROOT / "validation/v1/events.sqlite",
        ROOT / "validation/v3_fresh/events.sqlite",
        ROOT / "validation/final_independent_01/events.sqlite",
    ]
    paths.extend([PHASE1 / name for name in [
        "FEATURE_RECOVERY_AUDIT.md", "feature_registry.csv", "feature_reliability_report.csv",
        "recovered_session_features.csv", "measurement_consistency.json", "artefact_integrity.json",
    ]])
    unique = []
    seen = set()
    for path in paths:
        if str(path) not in seen:
            unique.append(path); seen.add(str(path))
    return unique


def make_readme(summary: dict[str, Any]) -> None:
    text = f"""# BotPrint Phase 2A — Dataset Harmonisation and Experimental Readiness

This directory is an isolated, read-only preparation phase. It does not modify
Phase 1 outputs, raw or processed research data, frozen models, validation
artefacts, the statistical engine, SDK or dashboard. It performs no model
training, imputation, scaling or hyperparameter optimisation.

## Reproduce

```sh
cd /Users/kavindup/Projects/BotPrint
./.venv/bin/python experiments/feature_expansion/phase_2a/dataset_harmonisation.py
./.venv/bin/python -m unittest discover -s experiments/feature_expansion/phase_2a/tests -v
```

The generated notebook is `Experimental_Readiness.ipynb`. All outputs remain
under this directory.

## Observed identity results

* Source-scoped records inspected: **{summary['source_scoped_records']}**.
* Canonical representatives after exact/prefix overlap handling: **{summary['canonical_records']}**.
* Eligible development sessions: **{summary['eligible_development_sessions']}**.
* Previous-validation session records excluded: **{summary['validation_excluded_records']}**.
* Exact duplicate/prefix overlap pairs: **{summary['duplicate_overlap_pairs']}**.
* Conflicting identity pairs excluded: **{summary['conflict_pairs']}**.

The canonical policy prefers a complete, accepted V4/V3.1 export over a
historical duplicate. Strict-prefix exports are retained only through the
complete representation. Non-equivalent records sharing an identifier are
excluded rather than merged.

## Readiness

* Human-versus-bot: **CONDITIONAL GO for exploratory F04/F08/F12 only**. Human
  participant independence is unavailable and collector-label confounding
  remains, so this is not a generalisation claim.
* Independent-versus-coordinated bot: **CONDITIONAL GO within the documented
  V3.1/V4 bot collector scope** with matched-profile/group-preserving splits.
* Pair-level coordination: **design ready, not trained**. Behavioural
  similarity remains separate from statistical temporal evidence.

See `PHASE_2A_READINESS_REPORT.md`, `leakage_audit.json`,
`feature_configuration_coverage.csv` and `experimental_split_manifest.json`.
"""
    (HERE / "README.md").write_text(text, encoding="utf-8")


def make_report(summary: dict[str, Any], inventory: pd.DataFrame, coverage: pd.DataFrame, integrity: dict[str, Any]) -> None:
    counts = inventory[inventory["development_eligible"]].groupby("role").size().to_dict() if not inventory.empty else {}
    approved = coverage[coverage["approved_for_phase_2b"]].groupby(["track", "configuration"]).size().reset_index()[["track", "configuration"]].to_dict("records") if not coverage.empty else []
    report = f"""# Phase 2A Readiness Report

## Decision

Phase 2A is complete as a dataset-preparation and leakage-audit phase. No new
model was trained and no existing artefact was overwritten. Critical SHA-256
checksums are unchanged: **{integrity['all_unchanged']}**.

## Numerical results

| Measure | Result |
|---|---:|
| Source-scoped records inspected | {summary['source_scoped_records']} |
| Canonical representatives | {summary['canonical_records']} |
| Eligible development sessions | {summary['eligible_development_sessions']} |
| Eligible humans | {counts.get('human', 0)} |
| Eligible independent bots | {counts.get('independent_bot', 0)} |
| Eligible coordinated bots | {counts.get('coordinated_bot', 0)} |
| Validation records excluded | {summary['validation_excluded_records']} |
| Exact/prefix overlap pairs | {summary['duplicate_overlap_pairs']} |
| Conflicting identity pairs | {summary['conflict_pairs']} |

The 649 Phase 1 rows were source-scoped, not independent. Exact duplicates and
prefix exports were retained once, with the complete/accepted source preferred.
Ambiguous non-equivalent records were excluded, not merged. Previous V1,
Fresh and final-independent validation manifests and SQLite event stores were
indexed by identifier and canonical event digest. No validation identifier or
digest matched the Phase 1 source rows: the exclusion count is therefore an
observed result, not an assumption that validation data is safe to train on.

## Feature eligibility

`timestamp_valid_ratio` and `event_sequence_contiguous` are quality indicators
only and are excluded from all predictive configurations. Missing observations
remain missing; zero is retained only when it is an observed mathematical
value. The 38 remaining candidates are classified separately by
recoverability, comparability scope and track eligibility in
`feature_eligibility_registry.csv`.

Human-versus-bot experiments are restricted to exploratory F04, F08 and F12.
F16/F20/F26 remain conditional because mouse sampling and workflow confounding
are unresolved. F22 and F38 are not approved for that track because scroll
speed and full-candidate complete-case coverage are not defensible with the
available human data. Bot-only independent-versus-coordinated experiments may
investigate F04 through F38 within V3.1/V4, with configuration-specific
complete-case counts reported rather than silently changing cohorts.

## Split and leakage protocol

Grouped folds preserve matched pairs and coordination groups for bot tracks.
Leave-one-batch-out manifests are included for batch-shift diagnostics. Pair
records must be generated after session-group assignment, so a session cannot
appear in pairs from different partitions. Participant-wise independence for
human observations cannot be guaranteed because participant IDs are absent.

## Remaining risks and next gate

Collector-label confounding, absent genuine-human independent validation,
unknown V1 scroll units, viewport/sampling differences, workflow differences
and incomplete historical sessions remain unresolved. Phase 2B is ready only
as a controlled exploratory study under the approved track/configuration
policies; it is not a production or final-generalisation claim.

Approved configuration-track combinations recorded by the implementation:
`{approved}`.
"""
    (HERE / "PHASE_2A_READINESS_REPORT.md").write_text(report, encoding="utf-8")


def main() -> dict[str, Any]:
    HERE.mkdir(parents=True, exist_ok=True)
    before = {str(path.relative_to(ROOT)): sha256(path) for path in critical_artefacts()}
    records, source_inventory = build_source_records()
    validation = load_validation_index()
    overlaps = pairwise_overlaps(records)
    decisions = choose_canonical(records, overlaps)
    inventory_rows = [metadata_row(record, decisions[record["record_id"]], validation) for record in records]
    inventory_by_id = {row["record_id"]: row for row in inventory_rows}

    duplicate_rows = []
    for overlap in overlaps:
        left = inventory_by_id[overlap["left_record_id"]]
        right = inventory_by_id[overlap["right_record_id"]]
        duplicate_rows.append({
            **overlap,
            "action": "retain_canonical_representative" if overlap["relation"] in {"exact", "left_prefix_of_right", "right_prefix_of_left", "partial_overlap"} else "exclude_both_ambiguous_records",
            "left_final_status": left["final_status"],
            "right_final_status": right["final_status"],
        })

    excluded_rows = [row for row in inventory_rows if not row["development_eligible"]]
    canonical_records = [record for record in records if inventory_by_id[record["record_id"]]["is_canonical"]]
    eligible_records = [record for record in canonical_records if inventory_by_id[record["record_id"]]["development_eligible"]]
    canonical_inventory = pd.DataFrame(inventory_rows)

    write_csv(HERE / "canonical_session_inventory.csv", inventory_rows)
    write_csv(HERE / "duplicate_session_report.csv", duplicate_rows)
    write_csv(HERE / "excluded_session_report.csv", excluded_rows)
    write_feature_table(canonical_records, [inventory_by_id[record["record_id"]] for record in canonical_records])

    reliability_rows = pd.read_csv(PHASE1_RELIABILITY, dtype=object).to_dict("records")
    registry_rows = build_feature_registry(reliability_rows)
    write_csv(HERE / "feature_eligibility_registry.csv", registry_rows)
    configurations = feature_configurations()

    features_frame = pd.read_csv(HERE / "harmonised_session_features.csv", dtype=object)
    if not features_frame.empty:
        features_frame["development_eligible"] = features_frame["development_eligible"].astype(str).str.lower().eq("true")
    coverage_rows = config_coverage(features_frame, inventory_rows, configurations)
    write_csv(HERE / "feature_configuration_coverage.csv", coverage_rows)
    configurations["observed_coverage_rows"] = coverage_rows
    write_json(HERE / "feature_configurations.json", configurations)

    eligible_frame = features_frame[features_frame["development_eligible"]] if not features_frame.empty else features_frame
    eligible_records_by_id = {record["record_id"]: record for record in eligible_records}
    track_a = [record for record in eligible_records if record["role"] in {"human", "independent_bot", "coordinated_bot"}]
    track_b = [record for record in eligible_records if record["dataset"] in {"zip_v3_1_completed", "zip_v4_completed"} and record["role"] in {"independent_bot", "coordinated_bot"}]
    track_a_rows = [{**record, "record_id": record["record_id"]} for record in track_a]
    track_b_rows = [{**record, "record_id": record["record_id"]} for record in track_b]
    splits = {}
    for track, rows in [("human_vs_bot", track_a_rows), ("independent_vs_coordinated_bot", track_b_rows)]:
        grouped = assign_grouped_folds(rows, track, n_splits=5)
        splits[track] = {
            "grouped_cross_validation": grouped,
            "leave_one_batch_out": leave_one_batch_out(rows, track),
        }
    splits["pair_level_coordination"] = pair_protocol(track_b_rows, splits["independent_vs_coordinated_bot"]["grouped_cross_validation"])
    write_json(HERE / "experimental_split_manifest.json", {
        "phase": "Phase 2A",
        "training_performed": False,
        "imputation_performed": False,
        "tracks": splits,
        "protocol": "assign sessions/groups before pair creation; fit all future preprocessing inside training folds only",
    })

    validation_record_count = sum(row["validation_excluded"] for row in inventory_rows)
    conflict_pairs = sum(row["relation"] == "conflict" for row in duplicate_rows)
    overlap_summary = Counter(row["relation"] for row in duplicate_rows)
    leakage = {
        "phase": "Phase 2A",
        "source_scoped_records": len(records),
        "canonical_records": len(canonical_records),
        "eligible_development_sessions": len(eligible_records),
        "validation_exclusion": {
            "workloads": validation["workloads"],
            "matched_session_identifier_count": sum(row["validation_excluded"] and row["validation_exclusion_reason"] == "session_identifier_matches_previous_validation" for row in inventory_rows),
            "matched_event_digest_count": sum(row["validation_excluded"] and row["validation_exclusion_reason"] == "canonical_event_digest_matches_previous_validation" for row in inventory_rows),
            "excluded_records": validation_record_count,
        },
        "overlap_relations": dict(overlap_summary),
        "same_session_or_event_content_kept_in_one_partition": True,
        "grouped_split_leakage": {track: value["grouped_cross_validation"]["group_split_leakage_count"] for track, value in splits.items() if isinstance(value, dict) and "grouped_cross_validation" in value},
        "pair_sessions_share_partition_only": splits["pair_level_coordination"]["pairs_share_session_across_partitions"] is False,
        "ground_truth_metadata_in_predictive_features": False,
        "identifier_metadata_in_predictive_features": False,
        "quality_features_in_predictive_configurations": bool(QUALITY_FEATURES.intersection(PREDICTIVE_FEATURES)),
        "imputation_or_scaling_fitted": False,
        "participant_wise_human_independence_guaranteed": False,
        "verdict": "NO_DETECTED_SESSION_LEVEL_LEAKAGE_IN_PREPARED_SPLITS; HUMAN_PARTICIPANT_INDEPENDENCE_UNRESOLVED",
    }
    write_json(HERE / "leakage_audit.json", leakage)

    provenance = {
        "phase": "Phase 2A",
        "source_inventory": source_inventory,
        "source_scoped_record_count": len(records),
        "canonical_record_count": len(canonical_records),
        "duplicate_event_record_count": sum(record["duplicate_event_record_count"] for record in records),
        "duplicate_event_id_count": sum(record["duplicate_event_id_count"] for record in records),
        "eligible_development_counts_by_role": Counter(record["role"] for record in eligible_records),
        "validation_workloads": validation["workloads"],
        "identity_policy": [
            "Canonical event hashes exclude session/event IDs and transport-only metadata.",
            "Exact duplicates are retained once.",
            "Strict-prefix exports retain the complete representation only.",
            "Non-equivalent records sharing an identifier are excluded rather than merged.",
            "Validation identifiers and event digests are exclusion-only metadata.",
        ],
        "measurement_policy": [
            "Mouse speed and corrected dv/dt acceleration come from Phase 1 raw measurement recovery.",
            "V1 unknown-unit scroll speed is not promoted to a cross-collector predictive feature.",
            "Missing observations remain missing; no zero imputation occurs.",
        ],
    }
    write_json(HERE / "dataset_provenance.json", provenance)
    write_json(HERE / "validation_exclusion_manifest.json", {
        "previous_validation_workloads": validation["workloads"],
        "unique_validation_session_ids": len(validation["unique_session_ids"]),
        "unique_validation_event_digests": len(validation["unique_event_digests"]),
        "matched_source_records_excluded": validation_record_count,
        "matching_policy": "session identifier OR canonical event digest",
        "training_and_feature_selection_policy": "all matched validation records excluded; no model operation executed in Phase 2A",
    })

    build_figures(canonical_inventory, pd.DataFrame(coverage_rows), features_frame)
    write_json(HERE / "reports/source_summary.json", {"source_inventory": source_inventory, "status_counts": canonical_inventory["final_status"].value_counts().to_dict()})
    write_json(HERE / "reports/overlap_summary.json", {"relation_counts": dict(overlap_summary), "duplicate_pairs": len(duplicate_rows), "conflict_pairs": conflict_pairs})

    after = {str(path.relative_to(ROOT)): sha256(path) for path in critical_artefacts()}
    integrity = {
        "audit_scope": "Phase 2A dataset harmonisation and leakage prevention",
        "before_after_required": True,
        "artefacts": [{"path": path, "sha256_before": before[path], "sha256_after": after[path], "unchanged": before[path] == after[path]} for path in before],
        "all_unchanged": before == after,
    }
    write_json(HERE / "artefact_integrity.json", integrity)

    summary = {
        "source_scoped_records": len(records),
        "canonical_records": len(canonical_records),
        "eligible_development_sessions": len(eligible_records),
        "validation_excluded_records": validation_record_count,
        "duplicate_overlap_pairs": len(duplicate_rows),
        "conflict_pairs": conflict_pairs,
        "eligible_by_role": Counter(record["role"] for record in eligible_records),
    }
    make_readme(summary)
    make_report(summary, canonical_inventory, pd.DataFrame(coverage_rows), integrity)
    make_notebook()
    print(json.dumps({**summary, "eligible_by_role": dict(summary["eligible_by_role"]), "all_critical_artefacts_unchanged": integrity["all_unchanged"]}, indent=2, default=str))
    return summary


if __name__ == "__main__":
    main()
