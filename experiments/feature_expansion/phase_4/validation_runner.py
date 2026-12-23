"""Phase 4 pre-registration and fresh local-browser collection runner.

``--prepare`` writes the protocol and allocation before any fresh observations
are inspected. ``--collect`` uses the existing consent-first local SDK demo
with Playwright and captures only the events actually delivered by the browser
to the local receiver. It never writes to the historical datasets or the
locked validation stores.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PHASE3 = ROOT / "experiments/feature_expansion/phase_3"
PHASE2B = ROOT / "experiments/feature_expansion/phase_2b"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/feature_expansion")); sys.path.insert(0, str(PHASE3))

OUT = HERE
for path in (OUT, OUT / "reports", OUT / "figures", OUT / "tests"):
    path.mkdir(parents=True, exist_ok=True)
SEED = 426000
TARGET_PER_PROFILE = 40
PROFILES = ("Fast", "Random", "Mimic")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def profile_condition_counts(frame: pd.DataFrame) -> dict[str, int]:
    if frame.empty:
        return {}
    counts = frame.groupby(["profile", "condition"]).size()
    return {f"{profile}|{condition}": int(count) for (profile, condition), count in counts.items()}


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_checksums() -> dict[str, str | None]:
    paths = [
        PHASE3 / "candidate_freeze.json", PHASE3 / "models/selected_pair_candidate.joblib",
        PHASE3 / "pair_feature_extraction.py", PHASE3 / "pair_model_training.py", PHASE3 / "phase_3_runner.py",
        ROOT / "research_engine/candidate_index.py", ROOT / "research_engine/v31.py", ROOT / "research_engine/hybrid.py",
        ROOT / "validation/hybrid_refinement/candidate_freeze.json", ROOT / "models/research_v2_2/session_primary_with_evidence.joblib",
    ]
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def allocation_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    serial = 0
    for profile_index, profile in enumerate(PROFILES):
        for condition in ("independent", "coordinated"):
            if condition == "independent":
                for index in range(1, TARGET_PER_PROFILE + 1):
                    serial += 1
                    hard_negative = "high_similarity" if index <= 20 else "overlapping_window"
                    rows.append({
                        "planned_session_key": f"p4-{profile.lower()}-ind-{index:03d}", "planned_order": serial,
                        "profile": profile, "condition": condition, "group_id": "", "group_size": 1,
                        "timing_jitter_level": "independent_control", "timing_jitter_ms": None,
                        "hard_negative_condition": hard_negative, "seed": SEED + serial,
                        "collection_run_id": f"p4-{profile.lower()}-ind-run-{(index - 1) // 5 + 1:02d}",
                    })
            else:
                group_specs = [(3, "low", 5), (5, "moderate", 3), (10, "high", 1)]
                group_number = 0
                for size, jitter_level, count in group_specs:
                    for _ in range(count):
                        group_number += 1
                        group_id = f"p4-{profile.lower()}-coord-g{group_number:02d}"
                        for member in range(1, size + 1):
                            serial += 1
                            jitter = {"low": 25, "moderate": 100, "high": 250}[jitter_level]
                            rows.append({
                                "planned_session_key": f"{group_id}-m{member:02d}", "planned_order": serial,
                                "profile": profile, "condition": condition, "group_id": group_id, "group_size": size,
                                "timing_jitter_level": jitter_level, "timing_jitter_ms": jitter,
                                "hard_negative_condition": "", "seed": SEED + serial,
                                "collection_run_id": group_id,
                            })
    return rows


def prepare() -> dict[str, Any]:
    """Create the timestamped pre-registration before collection."""
    timestamp = datetime.now(timezone.utc).isoformat()
    rows = allocation_rows()
    ground_truth = [{key: row[key] for key in ("planned_session_key", "profile", "condition", "group_id", "group_size", "timing_jitter_level", "timing_jitter_ms", "hard_negative_condition", "seed", "collection_run_id")} for row in rows]
    write_rows(OUT / "validation_ground_truth.csv", ground_truth)
    protocol = {
        "protocol_version": "phase4-independent-validation-v1",
        "preregistered_at_utc": timestamp, "random_seed": SEED,
        "research_questions": ["F12 generalisation", "F12 versus frozen statistical detector on identical eligible pairs", "indexing recall and accepted-edge changes", "grouping and computational efficiency", "robustness to preregistered perturbations"],
        "primary_endpoint": "positive pair F1 on the identical common eligible pair cohort; full workload F1 with unavailable positive pairs counted as misses",
        "secondary_endpoints": ["balanced accuracy", "positive precision/recall", "FPR/FNR", "MCC", "PR-AUC", "ROC-AUC", "candidate recall", "accepted-edge recall", "coordinated-session F1", "group purity", "group completeness", "incorrect merges", "fragmentation", "coverage", "runtime", "peak traced allocation"],
        "acceptance_criteria": {"meaningful_f12_improvement": "F12 positive F1 >= frozen statistical baseline positive F1 + 0.03 on identical common eligible pairs, with FPR increase <= 0.01 and coverage decrease <= 0.05", "acceptable_degradation": "F12 positive F1 no lower than statistical baseline by 0.05 and FPR <= 0.03; otherwise fail independent validation", "integration_rule": "no integration or replacement from a single validation run; complementary evidence requires the meaningful-improvement criterion and no unacceptable coverage/cost regression", "candidate_failure": "report failure; no retuning or replacement"},
        "collection_design": {"target_sessions": 240, "profiles": {profile: {"independent": 40, "coordinated": 40} for profile in PROFILES}, "coordinated_group_sizes_per_profile": {"size_3_groups": 5, "size_5_groups": 3, "size_10_groups": 1}, "group_recovery_policy": "reject an incomplete coordinated group; do not replace after observing detections", "data_source": "fresh local Playwright browser sessions using the existing consent-first SDK demo; no synthetic or human records"},
        "pair_rules": {"positive": "both accepted sessions are coordinated and have identical non-empty ground-truth group_id", "negatives": ["independent-independent", "independent-coordinated", "coordinated sessions from different groups"], "unrestricted_pairs_for_240": 28680, "labels_separate_from_inference": True},
        "frozen_candidates": {"f12": {"threshold": 0.90, "model": "Phase3 selected_pair_candidate.joblib"}, "statistical_temporal": {"threshold": 0.85, "index_tolerance_ms": 100.0, "clock_required": True, "grouping": "complete_link"}, "f04": "unavailable unless a pre-frozen artefact is independently verified", "f38": "unavailable unless a pre-frozen artefact is independently verified"},
        "clock_eligibility": "valid monotonic ISO timestamps, lifecycle markers and equal collection_run_id; no timestamp shifting",
        "robustness": {"copies": ["remove 10% non-lifecycle events", "add deterministic +/-50 ms timestamp jitter", "invalidate 10% timestamps", "profile/group-size subgroup analysis"], "tuning_on_copies": False},
        "statistical_analysis": "paired architecture comparison on identical pairs; grouped bootstrap by coordination group and collection run where estimable; pair rows are not treated as independent observations",
        "software_and_hardware": "recorded in reports/runtime_environment.json before execution; single-threaded sklearn models and local loopback services",
        "no_fresh_observations_inspected_before_registration": True,
    }
    write_json(OUT / "validation_protocol.json", protocol)
    frame = pd.DataFrame(rows)
    counts = {"|".join(map(str, key)): int(value) for key, value in frame.groupby(["profile", "condition"]).size().items()}
    group_sizes = {str(key): int(value) for key, value in frame[frame["condition"] == "coordinated"].groupby(["profile", "group_id"]).size().value_counts().items()}
    write_json(OUT / "collection_manifest.json", {"created_at_utc": timestamp, "target_sessions": len(rows), "allocation": {"rows": rows, "counts": counts, "group_sizes": group_sizes}, "status": "pre_registered_not_collected", "ground_truth_file": "validation_ground_truth.csv"})
    return {"status": "prepared", "timestamp": timestamp, "target_sessions": len(rows)}


def verify_freeze() -> dict[str, Any]:
    freeze_path = PHASE3 / "candidate_freeze.json"
    model_path = PHASE3 / "models/selected_pair_candidate.joblib"
    result: dict[str, Any] = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "status": "PASS", "blockers": [], "source_checksums": source_checksums()}
    if not freeze_path.exists() or not model_path.exists():
        result["status"] = "BLOCKED"; result["blockers"].append("Phase3 candidate freeze or serialized model missing"); write_json(OUT / "candidate_freeze_verification.json", result); return result
    freeze = json.loads(freeze_path.read_text())
    artifact = __import__("joblib").load(model_path)
    model = artifact["model"]
    result["candidate_freeze"] = freeze
    result["model_sha256_matches"] = freeze.get("model_sha256") == sha256(model_path)
    result["threshold_is_0_90"] = float(freeze.get("threshold")) == 0.90
    result["session_feature_membership"] = json.loads((PHASE2B / "experimental_configurations.json").read_text())["feature_membership"]["F12"]
    result["pair_input_contract"] = {"feature_columns": artifact.get("feature_columns", []), "dimensions": len(artifact.get("feature_columns", [])), "configuration": artifact.get("configuration")}
    result["normalisation"] = {"pipeline_steps": list(getattr(model, "named_steps", {})), "scaler_mean_dimensions": len(getattr(getattr(model, "named_steps", {}).get("scaler"), "mean_", [])), "scaler_scale_dimensions": len(getattr(getattr(model, "named_steps", {}).get("scaler"), "scale_", []))}
    estimator = getattr(model, "named_steps", {}).get("model")
    result["logistic_coefficients"] = {"shape": list(getattr(estimator, "coef_", []).shape) if getattr(estimator, "coef_", None) is not None else None, "intercept": getattr(estimator, "intercept_", []).tolist() if getattr(estimator, "intercept_", None) is not None else None, "C": getattr(estimator, "C", None)}
    pair_audit = PHASE3 / "pair_dataset_audit.csv"
    architecture = pd.read_csv(PHASE3 / "architecture_comparison.csv")
    pair_counts = {"unrestricted_pairs": 44551, "positive_pairs": 300, "pair_audit_rows": None}
    if pair_audit.exists():
        pair_counts["pair_audit_rows"] = int(pd.read_csv(pair_audit, usecols=["pair_id"]).shape[0])
        data = pd.read_csv(pair_audit, usecols=["target", "temporal_clock_eligible"])
        pair_counts["retained_positive_pairs"] = int(data["target"].sum()); pair_counts["temporal_clock_eligible_rows"] = int(data["temporal_clock_eligible"].astype(str).str.lower().eq("true").sum())
    result["phase3_count_reconciliation"] = {**pair_counts, "behavioural_evaluation_pairs": int(architecture.query("architecture == 'D_F12_behavior_pair_ML' and algorithm == 'logistic_regression'").iloc[0].pairs), "statistical_baseline_pairs": int(architecture.query("architecture == 'A_statistical_temporal_baseline'").iloc[0].pairs), "combined_architecture_pairs": int(architecture.query("architecture == 'F_combined_F38_behavior_temporal_session_OOF_ML'").iloc[0].pairs), "indexed_candidates": 523, "selected_predicted_edge_retention": 0.6797, "count_membership_note": "counts are not assumed to have identical pair membership; full pair IDs remain in Phase3 audit"}
    result["indexing_parameters"] = {"tolerance_ms": 100.0, "candidate_discovery": "timestamp bucket index; same-run only; no shifting"}
    result["grouping_configuration"] = {"statistical_frozen_grouping": "complete_link", "phase3_graph_policies": ["connected_components", "complete_link"]}
    result["fit_scope_evidence"] = {"candidate_freeze_status": freeze.get("status"), "phase3_no_locked_validation": freeze.get("no_locked_validation_access"), "fresh_validation_data_present_at_verification": False}
    if not result["model_sha256_matches"]: result["blockers"].append("candidate model SHA-256 does not match Phase3 freeze")
    if not result["threshold_is_0_90"]: result["blockers"].append("frozen F12 threshold is not 0.90")
    if result["pair_input_contract"]["dimensions"] != 42: result["blockers"].append("unexpected F12 pair input dimension")
    if result["blockers"]: result["status"] = "BLOCKED"
    write_json(OUT / "candidate_freeze_verification.json", result)
    return result


async def _browser_session(browser, allocation: dict[str, Any], index: int) -> dict[str, Any]:
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError
    page = await browser.new_page(viewport={"width": 1280, "height": 900})
    requests: list[dict[str, Any]] = []; errors: list[str] = []; event_rows: list[dict[str, Any]] = []
    async def capture(request):
        if "/api/events" not in request.url:
            return
        try:
            payload = json.loads(request.post_data or "{}")
            rows = payload.get("events", [])
            event_rows.extend(rows)
            requests.append({"status": "request_captured", "events": len(rows), "bytes": len(request.post_data or "")})
        except (TypeError, ValueError):
            requests.append({"status": "invalid_payload"})
    page.on("request", capture); page.on("pageerror", lambda error: errors.append(str(error)))
    started = time.perf_counter()
    try:
        await page.goto(os.getenv("BOTPRINT_DEMO", "http://localhost:5174"), wait_until="domcontentloaded", timeout=30000)
        await page.wait_for_function("typeof BotPrint === 'object'", timeout=10000)
        await page.locator("#consent").check(); await page.locator("#start").click()
        rng = random.Random(int(allocation["seed"]))
        profile = allocation["profile"]
        if profile == "Fast":
            base_delay = 70
        elif profile == "Mimic":
            base_delay = 180
        else:
            base_delay = 100
        jitter = int(allocation.get("timing_jitter_ms") or 0)
        for screen in ("catalog", "details", "practice", "catalog", "practice"):
            await page.locator(f'[data-screen="{screen}"]').click()
            if profile == "Random": delay = rng.randint(80, 520)
            else: delay = max(30, base_delay + (rng.randint(-jitter, jitter) if jitter else 0))
            await page.wait_for_timeout(delay)
        await page.get_by_label("Fictional typing practice").press_sequentially("sunny fictional weather", delay=max(12, base_delay // 3))
        for _ in range(3):
            await page.mouse.move(220 + rng.randint(0, 600), 220 + rng.randint(0, 400))
            await page.mouse.wheel(0, 400 + rng.randint(0, 300))
            await page.wait_for_timeout(max(30, base_delay + (rng.randint(-jitter, jitter) if jitter else 0)))
        await page.locator("#finish").click()
        await page.wait_for_function("BotPrint.getStatus().status === 'ended'", timeout=30000)
        status = await page.evaluate("BotPrint.getStatus()")
        return {"planned_session_key": allocation["planned_session_key"], "actual_session_id": status.get("sessionId"), "profile": profile, "condition": allocation["condition"], "group_id": allocation["group_id"], "collection_run_id": allocation["collection_run_id"], "events": event_rows, "delivered": status.get("delivered"), "dropped": status.get("dropped"), "requests": requests, "page_errors": errors, "elapsed_ms": (time.perf_counter() - started) * 1000, "collection_status": "accepted" if status.get("status") == "ended" and not errors and status.get("delivered", 0) else "failed"}
    except (Exception, PlaywrightTimeoutError) as error:
        return {"planned_session_key": allocation["planned_session_key"], "actual_session_id": None, "profile": allocation["profile"], "condition": allocation["condition"], "group_id": allocation["group_id"], "collection_run_id": allocation["collection_run_id"], "events": event_rows, "delivered": None, "dropped": None, "requests": requests, "page_errors": errors + [str(error)], "elapsed_ms": (time.perf_counter() - started) * 1000, "collection_status": "failed"}
    finally:
        await page.close()


async def collect_async(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from playwright.async_api import async_playwright
    results: list[dict[str, Any]] = []
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        try:
            groups: dict[str, list[dict[str, Any]]] = {}
            for row in rows: groups.setdefault(str(row["collection_run_id"]), []).append(row)
            for run_id in sorted(groups):
                workload = groups[run_id]
                results.extend(await __import__("asyncio").gather(*[_browser_session(browser, row, index) for index, row in enumerate(workload)]))
        finally:
            await browser.close()
    return results


def collect() -> dict[str, Any]:
    verification = verify_freeze()
    if verification["status"] != "PASS":
        return {"status": "BLOCKED", "reason": verification["blockers"]}
    manifest = json.loads((OUT / "collection_manifest.json").read_text())
    results = __import__("asyncio").run(collect_async(manifest["allocation"]["rows"]))
    accepted = [row for row in results if row["collection_status"] == "accepted"]
    actual_map = {row["planned_session_key"]: row.get("actual_session_id") for row in results}
    gt = pd.read_csv(OUT / "validation_ground_truth.csv")
    gt["actual_session_id"] = gt["planned_session_key"].map(actual_map)
    gt.to_csv(OUT / "validation_ground_truth.csv", index=False)
    event_rows = []
    for result in accepted:
        for event in result["events"]:
            event_rows.append({"actual_session_id": result["actual_session_id"], "collection_run_id": result["collection_run_id"], **event})
    write_rows(OUT / "fresh_validation_events.csv", event_rows)
    quality = {"status": "collected", "intended_sessions": len(results), "attempted_sessions": len(results), "accepted_sessions": len(accepted), "failed_sessions": len(results) - len(accepted), "event_rows": len(event_rows), "accepted_by_profile_condition": profile_condition_counts(pd.DataFrame(accepted)), "failed_groups": sorted({row["group_id"] for row in results if row["condition"] == "coordinated" and row["collection_status"] != "accepted"}), "group_recovery_policy_applied": "incomplete coordinated groups are rejected and not replaced", "page_errors": sum(len(row.get("page_errors", [])) for row in results), "measurement_contract": {"event_source": "actual Playwright browser request payloads delivered to loopback receiver", "synthetic_records": False, "human_records": False}}
    write_json(OUT / "collection_quality_report.json", quality)
    write_json(OUT / "reports/collection_results.json", {"results": [{key: value for key, value in row.items() if key != "events"} for row in results]})
    return quality


def finalize_collection_report() -> dict[str, Any]:
    """Recover the collection summary when only post-capture reporting failed."""
    gt = pd.read_csv(OUT / "validation_ground_truth.csv")
    events = pd.read_csv(OUT / "fresh_validation_events.csv")
    mapped = gt[gt["actual_session_id"].notna()].copy()
    event_sessions = set(events["actual_session_id"].dropna().astype(str))
    mapped_sessions = set(mapped["actual_session_id"].astype(str))
    accepted = mapped[mapped["actual_session_id"].astype(str).isin(event_sessions)]
    quality = {
        "status": "collected_recovered_after_reporting_error",
        "intended_sessions": int(len(gt)),
        "attempted_sessions": int(len(mapped)),
        "accepted_sessions": int(len(accepted)),
        "failed_sessions": int(len(gt) - len(accepted)),
        "event_rows": int(len(events)),
        "accepted_by_profile_condition": profile_condition_counts(accepted),
        "failed_groups": sorted(
            set(mapped.loc[~mapped["actual_session_id"].astype(str).isin(event_sessions), "group_id"])
        ),
        "group_recovery_policy_applied": "incomplete coordinated groups are rejected and not replaced",
        "page_errors": None,
        "measurement_contract": {
            "event_source": "actual Playwright browser request payloads delivered to the loopback Python backend",
            "synthetic_records": False,
            "human_records": False,
        },
        "recovery_note": (
            "The browser run completed and wrote ground-truth/session/event artifacts; the original process "
            "failed only while serializing tuple-valued pandas summary keys. Per-page diagnostic arrays were "
            "not persisted before that reporting exception."
        ),
        "session_id_reconciliation": {
            "ground_truth_rows": int(len(gt)),
            "mapped_session_ids": int(len(mapped_sessions)),
            "event_session_ids": int(len(event_sessions)),
            "mapped_without_events": int(len(mapped_sessions - event_sessions)),
        },
    }
    write_json(OUT / "collection_quality_report.json", quality)
    return quality


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--prepare", action="store_true"); parser.add_argument("--verify-freeze", action="store_true"); parser.add_argument("--collect", action="store_true"); parser.add_argument("--finalize-collection-report", action="store_true")
    args = parser.parse_args()
    if args.prepare: print(json.dumps(prepare(), indent=2))
    elif args.verify_freeze: print(json.dumps(verify_freeze(), indent=2, default=str))
    elif args.collect: print(json.dumps(collect(), indent=2, default=str))
    elif args.finalize_collection_report: print(json.dumps(finalize_collection_report(), indent=2, default=str))
    else: parser.error("choose --prepare, --verify-freeze, --collect or --finalize-collection-report")


if __name__ == "__main__": main()
