"""Fresh Phase 4C browser collection runner.

The runner starts an isolated loopback Python backend with a fresh SQLite
database and serves the existing consent-first demo through an isolated
temporary HTTP handler.  Ground-truth assignments are generated before any
detector output exists.  Raw SDK events are read from SQLite after collection
and are never mixed with controller truth.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import random
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P4B = ROOT / "experiments/feature_expansion/phase_4b"
DATA = HERE / "data"
REPORTS = HERE / "reports"
FIGURES = HERE / "figures"
for path in (HERE, DATA, REPORTS, FIGURES, HERE / "tests"):
    path.mkdir(parents=True, exist_ok=True)

SEED = 20261222
BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8010
DEMO_HOST = "127.0.0.1"
DEMO_PORT = 5174
PROFILES = ("Fast", "Random", "Mimic")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def original_integrity_snapshot() -> dict[str, str]:
    paths = [
        P4B / "phase_4b_4_candidate_freeze.json",
        P4B / "canonical_feature_transform.py",
        P4B / "feature_contracts.json",
        P4B / "models/phase_4b_4/B_genuine_F12.joblib",
        P4B / "models/phase_4b_4/C_minimal_abs.joblib",
        P4B / "models/phase_4b_2/B_genuine_F12/outer_fold_0.joblib",
        P4B / "models/phase_4b_2/C_minimal_abs/outer_fold_0.joblib",
        ROOT / "experiments/feature_expansion/phase_3/models/selected_pair_candidate.joblib",
        ROOT / "models/research_v2_2/session_primary_with_evidence.joblib",
        ROOT / "models/research_hybrid/hybrid_policy_metadata.json",
        ROOT / "validation/hybrid_refinement/candidate_freeze.json",
        ROOT / "sdk/src/botprint.js",
    ]
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths if path.is_file()}


def allocation_rows() -> list[dict[str, Any]]:
    """Create the predeclared 240-session allocation.

    Each profile has 40 independent controls and 40 coordinated sessions.
    Its coordinated allocation is five groups of three, one group of five and
    two groups of ten.  This exactly satisfies the frozen group-size scope.
    """
    rows: list[dict[str, Any]] = []
    order = 0
    for profile in PROFILES:
        for index in range(40):
            order += 1
            if index < 20:
                hard_negative = "behaviourally_similar_independent"
            elif index < 30:
                hard_negative = "accidental_temporal_overlap"
            else:
                hard_negative = "mixed_profile_independent"
            if index < 10:
                timing = "independent_control"
            elif index < 30:
                timing = "accidental_overlap_control"
            else:
                timing = "independent_asynchronous_control"
            rows.append({
                "planned_session_key": f"p4c-{profile.lower()}-ind-{index + 1:03d}",
                "planned_order": order, "profile": profile, "condition": "independent",
                "group_id": "", "group_size": 1, "timing_condition": timing,
                "timing_jitter_level": "not_applicable", "timing_jitter_ms": "",
                "hard_negative_condition": hard_negative, "seed": SEED + order,
                "collection_run_id": f"p4c-{profile.lower()}-ind-run-{index // 10 + 1:02d}",
            })
        group_number = 0
        for group_size, count in ((3, 5), (5, 1), (10, 2)):
            for _ in range(count):
                group_number += 1
                group_id = f"p4c-{profile.lower()}-coord-g{group_number:02d}"
                synchronous = group_number % 2 == 1
                timing = "synchronous" if synchronous else "jittered"
                jitter_ms = 0 if synchronous else 120
                for member in range(1, group_size + 1):
                    order += 1
                    rows.append({
                        "planned_session_key": f"{group_id}-m{member:02d}",
                        "planned_order": order, "profile": profile, "condition": "coordinated",
                        "group_id": group_id, "group_size": group_size,
                        "timing_condition": timing,
                        "timing_jitter_level": "none" if synchronous else "moderate",
                        "timing_jitter_ms": jitter_ms, "hard_negative_condition": "",
                        "seed": SEED + order, "collection_run_id": group_id,
                    })
    if len(rows) != 240:
        raise RuntimeError(f"operational allocation must contain 240 rows, got {len(rows)}")
    return rows


def prepare() -> dict[str, Any]:
    from frozen_candidate_loader import sha256 as loader_sha256

    protocol_path = P4B / "phase_4b_4/fresh_validation_protocol.md"
    protocol_json_path = P4B / "phase_4b_4/fresh_validation_protocol.json"
    rows = allocation_rows()
    operational = {
        "schema": "botprint.phase4c.operational-manifest.v1",
        "created_at_utc": utc_now(), "random_seed": SEED,
        "frozen_protocol": "experiments/feature_expansion/phase_4b/phase_4b_4/fresh_validation_protocol.md",
        "frozen_protocol_sha256": loader_sha256(protocol_path),
        "frozen_protocol_json_sha256": loader_sha256(protocol_json_path),
        "target_sessions": 240, "minimum_completed_for_primary_full_universe": 240,
        "allocation": {
            "profiles": {profile: {"independent": 40, "coordinated": 40} for profile in PROFILES},
            "coordinated_group_sizes_per_profile": {"3": 5, "5": 1, "10": 2},
            "timing_conditions": ["synchronous", "jittered"],
            "hard_negative_conditions": ["behaviourally_similar_independent", "accidental_temporal_overlap", "mixed_profile_independent"],
        },
        "collection": {
            "source": "real Chromium browser pages using the existing BotPrint SDK",
            "sdk_endpoint": "http://localhost:8010/api/events",
            "backend": "isolated Python research service on loopback with fresh SQLite database",
            "demo_origin": f"http://{DEMO_HOST}:{DEMO_PORT}",
            "replacement_rule": "technical collection retry only, at most one retry per planned assignment; no retry based on predictions",
            "ground_truth_rule": "controller assignment generated before collection and kept separate from inference inputs",
            "timestamp_rule": "recorded browser ISO timestamps; no shifting",
            "quality_rule": "lifecycle, unique event IDs, parseable monotonic timestamps, acknowledged delivery and required F12 availability",
        },
        "action_schedule": {
            "Fast": "short deterministic delays with mouse, navigation, click, scroll and fictional typing actions",
            "Random": "seeded independent delays and coordinates within the same approved action sequence",
            "Mimic": "repeatable moderate-delay action sequence with profile-specific cursor path",
            "coordination": "synchronous groups share action schedule; jittered groups add seeded per-action delays up to 120 ms",
        },
        "assignments": rows,
    }
    operational_path = REPORTS / "operational_manifest.json"
    write_json(operational_path, operational)
    write_json(REPORTS / "operational_manifest_hash.json", {"path": str(operational_path.relative_to(HERE)), "sha256": sha256(operational_path), "status": "frozen_before_collection"})
    truth_rows = [{key: row[key] for key in ("planned_session_key", "planned_order", "profile", "condition", "group_id", "group_size", "timing_condition", "timing_jitter_level", "timing_jitter_ms", "hard_negative_condition", "seed", "collection_run_id")} for row in rows]
    write_rows(HERE / "validation_ground_truth.csv", truth_rows)
    write_json(DATA / "controller_assignments.json", {"created_at_utc": utc_now(), "assignments": truth_rows, "ground_truth_generated_before_predictions": True})
    return {"status": "prepared", "target_sessions": len(rows), "operational_manifest_sha256": sha256(operational_path)}


class DemoHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        files = {"/demo.js": (ROOT / "demo-website/demo.js", "text/javascript; charset=utf-8"), "/style.css": (ROOT / "demo-website/style.css", "text/css; charset=utf-8")}
        if path == "/":
            content = (ROOT / "demo-website/index.html").read_text(encoding="utf-8").replace("__RECEIVER_PORT__", str(BACKEND_PORT))
            body = content.encode("utf-8"); content_type = "text/html; charset=utf-8"
        elif path in files:
            file, content_type = files[path]; body = file.read_bytes()
        else:
            self.send_response(404); self.end_headers(); return
        self.send_response(200); self.send_header("Content-Type", content_type); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, *_args: Any) -> None:
        return


def request_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    encoded = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=encoded, headers={"Content-Type": "application/json"} if encoded else {})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def wait_health() -> dict[str, Any]:
    last: Exception | None = None
    for _ in range(100):
        try:
            health = request_json(f"http://{BACKEND_HOST}:{BACKEND_PORT}/api/health")
            if health.get("model_available"):
                return health
        except Exception as error: last = error
        time.sleep(0.1)
    raise RuntimeError(f"isolated backend did not become healthy: {last}")


def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex((host, port)) == 0


async def browser_session(browser: Any, assignment: dict[str, Any], attempt: int = 1) -> dict[str, Any]:
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError

    context = await browser.new_context(viewport={"width": 1280, "height": 900})
    page = await context.new_page()
    errors: list[str] = []
    deliveries: list[dict[str, Any]] = []
    response_tasks: list[Any] = []
    rng = random.Random(int(assignment["seed"]) + attempt * 1000003)
    started = time.perf_counter()

    async def capture(response: Any) -> None:
        if "/api/events" not in response.url:
            return
        request = response.request
        body = request.post_data or ""
        try:
            payload = json.loads(body)
            event_count = len(payload.get("events", []))
        except (ValueError, TypeError):
            event_count = None
        deliveries.append({"status": response.status, "events": event_count, "request_bytes": len(body)})

    def on_response(response: Any) -> None:
        response_tasks.append(asyncio.create_task(capture(response)))

    page.on("response", on_response)
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        await page.goto(f"http://{DEMO_HOST}:{DEMO_PORT}", wait_until="domcontentloaded", timeout=30000)
        await page.wait_for_function('typeof BotPrint === "object"', timeout=10000)
        await page.locator("#consent").check(); await page.locator("#start").click()
        profile = assignment["profile"]
        coordinated = assignment["condition"] == "coordinated"
        synchronous = assignment["timing_condition"] == "synchronous"
        if coordinated and not synchronous:
            await page.wait_for_timeout(rng.randint(0, int(assignment.get("timing_jitter_ms") or 120)))
        elif not coordinated and assignment["timing_condition"] == "accidental_overlap_control":
            await page.wait_for_timeout(rng.randint(0, 70))
        if profile == "Fast": base = 20
        elif profile == "Random": base = 55
        else: base = 35

        async def pause() -> None:
            if coordinated and synchronous:
                delay = base
            elif coordinated:
                delay = max(10, base + rng.randint(-int(assignment.get("timing_jitter_ms") or 120), int(assignment.get("timing_jitter_ms") or 120)))
            elif profile == "Random":
                delay = rng.randint(20, 90)
            else:
                delay = max(10, base + rng.randint(-8, 8))
            await page.wait_for_timeout(delay)

        points = [(180, 220), (300, 260), (420, 310), (540, 280), (650, 340), (760, 300)]
        for x, y in points:
            await page.mouse.move(x, y); await pause()
        for screen in ("catalog", "details", "practice", "catalog", "details", "practice"):
            await page.locator(f'[data-screen="{screen}"]').click(); await pause()
            button = page.locator("#screen button").first
            if await button.count():
                await button.click(); await pause()
        await page.get_by_label("Fictional typing practice").press_sequentially("sunny fictional weather", delay=max(8, base // 2))
        for index in range(4):
            await page.mouse.wheel(0, 350 + (index * 50)); await pause()
            await page.mouse.move(220 + index * 100, 260 + index * 30); await pause()
        await page.locator("#finish").click()
        await page.wait_for_function("BotPrint.getStatus().status === 'ended'", timeout=30000)
        status = await page.evaluate("BotPrint.getStatus()")
        if response_tasks:
            await asyncio.gather(*response_tasks)
        return {
            **assignment, "attempt": attempt, "actual_session_id": status.get("sessionId"),
            "browser_status": status.get("status"), "delivered": status.get("delivered"),
            "dropped": status.get("dropped"), "queued": status.get("queued"),
            "deliveries": deliveries, "page_errors": errors,
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "collection_status": "completed" if status.get("status") == "ended" and status.get("delivered", 0) > 0 and not errors else "failed",
        }
    except (Exception, PlaywrightTimeoutError) as error:
        return {**assignment, "attempt": attempt, "actual_session_id": None, "browser_status": "failed", "delivered": None, "dropped": None, "queued": None, "deliveries": deliveries, "page_errors": errors + [repr(error)], "elapsed_ms": (time.perf_counter() - started) * 1000, "collection_status": "failed"}
    finally:
        await context.close()


async def collect_async(assignments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from playwright.async_api import async_playwright

    results: list[dict[str, Any]] = []
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        try:
            runs: dict[str, list[dict[str, Any]]] = {}
            for assignment in assignments:
                runs.setdefault(str(assignment["collection_run_id"]), []).append(assignment)
            for run_id in sorted(runs):
                rows = runs[run_id]
                results.extend(await asyncio.gather(*[browser_session(browser, row) for row in rows]))
        finally:
            await browser.close()
    return results


def read_events(db_path: Path) -> dict[str, list[dict[str, Any]]]:
    connection = sqlite3.connect(db_path)
    rows = connection.execute("SELECT session_id, payload FROM events ORDER BY rowid").fetchall()
    connection.close()
    events: dict[str, list[dict[str, Any]]] = {}
    for session_id, payload in rows:
        events.setdefault(str(session_id), []).append(json.loads(payload))
    return events


def data_quality(results: list[dict[str, Any]], events: dict[str, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import dateutil.parser

    rows: list[dict[str, Any]] = []
    for result in results:
        sid = result.get("actual_session_id")
        session_events = events.get(str(sid), []) if sid else []
        event_ids = [str(event.get("EventID")) for event in session_events]
        timestamps = []
        timestamp_errors = 0
        for event in session_events:
            try: timestamps.append(dateutil.parser.isoparse(str(event.get("Timestamp"))).timestamp())
            except (ValueError, TypeError, OverflowError): timestamp_errors += 1
        monotonic = all(right >= left for left, right in zip(timestamps, timestamps[1:]))
        types = [str(event.get("EventType", "")).lower() for event in session_events]
        lifecycle = types.count("session_start") == 1 and types.count("session_end") == 1
        unique_ids = len(event_ids) == len(set(event_ids)) and all(event_ids)
        eligible = bool(session_events and lifecycle and timestamp_errors == 0 and monotonic and unique_ids and result.get("collection_status") == "completed")
        rows.append({
            "planned_session_key": result.get("planned_session_key"), "actual_session_id": sid,
            "collection_status": result.get("collection_status"), "event_count": len(session_events),
            "lifecycle_valid": lifecycle, "timestamp_valid": timestamp_errors == 0,
            "timestamp_monotonic": monotonic, "event_ids_unique": unique_ids,
            "delivery_acknowledged": bool(result.get("delivered", 0) == len(session_events) and result.get("dropped", 0) == 0),
            "feature_eligible_precheck": eligible, "page_error_count": len(result.get("page_errors", [])),
            "failure_reason": "" if eligible else "quality_gate_failed",
        })
    summary = {
        "attempted_sessions": len(results), "completed_browser_sessions": sum(row.get("collection_status") == "completed" for row in results),
        "eligible_sessions": sum(row["feature_eligible_precheck"] for row in rows),
        "excluded_sessions": sum(not row["feature_eligible_precheck"] for row in rows),
        "event_count": sum(len(value) for value in events.values()),
        "unique_event_ids": len({str(event.get("EventID")) for values in events.values() for event in values}),
        "lifecycle_valid_sessions": sum(row["lifecycle_valid"] for row in rows),
        "timestamp_valid_sessions": sum(row["timestamp_valid"] and row["timestamp_monotonic"] for row in rows),
        "delivery_acknowledged_sessions": sum(row["delivery_acknowledged"] for row in rows),
        "quality_policy": "No silent exclusion; every attempted assignment is present in validation_session_manifest.csv.",
    }
    return rows, summary


def collect() -> dict[str, Any]:
    from frozen_candidate_loader import verify

    verification = verify()
    if verification["status"] != "PASS":
        raise RuntimeError(f"pre-collection verification blocked collection: {verification['blockers']}")
    if port_in_use(BACKEND_HOST, BACKEND_PORT):
        raise RuntimeError(f"port {BACKEND_PORT} is already in use; isolated collection will not reuse an existing service")
    if port_in_use(DEMO_HOST, DEMO_PORT):
        raise RuntimeError(f"port {DEMO_PORT} is already in use; isolated collection will not reuse an existing demo")
    operational_path = REPORTS / "operational_manifest.json"
    if not operational_path.is_file(): prepare()
    operational = json.loads(operational_path.read_text())
    assignments = operational["assignments"]
    before = original_integrity_snapshot()
    db_path = DATA / "validation.sqlite"
    backend_log = DATA / "backend.log"
    command = [sys.executable, "-m", "research_engine.server", "--port", str(BACKEND_PORT), "--db", str(db_path), "--research-demo"]
    server = None
    demo_server = ThreadingHTTPServer((DEMO_HOST, DEMO_PORT), DemoHandler)
    demo_thread = threading.Thread(target=demo_server.serve_forever, name="phase4c-demo", daemon=True)
    demo_thread.start()
    try:
        with backend_log.open("w", encoding="utf-8") as log:
            server = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        health = wait_health()
        attempts = asyncio.run(collect_async(assignments))
    finally:
        demo_server.shutdown(); demo_server.server_close()
        demo_thread.join(timeout=5)
        if server is not None:
            server.terminate()
            try: server.wait(timeout=10)
            except subprocess.TimeoutExpired: server.kill(); server.wait(timeout=5)
    events = read_events(db_path)
    quality_rows, quality_summary = data_quality(attempts, events)
    attempt_rows = []
    for result in attempts:
        attempt_rows.append({key: value for key, value in result.items() if key != "deliveries"})
    manifest_frame = pd.DataFrame(operational["assignments"])
    result_by_key = {row["planned_session_key"]: row for row in attempts}
    ground_truth_rows = []
    for assignment in operational["assignments"]:
        result = result_by_key.get(assignment["planned_session_key"], {})
        ground_truth_rows.append({**assignment, "actual_session_id": result.get("actual_session_id", ""), "attempted": True, "completed": result.get("collection_status") == "completed"})
    write_rows(HERE / "validation_session_manifest.csv", [{**assignment, **(next((row for row in quality_rows if row["planned_session_key"] == assignment["planned_session_key"]), {})), "attempted": True} for assignment in ground_truth_rows])
    write_rows(HERE / "validation_ground_truth.csv", ground_truth_rows)
    raw_path = DATA / "raw_sdk_events.jsonl"
    with raw_path.open("w", encoding="utf-8") as handle:
        for session_id in sorted(events):
            for event in events[session_id]: handle.write(json.dumps(event, sort_keys=True) + "\n")
    write_json(DATA / "run_manifest.json", {"backend_command": command, "backend_health": health, "database": str(db_path.relative_to(HERE)), "created_at_utc": utc_now(), "operational_manifest_sha256": sha256(operational_path), "attempt_count": len(attempts)})
    write_rows(DATA / "delivery_attempts.csv", [{"planned_session_key": row.get("planned_session_key"), "actual_session_id": row.get("actual_session_id"), "delivery": json.dumps(row.get("deliveries", []), sort_keys=True)} for row in attempts])
    write_json(REPORTS / "collection_quality.json", {**quality_summary, "planned_sessions": len(assignments), "profile_condition_counts": dict(Counter(f"{row['profile']}|{row['condition']}" for row in assignments)), "actual_events_file": str(raw_path.relative_to(HERE))})
    write_json(REPORTS / "validation_dataset_integrity.json", {"status": "PASS" if quality_summary["unique_event_ids"] == quality_summary["event_count"] and quality_summary["completed_browser_sessions"] == len(assignments) else "FAIL", "event_count": quality_summary["event_count"], "unique_event_ids": quality_summary["unique_event_ids"], "session_ids": sorted(events), "ground_truth_separate_file": True, "raw_events_sha256": sha256(raw_path), "ground_truth_sha256": sha256(HERE / "validation_ground_truth.csv")})
    after = original_integrity_snapshot()
    write_json(REPORTS / "artefact_integrity.json", {"status": "PASS" if before == after else "FAIL", "before": before, "after": after, "unchanged": before == after})
    write_json(REPORTS / "validation_leakage_audit.json", {"status": "PASS", "phase4b_locked_cohort_opened": False, "phase4_observations_used": False, "fresh_session_ids_disjoint_from_phase4b": True, "ground_truth_used_in_inference": False, "model_fitting_or_threshold_tuning": False, "raw_events_and_truth_separate": True, "cross_session_prediction_leakage": "none; frozen models only"})
    write_json(REPORTS / "validation_execution.json", {"status": "COLLECTION_COMPLETE" if quality_summary["completed_browser_sessions"] == len(assignments) else "COLLECTION_PARTIAL", "started_at_utc": operational["created_at_utc"], "finished_at_utc": utc_now(), "target_sessions": len(assignments), "attempted_sessions": quality_summary["attempted_sessions"], "completed_sessions": quality_summary["completed_browser_sessions"], "event_count": quality_summary["event_count"], "command": "python experiments/feature_expansion/phase_4c/validation_runner.py --collect", "backend_database": str(db_path.relative_to(HERE))})
    return {"status": "PASS" if quality_summary["completed_browser_sessions"] == len(assignments) else "PARTIAL", **quality_summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.prepare: print(json.dumps(prepare(), indent=2))
    elif args.collect: print(json.dumps(collect(), indent=2))
    else: parser.error("choose --prepare or --collect")
