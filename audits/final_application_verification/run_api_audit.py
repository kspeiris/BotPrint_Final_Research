"""Execution-based API audit for an isolated local Research Engine database."""
from __future__ import annotations

import json
import sqlite3
import sys
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "audits" / "final_application_verification"
BASE = "http://127.0.0.1:8011"
DB = Path("/private/tmp/botprint-final-application-audit.sqlite")
SID = "runtime-audit-session"
INCOMPLETE = "runtime-audit-incomplete"


def request(method, path, body=None, origin=None):
    data = None if body is None else json.dumps(body, allow_nan=True).encode()
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if origin:
        headers["Origin"] = origin
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            raw = response.read().decode()
            try:
                payload = json.loads(raw) if raw else None
            except json.JSONDecodeError:
                payload = raw
            return response.status, payload
    except urllib.error.HTTPError as error:
        raw = error.read().decode()
        try:
            payload = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            payload = raw
        return error.code, payload


def event(event_id, event_type, timestamp, sequence, session=SID, **extra):
    value = {"EventId": event_id, "SessionId": session, "EventType": event_type, "Timestamp": timestamp, "EventSequenceNumber": sequence}
    value.update(extra)
    return value


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "initial"
    result = {"phase": phase, "base": BASE, "database": str(DB), "checks": {}}
    if phase == "initial":
        status, health = request("GET", "/api/health?utm_source=runtime-audit")
        result["checks"]["health"] = {"status": status, "body": health}
        status, info = request("GET", "/api/model/info")
        result["checks"]["model_info"] = {"status": status, "version": info.get("version") if isinstance(info, dict) else None, "checksum_verified": info.get("checksum_verified") if isinstance(info, dict) else None, "features": len(info.get("feature_order", [])) if isinstance(info, dict) else None}
        valid = [
            event("audit-start", "session_start", 1000, 1, value="start"),
            event("audit-click-1", "click", 1100, 2, ClickIntervalMs=100),
            event("audit-click-2", "click", 1200, 3, ClickIntervalMs=100),
            event("audit-click-3", "click", 1300, 4, ClickIntervalMs=100),
            event("audit-key-1", "keypress", 1400, 5, InterKeyIntervalMs=100),
            event("audit-key-2", "keypress", 1500, 6, InterKeyIntervalMs=100),
            event("audit-key-3", "keypress", 1600, 7, InterKeyIntervalMs=100),
            event("audit-end", "session_end", 1700, 8, value="completed"),
            event("audit-end", "session_end", 1700, 8, value="completed"),
        ]
        status, ingest = request("POST", "/api/events", valid)
        result["checks"]["valid_batch_ack"] = {"status": status, "body": ingest}
        status, malformed = request("POST", "/api/events", {"events": []})
        result["checks"]["empty_batch_rejected"] = {"status": status, "body": malformed}
        conflict = event("audit-click-1", "scroll", 2000, 9)
        status, conflict_body = request("POST", "/api/events", [conflict])
        result["checks"]["conflicting_duplicate_rejected"] = {"status": status, "body": conflict_body}
        status, bad_number = request("POST", "/api/events", [event("audit-nan", "click", float("nan"), 10)])
        result["checks"]["nonfinite_rejected"] = {"status": status, "body": bad_number}
        status, detect = request("POST", "/api/detect/session", {"SessionId": SID})
        result["checks"]["session_inference"] = {"status": status, "outcome": detect.get("outcome") if isinstance(detect, dict) else None, "body": detect}
        incomplete = [event("incomplete-start", "session_start", 3000, 1, session=INCOMPLETE, value="start")]
        status, incomplete_body = request("POST", "/api/events", incomplete)
        result["checks"]["incomplete_session_ingest"] = {"status": status, "body": incomplete_body}
        status, incomplete_detection = request("POST", "/api/detect/session", {"SessionId": INCOMPLETE})
        result["checks"]["incomplete_session_inconclusive"] = {"status": status, "outcome": incomplete_detection.get("outcome") if isinstance(incomplete_detection, dict) else None}
        status, missing = request("GET", "/api/sessions/not-present")
        result["checks"]["unknown_session_404"] = {"status": status, "body": missing}
        status, research_missing = request("GET", "/api/research/sessions/not-present")
        result["checks"]["unknown_research_session_404"] = {"status": status, "body": research_missing}
        status, cors = request("OPTIONS", "/api/health", origin="http://localhost:5173")
        result["checks"]["allowed_cors"] = {"status": status}
        status, blocked_cors = request("OPTIONS", "/api/health", origin="https://not-authorized.example")
        result["checks"]["blocked_cors"] = {"status": status, "body": blocked_cors}
        status, stats = request("GET", "/api/statistics")
        result["checks"]["statistics"] = {"status": status, "body": stats}
        status, coordination = request("GET", "/api/research/coordination")
        result["checks"]["coordination_execution"] = {"status": status, "analysis_status": coordination.get("analysis", {}).get("status") if isinstance(coordination, dict) else None, "candidate_pairs": coordination.get("candidate_discovery", {}).get("candidate_pairs") if isinstance(coordination, dict) else None, "groups": len(coordination.get("groups", [])) if isinstance(coordination, dict) else None}
        with sqlite3.connect(DB) as db:
            result["database_counts_before_restart"] = {"events": db.execute("select count(*) from events").fetchone()[0], "detections": db.execute("select count(*) from detections").fetchone()[0]}
    else:
        for path in ("/api/health", "/api/model/info", "/api/sessions", f"/api/sessions/{SID}", "/api/statistics", "/api/research/coordination"):
            status, body = request("GET", path)
            result["checks"][path] = {"status": status, "has_body": body is not None}
        status, detail = request("GET", f"/api/sessions/{SID}")
        result["recovery"] = {"status": status, "session_id": detail.get("SessionId") if isinstance(detail, dict) else None, "events": detail.get("events") if isinstance(detail, dict) else None, "detection_present": bool(detail.get("detection")) if isinstance(detail, dict) else False}
        with sqlite3.connect(DB) as db:
            result["database_counts_after_restart"] = {"events": db.execute("select count(*) from events").fetchone()[0], "detections": db.execute("select count(*) from detections").fetchone()[0], "integrity": db.execute("pragma integrity_check").fetchone()[0]}
    (OUT / f"api_verification_{phase}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
