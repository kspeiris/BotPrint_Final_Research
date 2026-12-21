"""Explicit local research-mode coordination adapter.

This adapter keeps the frozen V2.2 session result separate from the evaluated
V3.1 statistical coordination detector. It is deliberately opt-in and never
changes the default service classification or enables production detection.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .candidate_index import discover_temporal_candidates, exhaustive_pairs
from .hybrid import complete_link_groups, statistical_edge_score
from .v31 import PAIR_FEATURES_V31, pair_matrix_v31_for_pairs


class ResearchCoordinationDemo:
    """Run the frozen statistical detector over the service's local sessions."""

    VERSION = "final-candidate-freeze-v1"
    THRESHOLD = 0.85
    INDEX_TOLERANCE_MS = 100.0

    def __init__(self, service, enabled=False, root=None):
        self.service = service
        self.enabled = bool(enabled)
        self.root = Path(root or Path(__file__).resolve().parents[1])
        self.metadata_path = self.root / "models" / "research_hybrid" / "hybrid_policy_metadata.json"
        self.freeze_path = self.root / "validation" / "hybrid_refinement" / "candidate_freeze.json"
        self._validate_configuration()

    def _validate_configuration(self):
        if not self.metadata_path.is_file() or not self.freeze_path.is_file():
            raise FileNotFoundError("research candidate freeze metadata is missing")
        metadata = json.loads(self.metadata_path.read_text())
        freeze = json.loads(self.freeze_path.read_text())
        if metadata.get("production_enabled") is not False or freeze.get("production_enabled") is not False:
            raise ValueError("research coordination mode must remain production-disabled")
        candidate = freeze.get("frozen_candidates", {}).get("statistical_temporal", {})
        if candidate.get("threshold") != self.THRESHOLD or candidate.get("index_tolerance_ms") != self.INDEX_TOLERANCE_MS:
            raise ValueError("research detector configuration does not match the frozen candidate")
        if metadata.get("operating_thresholds", {}).get("statistical_temporal") != self.THRESHOLD:
            raise ValueError("research metadata threshold mismatch")

    def _records(self):
        return [{"session_id": sid, "workload": "live-local", "events": events}
                for sid, events in self.service.sessions.items() if events]

    @staticmethod
    def _empty_coordination(reason="no comparable temporal evidence"):
        return {
            "detector": "statistical_temporal_v3_1",
            "role": "primary_experimental_coordination_detector",
            "score": None,
            "evidence_available": False,
            "candidate_group_id": None,
            "limitation": reason,
        }

    def snapshot(self):
        if not self.enabled:
            raise PermissionError("research demonstration mode is disabled; start the backend with --research-demo")
        started = time.perf_counter()
        records = self._records()
        count = len(records)
        all_pairs = exhaustive_pairs(count)
        candidate_started = time.perf_counter()
        candidate_pairs = discover_temporal_candidates(records, self.INDEX_TOLERANCE_MS)
        discovery_ms = (time.perf_counter() - candidate_started) * 1000
        feature_started = time.perf_counter()
        matrix, extracted_pairs, diagnostics = pair_matrix_v31_for_pairs(records, candidate_pairs)
        feature_ms = (time.perf_counter() - feature_started) * 1000
        fields = [dict(zip(PAIR_FEATURES_V31, row)) for row in matrix]
        scores = [statistical_edge_score(field) for field in fields]
        candidate_records = []
        edges = []
        for pair, score, diagnostic in zip(extracted_pairs, scores, diagnostics):
            left, right = pair
            candidate = {
                "left_session_id": records[left]["session_id"],
                "right_session_id": records[right]["session_id"],
                "score": float(score) if diagnostic["eligible"] else None,
                "evidence_available": bool(diagnostic["eligible"]),
                "eligible": bool(diagnostic["eligible"]),
                "selected": bool(diagnostic["eligible"] and score >= self.THRESHOLD),
                "reason": diagnostic.get("reason") or None,
            }
            candidate_records.append(candidate)
            if candidate["selected"]:
                edges.append((left, right, float(score)))
        graph_started = time.perf_counter()
        groups = complete_link_groups(edges, count)
        graph_ms = (time.perf_counter() - graph_started) * 1000
        groups = sorted(groups, key=lambda group: tuple(records[index]["session_id"] for index in group))
        group_by_index = {}
        group_records = []
        for number, group in enumerate(groups, 1):
            group_id = f"research-cl-{number:03d}"
            for index in group:
                group_by_index[index] = group_id
            group_edges = [candidate for candidate in candidate_records
                           if candidate["selected"] and group_id and
                           {candidate["left_session_id"], candidate["right_session_id"]}.issubset(
                               {records[index]["session_id"] for index in group})]
            group_records.append({"id": group_id,
                                  "session_ids": [records[index]["session_id"] for index in group],
                                  "size": len(group), "edges": group_edges,
                                  "group_policy": "complete_link"})
        incident = {index: [] for index in range(count)}
        for pair, score, diagnostic in zip(extracted_pairs, scores, diagnostics):
            if diagnostic["eligible"]:
                incident[pair[0]].append(float(score)); incident[pair[1]].append(float(score))
        session_records = []
        for index, record in enumerate(records):
            stored = self.service.last_detections.get(record["session_id"])
            comparable = bool(incident[index])
            coordination = self._empty_coordination() if not comparable else {
                "detector": "statistical_temporal_v3_1",
                "role": "primary_experimental_coordination_detector",
                "score": max(incident[index], default=0.0),
                "evidence_available": True,
                "candidate_group_id": group_by_index.get(index),
                "threshold": self.THRESHOLD,
                "index_tolerance_ms": self.INDEX_TOLERANCE_MS,
                "group_policy": "complete_link",
                "limitation": "Internal research score; not a calibrated probability or ground-truth label.",
            }
            session_records.append({"SessionId": record["session_id"],
                                    "events": len(record["events"]),
                                    "detection": stored,
                                    "coordination": coordination})
        eligible_pairs = sum(1 for diagnostic in diagnostics if diagnostic["eligible"])
        eligible_sessions = sum(bool(scores_for_session) for scores_for_session in incident.values())
        if not records:
            analysis_status = "no_sessions"
            analysis_reason = "No local sessions with events are available."
        elif not candidate_pairs:
            analysis_status = "completed_no_candidates"
            analysis_reason = "The timestamp index found no cross-session click coincidences within 100 ms."
        elif not eligible_pairs:
            analysis_status = "completed_no_comparable_pairs"
            analysis_reason = "Candidate pairs were found, but both sessions did not pass the ISO-clock/workload eligibility audit."
        elif not edges:
            analysis_status = "completed_no_edges"
            analysis_reason = "Comparable pairs were analysed, but none reached the frozen 0.85 threshold."
        else:
            analysis_status = "completed_with_candidates"
            analysis_reason = "Statistical temporal analysis produced accepted edges under the frozen policy."
        return {
            "mode": "LOCAL_RESEARCH_DEMONSTRATION",
            "enabled": True,
            "production_enabled": False,
            "version": self.VERSION,
            "detector": "Statistical Temporal Analysis",
            "candidate_discovery": {"method": "timestamp_bucket_index", "tolerance_ms": self.INDEX_TOLERANCE_MS,
                                     "candidate_pairs": len(candidate_pairs), "exhaustive_pairs": len(all_pairs),
                                     "reduction_ratio": 1 - len(candidate_pairs) / len(all_pairs) if all_pairs else None,
                                     "eligible_pairs": eligible_pairs, "eligible_sessions": eligible_sessions},
            "analysis": {"status": analysis_status, "reason": analysis_reason,
                         "completed_at": datetime.now(timezone.utc).isoformat(),
                         "source": "current local SQLite sessions"},
            "configuration": {"threshold": self.THRESHOLD, "group_policy": "complete_link",
                              "ml_is_a_mandatory_gate": False,
                              "ml_role": "separate session-level behavioural evidence"},
            "timings_ms": {"candidate_discovery": discovery_ms, "feature_extraction": feature_ms,
                           "graph_construction": graph_ms,
                           "total": (time.perf_counter() - started) * 1000},
            "sessions": session_records,
            "groups": group_records,
            "edges": [candidate for candidate in candidate_records if candidate["selected"]],
            "candidate_pairs": candidate_records,
            "limitations": ["No human ground-truth is inferred from live predictions.",
                            "ML classification and statistical coordination evidence are separate.",
                            "Scores are not calibrated probabilities.",
                            "This is an explicitly enabled local research demonstration."],
        }

    def session_detail(self, session_id):
        snapshot = self.snapshot()
        for row in snapshot["sessions"]:
            if row["SessionId"] == session_id:
                events = self.service.sessions.get(session_id, [])
                safe_events = [{"sequence": event.get("EventSequence"),
                                "type": event.get("EventType"),
                                "timestamp": event.get("Timestamp"),
                                "elapsed_ms": event.get("ElapsedMs"),
                                "page": event.get("Page")} for event in events]
                row["telemetry_counts"] = {event_type: sum(str(event.get("EventType", "")).lower() == event_type
                                                            for event in events)
                                           for event_type in ("mousemove", "click", "keypress", "scroll", "navigation")}
                row["event_timeline"] = safe_events
                row["lifecycle"] = {"started": any(str(event.get("EventType", "")).lower() == "session_start"
                                                     for event in events),
                                     "ended": any(str(event.get("EventType", "")).lower() == "session_end"
                                                   for event in events)}
                stored = self.service._stored_detection(session_id)
                row.update({key: value for key, value in stored.items() if key not in row})
                return row
        raise KeyError("session not found")
