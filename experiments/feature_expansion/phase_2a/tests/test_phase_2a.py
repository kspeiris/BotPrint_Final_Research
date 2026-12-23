from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


PHASE2A = Path(__file__).resolve().parents[1]
PHASE1 = PHASE2A.parent
sys.path.insert(0, str(PHASE2A))
sys.path.insert(0, str(PHASE1))

from deduplication import choose_canonical, event_hashes, pairwise_overlaps, session_digest  # noqa: E402
from feature_eligibility import CONFIGURATIONS, PREDICTIVE_FEATURES, QUALITY_FEATURES  # noqa: E402
from feature_recovery import recover_mouse_measurements, recover_session, stored_to_px_s  # noqa: E402
from split_preparation import assign_grouped_folds, pair_protocol  # noqa: E402


def row(event_type: str, timestamp: str, sequence: int, **kwargs):
    return {"EventType": event_type, "Timestamp": timestamp, "EventSequenceNumber": sequence, "Page": "/", **kwargs}


class Phase2ATests(unittest.TestCase):
    def test_exact_duplicate_detection_and_canonical_choice(self) -> None:
        events = [row("mousemove", "2026-01-01T00:00:00Z", 1, X=0, Y=0), row("mousemove", "2026-01-01T00:00:01Z", 2, X=3, Y=4)]
        records = [
            {"record_id": "old::a", "dataset": "historical_xlsx_events_v2", "session_id": "a", "rows": events, "event_count": 2, "session_digest": session_digest(events), "complete_boundary": False},
            {"record_id": "new::b", "dataset": "zip_v4_completed", "session_id": "b", "rows": events, "event_count": 2, "session_digest": session_digest(events), "complete_boundary": True},
        ]
        overlaps = pairwise_overlaps(records)
        self.assertEqual(overlaps[0]["relation"], "exact")
        decisions = choose_canonical(records, overlaps)
        self.assertTrue(decisions["new::b"]["is_canonical"])
        self.assertFalse(decisions["old::a"]["is_canonical"])

    def test_prefix_overlap_keeps_complete_export(self) -> None:
        short = [row("click", "2026-01-01T00:00:00Z", 1), row("click", "2026-01-01T00:00:01Z", 2), row("click", "2026-01-01T00:00:02Z", 3)]
        full = short + [row("session_end", "2026-01-01T00:00:03Z", 4)]
        records = [
            {"record_id": "short", "dataset": "historical_xlsx_events_v2", "session_id": "same", "rows": short, "event_count": len(short), "session_digest": session_digest(short), "complete_boundary": False},
            {"record_id": "full", "dataset": "zip_v4_completed", "session_id": "same", "rows": full, "event_count": len(full), "session_digest": session_digest(full), "complete_boundary": True},
        ]
        overlaps = pairwise_overlaps(records)
        self.assertIn(overlaps[0]["relation"], {"left_prefix_of_right", "right_prefix_of_left"})
        decisions = choose_canonical(records, overlaps)
        self.assertTrue(decisions["full"]["is_canonical"])

    def test_conflicting_identity_is_not_merged(self) -> None:
        left = [row("click", "2026-01-01T00:00:00Z", 1, Value="A"), row("click", "2026-01-01T00:00:01Z", 2, Value="B"), row("click", "2026-01-01T00:00:02Z", 3, Value="C")]
        right = [row("click", "2026-01-01T00:00:00Z", 1, Value="X"), row("click", "2026-01-01T00:00:01Z", 2, Value="Y"), row("click", "2026-01-01T00:00:02Z", 3, Value="Z")]
        records = [
            {"record_id": "left", "dataset": "historical_xlsx_events_v2", "session_id": "same", "rows": left, "event_count": 3, "session_digest": session_digest(left), "complete_boundary": True},
            {"record_id": "right", "dataset": "zip_v4_completed", "session_id": "same", "rows": right, "event_count": 3, "session_digest": session_digest(right), "complete_boundary": True},
        ]
        overlaps = pairwise_overlaps(records)
        self.assertEqual(overlaps[0]["relation"], "conflict")
        decisions = choose_canonical(records, overlaps)
        self.assertFalse(decisions["left"]["is_canonical"])
        self.assertFalse(decisions["right"]["is_canonical"])

    def test_documented_unit_conversion_and_invalid_measurement_handling(self) -> None:
        self.assertAlmostEqual(stored_to_px_s(0.005, "V2"), 5.0)
        self.assertIsNone(stored_to_px_s(0.005, "V1"))
        events = [
            row("mousemove", "2026-01-01T00:00:00Z", 1, X=0, Y=0),
            row("mousemove", "bad", 2, X=3, Y=4),
            row("mousemove", "2026-01-01T00:00:02Z", 3, X=6, Y=8),
        ]
        self.assertEqual(recover_mouse_measurements(events, "V2")["observations"], [])

    def test_missing_is_not_encoded_as_zero(self) -> None:
        events = [row("click", "2026-01-01T00:00:00Z", 1, ClickIntervalMs=None)]
        recovered = recover_session(events, "test", "V2", "unit-test")
        self.assertIsNone(recovered["click_interval_mean_ms"])
        zero_events = [row("scroll", "2026-01-01T00:00:00Z", 1, ScrollDelta=0)]
        zero_recovered = recover_session(zero_events, "test", "V2", "unit-test")
        self.assertEqual(zero_recovered["scroll_delta_abs_mean_raw"], 0.0)

    def test_configuration_membership_and_quality_exclusion(self) -> None:
        self.assertEqual([len(CONFIGURATIONS[name]) for name in ("F04", "F08", "F12", "F16", "F20", "F22", "F26", "F38")], [4, 8, 12, 16, 20, 22, 26, 38])
        self.assertEqual(set(CONFIGURATIONS["F38"]).intersection(QUALITY_FEATURES), set())
        self.assertEqual(len(PREDICTIVE_FEATURES), 38)

    def test_grouped_splits_keep_matched_sessions_together(self) -> None:
        rows = [
            {"record_id": "a", "session_id": "a", "role": "independent_bot", "collector_version": "V4", "dataset": "zip_v4_completed", "matched_pair_id": "pair-1", "coordination_group_id": "", "run_id": "run-1"},
            {"record_id": "b", "session_id": "b", "role": "coordinated_bot", "collector_version": "V4", "dataset": "zip_v4_completed", "matched_pair_id": "pair-1", "coordination_group_id": "group-1", "run_id": "run-1"},
            {"record_id": "c", "session_id": "c", "role": "independent_bot", "collector_version": "V4", "dataset": "zip_v4_completed", "matched_pair_id": "pair-2", "coordination_group_id": "", "run_id": "run-1"},
        ]
        manifest = assign_grouped_folds(rows, "independent_vs_coordinated_bot", n_splits=2)
        fold = {item["record_id"]: item["fold"] for item in manifest["assignments"]}
        self.assertEqual(fold["a"], fold["b"])
        self.assertEqual(manifest["group_split_leakage_count"], 0)
        self.assertTrue(manifest["session_disjoint"])
        pair_manifest = pair_protocol(rows, manifest)
        self.assertFalse(pair_manifest["pairs_share_session_across_partitions"])

    def test_generated_integrity_and_metadata_policy(self) -> None:
        integrity = json.loads((PHASE2A / "artefact_integrity.json").read_text())
        self.assertTrue(integrity["all_unchanged"])
        self.assertTrue(integrity["before_after_required"])
        metadata = {"SessionID", "RunID", "CoordinationGroupID", "MatchedPairID", "UserType", "BotType", "seed"}
        self.assertFalse(metadata.intersection(PREDICTIVE_FEATURES))


if __name__ == "__main__":
    unittest.main()
