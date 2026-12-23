from __future__ import annotations

import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from feature_recovery import (  # noqa: E402
    FEATURE_DEFINITIONS,
    make_synthetic_rows,
    recover_mouse_measurements,
    recover_scroll_measurements,
    recover_session,
    timestamp_ms,
)


class FeatureRecoveryTests(unittest.TestCase):
    def test_timestamp_parser_supports_iso_seconds_and_milliseconds(self) -> None:
        iso = timestamp_ms("2026-01-01T00:00:00Z")
        seconds = timestamp_ms(1767225600)
        milliseconds = timestamp_ms(1767225600000)
        self.assertEqual(iso, seconds)
        self.assertEqual(seconds, milliseconds)
        self.assertIsNone(timestamp_ms("not-a-timestamp"))

    def test_mouse_speed_is_recovered_in_pixels_per_second(self) -> None:
        result = recover_mouse_measurements(make_synthetic_rows(), "V2")
        self.assertEqual(len(result["observations"]), 2)
        self.assertAlmostEqual(result["speed"]["mean"], 7.5)
        self.assertAlmostEqual(result["distance_px"], 15.0)

    def test_acceleration_is_change_in_speed_over_time(self) -> None:
        result = recover_mouse_measurements(make_synthetic_rows(), "V2")
        # Speeds are 5 px/s and 10 px/s over one-second intervals, so dv/dt is 5.
        self.assertAlmostEqual(result["acceleration_abs"]["mean"], 5.0)

    def test_page_boundaries_are_not_bridged(self) -> None:
        rows = [
            {"SessionID": "s", "EventType": "mousemove", "Timestamp": "2026-01-01T00:00:00Z", "Page": "/", "X": 0, "Y": 0},
            {"SessionID": "s", "EventType": "mousemove", "Timestamp": "2026-01-01T00:00:01Z", "Page": "/next", "X": 3, "Y": 4},
        ]
        result = recover_mouse_measurements(rows, "V2")
        self.assertEqual(result["observations"], [])

    def test_invalid_timestamp_breaks_movement_chain(self) -> None:
        rows = [
            {"SessionID": "s", "EventType": "mousemove", "Timestamp": "2026-01-01T00:00:00Z", "Page": "/", "X": 0, "Y": 0},
            {"SessionID": "s", "EventType": "mousemove", "Timestamp": "bad", "Page": "/", "X": 3, "Y": 4},
            {"SessionID": "s", "EventType": "mousemove", "Timestamp": "2026-01-01T00:00:02Z", "Page": "/", "X": 6, "Y": 8},
        ]
        result = recover_mouse_measurements(rows, "V2")
        self.assertEqual(result["observations"], [])

    def test_scroll_speed_uses_documented_collector_units(self) -> None:
        rows = [
            {"SessionID": "s", "EventType": "scroll", "Timestamp": "2026-01-01T00:00:00Z", "Page": "/", "ScrollDelta": 10},
            {"SessionID": "s", "EventType": "scroll", "Timestamp": "2026-01-01T00:00:01Z", "Page": "/", "ScrollDelta": -20},
        ]
        result = recover_scroll_measurements(rows, "V2")
        self.assertAlmostEqual(result["speed"]["mean"], 20.0)
        self.assertEqual(result["direction_changes"], 1)
        unknown_units = recover_scroll_measurements(rows, "V1")
        self.assertIsNone(unknown_units["speed"]["mean"])

    def test_session_features_keep_metadata_separate_from_candidate_features(self) -> None:
        result = recover_session(make_synthetic_rows(), "test", "V2", "unit-test")
        self.assertEqual(len(FEATURE_DEFINITIONS), 40)
        self.assertEqual(result["dataset"], "test")
        self.assertNotIn("UserType", [name for name, *_ in FEATURE_DEFINITIONS])
        self.assertIn("mouse_speed_mean_px_s", result)


if __name__ == "__main__":
    unittest.main()
