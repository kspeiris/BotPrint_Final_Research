import unittest

from research_engine.v31 import PAIR_FEATURES_V31, clock_audit, pair_features_v31, pair_matrix_v31_for_pairs


def event_rows(offset_ms=0):
    def timestamp(ms):
        return f"2026-01-01T00:00:{ms // 1000:02d}.{ms % 1000:03d}Z"
    rows = [{"EventSequence": 1, "EventType": "session_start", "Timestamp": timestamp(0), "ElapsedMs": 0, "Page": "home"}]
    for index, value in enumerate((1000, 1100, 1200), 2):
        rows.append({"EventSequence": index, "EventType": "click", "Timestamp": timestamp(value + offset_ms),
                     "ElapsedMs": value + offset_ms, "ClickIntervalMs": 100, "Page": "home"})
    rows.extend([
        {"EventSequence": 5, "EventType": "keypress", "Timestamp": timestamp(1300 + offset_ms),
         "ElapsedMs": 1300 + offset_ms, "InterKeyIntervalMs": 100, "Page": "home"},
        {"EventSequence": 6, "EventType": "keypress", "Timestamp": timestamp(1400 + offset_ms),
         "ElapsedMs": 1400 + offset_ms, "InterKeyIntervalMs": 100, "Page": "home"},
        {"EventSequence": 7, "EventType": "session_end", "Timestamp": timestamp(1500 + offset_ms),
         "ElapsedMs": 1500 + offset_ms, "Page": "home"},
    ])
    return rows


class V31Tests(unittest.TestCase):
    def test_clock_audit_rejects_missing_iso_timestamps(self):
        rows = event_rows()
        rows[2].pop("Timestamp")
        self.assertFalse(clock_audit(rows)["clock_verified"])

    def test_pair_features_are_invariant_to_session_order(self):
        left, right = event_rows(), event_rows(40)
        a, da = pair_features_v31(left, right, "w", "w")
        b, db = pair_features_v31(right, left, "w", "w")
        self.assertTrue(da["eligible"] and db["eligible"])
        for feature in PAIR_FEATURES_V31:
            self.assertAlmostEqual(a[feature], b[feature])

    def test_elapsed_ms_is_not_an_absolute_fallback(self):
        left, right = event_rows(), event_rows()
        for row in right:
            row.pop("Timestamp")
        values, diagnostic = pair_features_v31(left, right, "w", "w")
        self.assertFalse(diagnostic["eligible"])
        self.assertEqual(values["absolute_clock_eligible"], 0.0)
        self.assertEqual(values["click_sync_50_chance_adjusted"], 0.0)

    def test_workload_mismatch_disables_absolute_comparison(self):
        values, diagnostic = pair_features_v31(event_rows(), event_rows(), "v1", "fresh")
        self.assertFalse(diagnostic["eligible"])
        self.assertEqual(values["absolute_clock_eligible"], 0.0)

    def test_candidate_matrix_extracts_only_requested_pairs(self):
        records = [{"events": event_rows(), "workload": "w"},
                   {"events": event_rows(40), "workload": "w"},
                   {"events": event_rows(80), "workload": "w"}]
        matrix, pairs, diagnostics = pair_matrix_v31_for_pairs(records, [(2, 0)])
        self.assertEqual(matrix.shape, (1, len(PAIR_FEATURES_V31)))
        self.assertEqual(pairs, [(0, 2)])
        self.assertEqual(len(diagnostics), 1)


if __name__ == "__main__":
    unittest.main()
