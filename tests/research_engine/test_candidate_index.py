import unittest

from research_engine.candidate_index import discover_temporal_candidates


def record(second):
    stamp = f"2026-01-01T00:00:{second:02d}.000Z"
    return {"events": [
        {"EventType": "session_start", "Timestamp": stamp},
        {"EventType": "click", "Timestamp": stamp},
        {"EventType": "session_end", "Timestamp": stamp},
    ]}


class CandidateIndexTests(unittest.TestCase):
    def test_index_discovers_nearby_clicks(self):
        self.assertEqual(discover_temporal_candidates([record(0), record(0)], 100), [(0, 1)])

    def test_index_does_not_use_session_relative_elapsed(self):
        left, right = record(0), record(2)
        for event in right["events"]:
            event["ElapsedMs"] = 0
        self.assertEqual(discover_temporal_candidates([left, right], 100), [])


if __name__ == "__main__":
    unittest.main()
