import unittest
from pathlib import Path
from types import SimpleNamespace

from research_engine.research_demo import ResearchCoordinationDemo


ROOT = Path(__file__).resolve().parents[2]


def session_events(offset_ms=0):
    base = 1767225600000 + offset_ms
    rows = [
        ("session_start", 0, {}),
        ("click", 1000, {"ClickIntervalMs": 4000, "Page": "/home"}),
        ("click", 5000, {"ClickIntervalMs": 4000, "Page": "/catalog"}),
        ("click", 9000, {"ClickIntervalMs": 4000, "Page": "/details"}),
        ("keypress", 9500, {"InterKeyIntervalMs": 100, "Page": "/details"}),
        ("keypress", 9600, {"InterKeyIntervalMs": 100, "Page": "/details"}),
        ("session_end", 10000, {}),
    ]
    return [{"EventType": event_type, "EventSequence": index + 1,
             "Timestamp": f"2026-01-01T00:00:{seconds // 1000:02d}.{seconds % 1000:03d}Z",
             **fields} for index, (event_type, seconds, fields) in enumerate(rows)]


class ResearchDemoTests(unittest.TestCase):
    def make_service(self):
        return SimpleNamespace(
            sessions={"human-like": session_events(), "bot-like": session_events()},
            last_detections={
                "human-like": {"SessionId": "human-like", "outcome": "Human", "human_bot_score": 0.91},
                "bot-like": {"SessionId": "bot-like", "outcome": "Individual Bot", "human_bot_score": 0.08},
            },
        )

    def test_statistical_candidates_are_not_gated_by_ml_outcome(self):
        adapter = ResearchCoordinationDemo(self.make_service(), enabled=True, root=ROOT)
        result = adapter.snapshot()

        self.assertEqual(result["mode"], "LOCAL_RESEARCH_DEMONSTRATION")
        self.assertFalse(result["configuration"]["ml_is_a_mandatory_gate"])
        self.assertTrue(result["groups"])
        self.assertEqual(result["groups"][0]["group_policy"], "complete_link")
        human = next(row for row in result["sessions"] if row["SessionId"] == "human-like")
        self.assertTrue(human["coordination"]["evidence_available"])
        self.assertIsNotNone(human["coordination"]["candidate_group_id"])
        self.assertEqual(human["detection"]["outcome"], "Human")

    def test_disabled_mode_is_explicitly_unavailable(self):
        adapter = ResearchCoordinationDemo(self.make_service(), enabled=False, root=ROOT)
        with self.assertRaises(PermissionError):
            adapter.snapshot()


if __name__ == "__main__":
    unittest.main()
