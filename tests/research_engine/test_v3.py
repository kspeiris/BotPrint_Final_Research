import unittest

from research_engine.v3 import PAIR_FEATURES, mutual_components, pair_features, pair_matrix


def events(offset=0):
    return [
        {"EventType": "session_start", "Timestamp": f"2026-01-01T00:00:0{offset}.000Z", "ElapsedMs": 0},
        {"EventType": "click", "Timestamp": "2026-01-01T00:00:01.000Z", "ElapsedMs": 1000, "ClickIntervalMs": 100},
        {"EventType": "click", "Timestamp": "2026-01-01T00:00:01.100Z", "ElapsedMs": 1100, "ClickIntervalMs": 100},
        {"EventType": "keypress", "Timestamp": "2026-01-01T00:00:01.200Z", "ElapsedMs": 1200, "InterKeyIntervalMs": 100},
        {"EventType": "keypress", "Timestamp": "2026-01-01T00:00:01.300Z", "ElapsedMs": 1300, "InterKeyIntervalMs": 100},
    ]


class V3Tests(unittest.TestCase):
    def test_cross_session_features_use_shared_iso_timestamp(self):
        left = events()
        right = events()
        for event in right:
            event["ElapsedMs"] = event["ElapsedMs"] + 5000
        values, diagnostic = pair_features(left, right)
        self.assertTrue(diagnostic["eligible"])
        self.assertEqual(values["click_alignment_25ms"], 1.0)

    def test_pair_matrix_has_only_observable_feature_columns(self):
        matrix, labels, pairs = pair_matrix([
            {"events": events()}, {"events": events()}, {"truth": "Coordinated Bot", "events": events()}
        ], labels=["Individual Bot", "Individual Bot", "Coordinated Bot"])
        self.assertEqual(matrix.shape, (3, len(PAIR_FEATURES)))
        self.assertEqual(labels.tolist(), [0, 0, 0])
        self.assertEqual(len(pairs), 3)

    def test_mutual_components_rejects_one_sided_neighbour(self):
        groups, edges = mutual_components([.9, .1, .1], [(0, 1), (0, 2), (1, 2)], threshold=.8, top_k=1)
        self.assertEqual(edges, [(0, 1, .9)])
        self.assertEqual(groups, [[0, 1]])


if __name__ == "__main__":
    unittest.main()
