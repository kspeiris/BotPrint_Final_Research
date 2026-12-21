import unittest

from research_engine.hybrid import hard_gate, soft_fuse, statistical_edge_score


class HybridTests(unittest.TestCase):
    def test_statistical_detector_requires_comparable_clock(self):
        values = {"absolute_clock_eligible": 0.0, "click_sync_100_chance_adjusted": 1.0}
        self.assertEqual(statistical_edge_score(values), 0.0)

    def test_hard_gate_can_suppress_statistical_edge(self):
        human = {"outcome": "Human", "human_bot_score": 0.95}
        bot = {"outcome": "Individual Bot", "human_bot_score": 0.05}
        self.assertEqual(hard_gate(.9, human, bot), 0.0)

    def test_soft_fusion_preserves_statistical_evidence(self):
        human = {"outcome": "Human", "human_bot_score": 0.95}
        bot = {"outcome": "Individual Bot", "human_bot_score": 0.05}
        self.assertGreater(soft_fuse(.9, human, bot), 0.0)
        self.assertLess(soft_fuse(.9, human, bot), .9)

    def test_soft_weight_is_validated(self):
        with self.assertRaises(ValueError):
            soft_fuse(.5, {}, {}, 1.1)


if __name__ == "__main__":
    unittest.main()
