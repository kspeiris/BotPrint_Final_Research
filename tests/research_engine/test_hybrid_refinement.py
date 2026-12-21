import unittest

from research_engine.hybrid import complete_link_groups, density_groups, soft_fuse


class HybridRefinementTests(unittest.TestCase):
    def test_unavailable_temporal_evidence_cannot_become_hybrid_evidence(self):
        left = {"outcome": "Individual Bot", "human_bot_score": 0.01}
        self.assertEqual(soft_fuse(0.0, left, left, statistical_available=False), 0.0)

    def test_density_policy_rejects_sparse_transitive_component(self):
        edges = [(0, 1, .9), (1, 2, .9)]
        self.assertEqual(density_groups(edges, 3, minimum_density=.8), [])

    def test_complete_link_policy_rejects_missing_internal_edge(self):
        edges = [(0, 1, .9), (1, 2, .9)]
        groups = complete_link_groups(edges, 3)
        self.assertIn([0, 1], groups)
        self.assertNotIn([0, 1, 2], groups)


if __name__ == "__main__":
    unittest.main()
