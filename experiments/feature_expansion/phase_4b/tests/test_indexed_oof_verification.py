from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]


class IndexedOOFVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = pd.read_csv(HERE / "phase_4b_4_indexed_oof_comparison.csv")
        cls.report = json.loads((HERE / "reports/phase_4b_4_indexed_oof_verification.json").read_text())

    def test_report_and_exact_pair_join_pass(self):
        self.assertEqual(self.report["status"], "PASS")
        self.assertEqual(self.report["indexed_candidate_pairs"], 523)
        self.assertEqual(self.report["positive_candidate_recall"], 1.0)
        self.assertTrue(all(int(row["positive_pairs_in_index"]) == 300 for row in self.report["rows"]))
        self.assertTrue(all(int(row["excluded_positive_pairs_as_missed_detections"]) == 0 for row in self.report["rows"]))

    def test_confusion_matrices_are_the_declared_oof_rows(self):
        expected = {
            ("B_genuine_F12", "exhaustive"): (262, 105, 8386, 38),
            ("B_genuine_F12", "indexed"): (262, 1, 8490, 38),
            ("C_minimal_abs", "exhaustive"): (235, 151, 8340, 65),
            ("C_minimal_abs", "indexed"): (235, 41, 8450, 65),
        }
        for key, matrix in expected.items():
            row = self.rows[(self.rows["candidate"] == key[0]) & (self.rows["mode"] == key[1])].iloc[0]
            self.assertEqual(tuple(int(row[name]) for name in ("tp", "fp", "tn", "fn")), matrix)
            self.assertEqual(int(row["scored_oof_pairs"]), 8791)
            self.assertEqual(int(row["positive_pairs_in_scored_oof"]), 300)


if __name__ == "__main__":
    unittest.main()
