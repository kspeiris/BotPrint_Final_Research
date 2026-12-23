"""Regression checks for the completed Phase 4C validation outputs."""
from __future__ import annotations

import csv
import hashlib
import json
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Phase4CValidationTests(unittest.TestCase):
    def read_json(self, relative: str):
        return json.loads((HERE / relative).read_text(encoding="utf-8"))

    def read_csv(self, relative: str):
        with (HERE / relative).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def test_precollection_and_contract_verification_pass(self):
        self.assertEqual(self.read_json("reports/pre_collection_verification.json")["blockers"], [])
        self.assertEqual(self.read_json("reports/pre_collection_verification.json")["status"], "PASS")
        self.assertEqual(self.read_json("reports/feature_contract_verification.json")["status"], "PASS")

    def test_collection_integrity(self):
        quality = self.read_json("reports/collection_quality.json")
        self.assertEqual(quality["attempted_sessions"], 240)
        self.assertEqual(quality["completed_browser_sessions"], 240)
        self.assertEqual(quality["eligible_sessions"], 240)
        self.assertEqual(quality["event_count"], 15057)
        self.assertEqual(quality["unique_event_ids"], 15057)
        self.assertEqual(quality["excluded_sessions"], 0)

    def test_ground_truth_is_separate_from_raw_events(self):
        raw = (HERE / "data/raw_sdk_events.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(raw), 15057)
        sample = json.loads(raw[0])
        forbidden = {"condition", "group_id", "group_size", "hard_negative_condition", "truth_label", "ground_truth"}
        self.assertTrue(forbidden.isdisjoint(sample))
        with (HERE / "validation_ground_truth.csv").open(encoding="utf-8") as handle:
            truth_header = next(csv.reader(handle))
        self.assertIn("condition", truth_header)
        self.assertIn("group_id", truth_header)

    def test_pair_universe_and_architecture_outputs(self):
        summary = self.read_json("reports/evaluation_summary.json")
        self.assertEqual(summary["sessions"], 240)
        self.assertEqual(summary["unrestricted_pairs"], 28680)
        self.assertEqual(summary["positive_pair_count"], 345)
        rows = self.read_csv("architecture_comparison.csv")
        self.assertEqual(len(rows), 7)
        self.assertEqual({row["candidate"] for row in rows}, {"A_F38_restored", "B_genuine_F12", "C_minimal_abs", "statistical_temporal"})
        availability = self.read_csv("feature_availability.csv")
        self.assertEqual(len(availability), 12)
        self.assertTrue(all(int(row["available_sessions"]) == 240 for row in availability))

    def test_b_frozen_acceptance_result_is_not_promoted(self):
        rows = self.read_csv("acceptance_gate_results.csv")
        gates = {row["gate"]: row for row in rows}
        self.assertEqual(len(rows), 8)
        self.assertEqual(gates["B_positive_recall"]["passed"], "False")
        self.assertEqual(gates["B_positive_f1"]["passed"], "False")
        self.assertEqual(gates["B_fpr"]["passed"], "True")
        self.assertEqual(gates["B_group_completeness"]["passed"], "False")

    def test_index_retained_all_positive_pairs_but_not_b_predictions(self):
        rows = self.read_csv("indexing_comparison.csv")
        b = next(row for row in rows if row["candidate"] == "B_genuine_F12")
        self.assertEqual(float(b["positive_candidate_recall"]), 1.0)
        self.assertEqual(int(b["positive_pairs_excluded"]), 0)
        self.assertEqual(int(b["indexed_candidate_pairs"]), 885)

    def test_benchmark_and_robustness_are_explicit(self):
        rows = self.read_csv("benchmark_repetitions.csv")
        self.assertEqual(len(rows), 12)
        self.assertEqual({int(row["repetition"]) for row in rows}, {1, 2, 3})
        robustness = self.read_csv("robustness_results.csv")
        self.assertEqual(robustness[0]["status"], "NOT_EXECUTED")
        self.assertEqual(robustness[0]["new_browser_sessions"], "0")

    def test_original_artefacts_unchanged(self):
        integrity = self.read_json("reports/artefact_integrity.json")
        self.assertTrue(integrity["unchanged"])
        self.assertEqual(integrity["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
