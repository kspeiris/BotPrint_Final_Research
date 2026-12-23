import csv
import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
P5 = ROOT / "experiments" / "feature_expansion" / "phase_5"
P4C = ROOT / "experiments" / "feature_expansion" / "phase_4c"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Phase5ConsolidationTests(unittest.TestCase):
    def test_final_status_preserves_negative_decision(self):
        status = json.loads((P5 / "final_research_status.json").read_text())
        self.assertEqual(status["promotion"], "none")
        self.assertIn("No corrected candidate qualifies", status["decision"])
        self.assertEqual(status["phase4c"]["sessions"], 240)
        self.assertEqual(status["phase4c"]["human_sessions"], 0)

    def test_phase4c_candidate_b_metrics_are_not_rewritten(self):
        with (P4C / "architecture_comparison.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        row = next(row for row in rows if row["candidate"] == "B_genuine_F12" and row["mode"] == "exhaustive")
        self.assertEqual((row["tp"], row["fp"], row["fn"]), ("0", "0", "345"))
        self.assertEqual(row["positive_f1"], "0.0")

    def test_model_registry_matches_frozen_hashes(self):
        registry = json.loads((P5 / "final_model_registry.json").read_text())
        expected = {
            "B_genuine_F12": "eee713e8a5b69a87d82bcd482151a2f69c71d54af6260b4f6a87afbb93b3a8ea",
            "C_minimal_F12": "8cacc491a36965e938d13847f0a5bab8db8bfc12b4f849eeed8382cf41288f9b",
            "A_restored_F38": "c67f2daf3d3bd639f2382bea7fdfadb42b09d6ef3aa6f70c4c54830d3244ebce",
        }
        for item in registry["models"]:
            if item["id"] not in expected:
                continue
            self.assertEqual(item["sha256"], expected[item["id"]])
            self.assertEqual(sha256(ROOT / item["path"]), expected[item["id"]])

    def test_required_registries_and_outputs_exist(self):
        required = [
            "research_evidence_inventory.csv", "consolidated_experiment_results.csv",
            "research_objective_traceability.csv", "final_claims_registry.csv",
            "final_model_registry.json", "final_research_status.json",
            "BotPrint_Final_Research_Evaluation.ipynb", "BotPrint_Final_Research_Evaluation.html",
            "reports/final_artefact_integrity.json", "reports/final_prototype_verification.json",
        ]
        for relative in required:
            self.assertTrue((P5 / relative).exists(), relative)

    def test_claim_registry_blocks_unsupported_language(self):
        with (P5 / "final_claims_registry.csv").open(newline="") as handle:
            claims = list(csv.DictReader(handle))
        text = " ".join(row["claim"].lower() for row in claims)
        self.assertNotIn("validated production", text)
        unsupported = [row for row in claims if row["classification"] == "unsupported"]
        self.assertGreaterEqual(len(unsupported), 2)

    def test_dashboard_reports_are_phase4c_backed(self):
        results = json.loads((P5 / "reports/dashboard_phase4c_results.json").read_text())
        self.assertEqual(results["cohort"]["sessions"], 240)
        self.assertEqual(results["cohort"]["events"], 15057)
        self.assertEqual(results["cohort"]["unrestricted_pairs"], 28680)


if __name__ == "__main__":
    unittest.main()
