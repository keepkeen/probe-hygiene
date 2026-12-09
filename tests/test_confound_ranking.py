import json
import tempfile
import unittest
from pathlib import Path

from probe_hygiene.confound_ranking import rank_confounds


class ConfoundRankingTests(unittest.TestCase):
    def test_template_confounded_feature_ranks_first(self):
        result = {
            "num_rows": 100,
            "layers": [28],
            "linear_probes": [
                {
                    "task": "template_id",
                    "split": "counterfactual",
                    "layer": 28,
                    "accuracy": 1.0,
                    "balanced_accuracy": 1.0,
                    "majority_accuracy": 0.5,
                    "train_classes": ["a", "b"],
                    "test_classes": ["a", "b"],
                },
                {
                    "task": "length_bucket",
                    "split": "counterfactual",
                    "layer": 28,
                    "accuracy": 0.70,
                    "balanced_accuracy": 0.70,
                    "majority_accuracy": 0.40,
                    "train_classes": ["short", "medium", "long"],
                    "test_classes": ["short", "medium", "long"],
                },
            ],
            "metadata_baselines": [
                {
                    "feature": "template_id",
                    "target": "target_label",
                    "split": "confounded_id",
                    "accuracy": 1.0,
                    "balanced_accuracy": 1.0,
                    "macro_f1": 1.0,
                    "majority_accuracy": 0.5,
                },
                {
                    "feature": "template_id",
                    "target": "target_label",
                    "split": "counterfactual",
                    "accuracy": 0.0,
                    "balanced_accuracy": 0.0,
                    "macro_f1": 0.0,
                    "majority_accuracy": 0.5,
                },
                {
                    "feature": "length_bucket",
                    "target": "target_label",
                    "split": "confounded_id",
                    "accuracy": 0.65,
                    "balanced_accuracy": 0.65,
                    "macro_f1": 0.65,
                    "majority_accuracy": 0.5,
                },
                {
                    "feature": "length_bucket",
                    "target": "target_label",
                    "split": "counterfactual",
                    "accuracy": 0.55,
                    "balanced_accuracy": 0.55,
                    "macro_f1": 0.55,
                    "majority_accuracy": 0.5,
                },
            ],
            "residualized_probes": [
                {
                    "residualized_feature": "template_id",
                    "erasure_method": "leace",
                    "split": "counterfactual",
                    "layer": 28,
                    "accuracy": 0.55,
                    "balanced_accuracy": 0.55,
                    "confound_leakage_accuracy": 0.45,
                    "confound_leakage_balanced_accuracy": 0.45,
                    "removed_rank": 1,
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_path = tmp_path / "result.json"
            output_path = tmp_path / "ranking.json"
            report_path = tmp_path / "ranking.md"
            input_path.write_text(json.dumps(result), encoding="utf-8")
            ranking = rank_confounds(
                result_paths=[("toy", input_path)],
                erasure_result_paths=[],
                output_json=output_path,
                report_markdown=report_path,
            )
            self.assertTrue(output_path.exists())
            self.assertTrue(report_path.exists())
            self.assertIn("Confound Ranking Report", report_path.read_text(encoding="utf-8"))

        ranked = ranking["models"][0]["ranked_confounds"]
        self.assertEqual(ranked[0]["confound"], "template_id")
        self.assertGreater(ranked[0]["risk_score"], ranked[1]["risk_score"])
        self.assertEqual(ranking["aggregate_ranking"][0]["confound"], "template_id")


if __name__ == "__main__":
    unittest.main()
