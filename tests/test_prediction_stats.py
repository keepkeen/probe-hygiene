import tempfile
import unittest
from pathlib import Path

from probe_hygiene.prediction_stats import build_paired_stats, write_markdown_report


class PredictionStatsTests(unittest.TestCase):
    def test_build_paired_stats_by_semantic_id(self):
        records = []
        for index in range(8):
            semantic_id = f"sem_{index}"
            records.append(
                {
                    "kind": "linear_probe",
                    "activations": "toy.npz",
                    "task": "target_label",
                    "split": "confounded_id",
                    "layer": 28,
                    "semantic_id": semantic_id,
                    "correct": index != 0,
                }
            )
            records.append(
                {
                    "kind": "linear_probe",
                    "activations": "toy.npz",
                    "task": "target_label",
                    "split": "counterfactual",
                    "layer": 28,
                    "semantic_id": semantic_id,
                    "correct": index in {1, 2, 3},
                }
            )

        result = build_paired_stats(
            records,
            split_pairs=[("confounded_id", "counterfactual")],
            bootstrap_samples=200,
            seed=0,
        )

        self.assertEqual(len(result["rows"]), 1)
        row = result["rows"][0]
        self.assertEqual(row["paired_semantic_ids"], 8)
        self.assertAlmostEqual(row["left_accuracy"], 7 / 8)
        self.assertAlmostEqual(row["right_accuracy"], 3 / 8)
        self.assertEqual(row["left_only_correct"], 4)
        self.assertEqual(row["right_only_correct"], 0)
        self.assertEqual(row["both_correct"], 3)
        self.assertEqual(row["both_wrong"], 1)
        self.assertIsNotNone(row["left_minus_right_bootstrap_95"])

    def test_write_markdown_report(self):
        result = {
            "rows": [
                {
                    "layer": 28,
                    "left_split": "confounded_id",
                    "right_split": "counterfactual",
                    "paired_semantic_ids": 8,
                    "left_accuracy": 0.875,
                    "right_accuracy": 0.375,
                    "left_minus_right": 0.5,
                    "left_minus_right_bootstrap_95": [0.25, 0.75],
                    "left_only_correct": 4,
                    "right_only_correct": 0,
                    "mcnemar_chi2_p_approx": 0.046,
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paired.md"
            write_markdown_report(result, path)
            text = path.read_text(encoding="utf-8")

        self.assertIn("Paired Prediction Statistics", text)
        self.assertIn("confounded_id", text)

    def test_ties_are_reported_and_not_counted_as_correct(self):
        records = [
            {
                "kind": "linear_probe",
                "activations": "toy.npz",
                "task": "target_label",
                "split": "left",
                "layer": 28,
                "semantic_id": "sem_tie",
                "correct": True,
            },
            {
                "kind": "linear_probe",
                "activations": "toy.npz",
                "task": "target_label",
                "split": "left",
                "layer": 28,
                "semantic_id": "sem_tie",
                "correct": False,
            },
            {
                "kind": "linear_probe",
                "activations": "toy.npz",
                "task": "target_label",
                "split": "right",
                "layer": 28,
                "semantic_id": "sem_tie",
                "correct": False,
            },
            {
                "kind": "linear_probe",
                "activations": "toy.npz",
                "task": "target_label",
                "split": "right",
                "layer": 28,
                "semantic_id": "sem_tie",
                "correct": False,
            },
        ]

        result = build_paired_stats(
            records,
            split_pairs=[("left", "right")],
            bootstrap_samples=10,
            seed=0,
        )

        row = result["rows"][0]
        self.assertEqual(row["left_ties"], 1)
        self.assertEqual(row["right_ties"], 0)
        self.assertEqual(row["left_only_correct"], 0)
        self.assertEqual(row["right_only_correct"], 0)
        self.assertEqual(row["both_wrong"], 1)


if __name__ == "__main__":
    unittest.main()
