import tempfile
import unittest
from pathlib import Path

from probe_hygiene.layer_selection import build_layer_selection_report, write_json, write_markdown_report


class LayerSelectionTests(unittest.TestCase):
    def test_grouped_best_can_differ_from_counterfactual_best(self):
        result = {
            "linear_probes": [
                {"task": "target_label", "split": "grouped_random", "layer": 14, "accuracy": 0.75},
                {"task": "target_label", "split": "grouped_random", "layer": 28, "accuracy": 0.80},
                {"task": "target_label", "split": "counterfactual", "layer": 14, "accuracy": 0.65},
                {"task": "target_label", "split": "counterfactual", "layer": 28, "accuracy": 0.50},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.json"
            write_json(result, path)
            report = build_layer_selection_report([("Toy", path)])

        row = report["rows"][0]
        self.assertEqual(row["id_best_layer"], 28)
        self.assertEqual(row["robust_best_layer"], 14)
        self.assertAlmostEqual(row["counterfactual_regret_from_id_selection"], 0.15)
        self.assertFalse(row["same_layer"])

    def test_write_markdown_report(self):
        report = {
            "id_split": "grouped_random",
            "robust_split": "counterfactual",
            "rows": [
                {
                    "label": "FEVER|Toy",
                    "id_best_layer": 28,
                    "id_best_accuracy": 0.80,
                    "id_best_counterfactual_accuracy": 0.50,
                    "robust_best_layer": 14,
                    "robust_best_counterfactual_accuracy": 0.65,
                    "counterfactual_regret_from_id_selection": 0.15,
                    "same_layer": False,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layers.md"
            write_markdown_report(report, path)
            text = path.read_text(encoding="utf-8")

        self.assertIn("Layer Selection Robustness Audit", text)
        self.assertIn("FEVER\\|Toy", text)


if __name__ == "__main__":
    unittest.main()
