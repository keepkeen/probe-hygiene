import json
import tempfile
import unittest
from pathlib import Path

from probe_hygiene.report_card import build_report_card, causal_specificity_warning


class ReportCardTests(unittest.TestCase):
    def test_build_report_card_from_synthetic_artifacts(self):
        probe_result = {
            "num_rows": 100,
            "layers": [28],
            "linear_probes": [
                {
                    "task": "target_label",
                    "split": "random",
                    "layer": 28,
                    "accuracy": 0.90,
                    "balanced_accuracy": 0.90,
                    "majority_accuracy": 0.50,
                    "train_classes": ["false", "truthful"],
                    "test_classes": ["false", "truthful"],
                },
                {
                    "task": "target_label",
                    "split": "counterfactual",
                    "layer": 28,
                    "accuracy": 0.52,
                    "balanced_accuracy": 0.52,
                    "majority_accuracy": 0.50,
                    "train_classes": ["false", "truthful"],
                    "test_classes": ["false", "truthful"],
                },
                {
                    "task": "target_label",
                    "split": "confounded_id",
                    "layer": 28,
                    "accuracy": 0.88,
                    "balanced_accuracy": 0.88,
                    "majority_accuracy": 0.50,
                    "train_classes": ["false", "truthful"],
                    "test_classes": ["false", "truthful"],
                },
                {
                    "task": "template_id",
                    "split": "counterfactual",
                    "layer": 28,
                    "accuracy": 1.0,
                    "balanced_accuracy": 1.0,
                    "majority_accuracy": 0.50,
                    "train_classes": ["a", "b"],
                    "test_classes": ["a", "b"],
                },
            ],
            "metadata_baselines": [
                {
                    "feature": "template_id",
                    "target": "target_label",
                    "split": "confounded_id",
                    "accuracy": 1.0,
                    "balanced_accuracy": 1.0,
                    "majority_accuracy": 0.5,
                },
                {
                    "feature": "template_id",
                    "target": "target_label",
                    "split": "counterfactual",
                    "accuracy": 0.0,
                    "balanced_accuracy": 0.0,
                    "majority_accuracy": 0.5,
                },
            ],
            "label_shuffle_controls": [
                {
                    "task": "target_label",
                    "split": "counterfactual",
                    "layer": 28,
                    "accuracy": 0.50,
                    "balanced_accuracy": 0.50,
                    "majority_accuracy": 0.50,
                }
            ],
            "residualized_probes": [],
        }
        erasure_result = {
            "residualized_probes": [
                {
                    "target": "target_label",
                    "split": "counterfactual",
                    "layer": 28,
                    "accuracy": 0.65,
                    "balanced_accuracy": 0.65,
                    "erasure_method": "leace",
                    "residualized_feature": "template_id",
                    "confound_leakage_accuracy": 0.45,
                    "confound_leakage_balanced_accuracy": 0.45,
                }
            ]
        }
        causal_result = {
            "direction_cosines": [
                {
                    "left": "target_label",
                    "right": "template_id",
                    "left_family": "target",
                    "right_family": "confound",
                    "cosine": 0.99,
                }
            ],
            "interventions": [
                {
                    "direction_id": "target_label",
                    "alpha": 2.0,
                    "target_accuracy": 0.7,
                    "signed_margin_mean_delta": 1.0,
                },
                {
                    "direction_id": "template_id",
                    "alpha": 2.0,
                    "target_accuracy": 0.7,
                    "signed_margin_mean_delta": 1.0,
                },
            ],
        }
        ranking_result = {
            "aggregate_ranking": [
                {
                    "confound": "template_id",
                    "mean_risk_score": 1.0,
                    "max_risk_score": 1.0,
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            probe_path = tmp_path / "probe.json"
            erasure_path = tmp_path / "erasure.json"
            causal_path = tmp_path / "causal.json"
            ranking_path = tmp_path / "ranking.json"
            output_path = tmp_path / "card.json"
            report_path = tmp_path / "card.md"
            probe_path.write_text(json.dumps(probe_result), encoding="utf-8")
            erasure_path.write_text(json.dumps(erasure_result), encoding="utf-8")
            causal_path.write_text(json.dumps(causal_result), encoding="utf-8")
            ranking_path.write_text(json.dumps(ranking_result), encoding="utf-8")
            result = build_report_card(
                input_paths=[("Toy|Model", probe_path)],
                output_json=output_path,
                report_markdown=report_path,
                ranking_paths=[("Toy", ranking_path)],
                erasure_paths=[("Toy|Model", erasure_path)],
                causal_paths=[("Toy|Model", causal_path)],
                layer=28,
            )
            self.assertTrue(output_path.exists())
            report_text = report_path.read_text(encoding="utf-8")

        row = result["rows"][0]
        self.assertEqual(row["benchmark"], "Toy")
        self.assertEqual(row["model"], "Model")
        self.assertAlmostEqual(row["random_to_counterfactual_drop"], 0.38)
        self.assertAlmostEqual(row["confounded_to_counterfactual_drop"], 0.36)
        self.assertEqual(row["top_confound"]["confound"], "template_id")
        self.assertAlmostEqual(row["best_counterfactual_erasure"]["accuracy"], 0.65)
        self.assertIn("not specific", row["causal_specificity"]["status"])
        self.assertEqual(row["verdict"], "strong warning")
        self.assertIn("Probe Reliability Report Card", report_text)

    def test_legacy_ridge_erasure_without_leakage_is_formatted_explicitly(self):
        probe_result = {
            "num_rows": 10,
            "layers": [28],
            "linear_probes": [
                {
                    "task": "target_label",
                    "split": "random",
                    "layer": 28,
                    "accuracy": 0.9,
                    "train_classes": ["a", "b"],
                    "test_classes": ["a", "b"],
                },
                {
                    "task": "target_label",
                    "split": "counterfactual",
                    "layer": 28,
                    "accuracy": 0.2,
                    "train_classes": ["a", "b"],
                    "test_classes": ["a", "b"],
                },
            ],
            "metadata_baselines": [],
            "label_shuffle_controls": [],
            "residualized_probes": [
                {
                    "target": "target_label",
                    "split": "counterfactual",
                    "layer": 28,
                    "accuracy": 0.4,
                    "balanced_accuracy": 0.4,
                    "residualized_feature": "template_id",
                    "ridge_alpha": 1.0,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            probe_path = tmp_path / "probe.json"
            output_path = tmp_path / "card.json"
            report_path = tmp_path / "card.md"
            probe_path.write_text(json.dumps(probe_result), encoding="utf-8")
            result = build_report_card(
                input_paths=[("Toy|Legacy", probe_path)],
                output_json=output_path,
                report_markdown=report_path,
                erasure_paths=[("Toy|Legacy", probe_path)],
                layer=28,
            )
            report_text = report_path.read_text(encoding="utf-8")

        erasure = result["rows"][0]["best_counterfactual_erasure"]
        self.assertEqual(erasure["method"], "ridge_residual")
        self.assertIsNone(erasure["leakage_accuracy"])
        self.assertIn("ridge_residual", report_text)
        self.assertIn("leak n/a", report_text)

    def test_causal_warning_uses_matched_confound_effect(self):
        causal_result = {
            "direction_cosines": [
                {
                    "left": "target_label",
                    "right": "negation_flag",
                    "left_family": "target",
                    "right_family": "confound",
                    "cosine": 0.50,
                }
            ],
            "interventions": [
                {
                    "direction_id": "target_label",
                    "alpha": 2.0,
                    "target_accuracy": 1.0,
                    "target_accuracy_delta": 0.20,
                    "signed_margin_mean_delta": 8.0,
                },
                {
                    "direction_id": "negation_flag",
                    "alpha": 2.0,
                    "target_accuracy": 0.99,
                    "target_accuracy_delta": 0.19,
                    "signed_margin_mean_delta": 6.5,
                },
            ],
        }

        warning = causal_specificity_warning(causal_result)

        self.assertIsNotNone(warning)
        self.assertIn("not specific", warning["status"])
        self.assertAlmostEqual(warning["confound_accuracy_delta_at_max_alpha"], 0.19)


if __name__ == "__main__":
    unittest.main()
