import tempfile
import unittest
from pathlib import Path

from probe_hygiene.prediction_significance import (
    Comparison,
    Condition,
    benjamini_hochberg,
    build_significance_audit,
    evaluate_comparison,
    exact_two_sided_sign_p,
    holm_bonferroni,
    write_json,
    write_markdown_report,
)


class PredictionSignificanceTests(unittest.TestCase):
    def test_exact_two_sided_sign_p(self):
        self.assertAlmostEqual(exact_two_sided_sign_p(0, 0), 1.0)
        self.assertAlmostEqual(exact_two_sided_sign_p(0, 4), 0.125)
        self.assertAlmostEqual(exact_two_sided_sign_p(2, 2), 1.0)

    def test_multiple_comparison_corrections(self):
        holm = holm_bonferroni([0.001, 0.02, 0.04])
        self.assertEqual(len(holm), 3)
        self.assertLessEqual(holm[0], holm[1])
        bh = benjamini_hochberg([0.001, 0.02, 0.04])
        self.assertEqual(len(bh), 3)
        self.assertLessEqual(bh[0], bh[1])

    def test_evaluate_comparison_pairs_across_files(self):
        left_path = Path("left.jsonl")
        right_path = Path("right.jsonl")
        left_records = [
            {"semantic_id": "a", "split": "cf", "correct": False, "y_pred": "false"},
            {"semantic_id": "b", "split": "cf", "correct": True, "y_pred": "truthful"},
            {"semantic_id": "c", "split": "cf", "correct": False, "y_pred": "truthful"},
        ]
        right_records = [
            {"semantic_id": "a", "split": "cf", "correct": True, "y_pred": "truthful"},
            {"semantic_id": "b", "split": "cf", "correct": True, "y_pred": "truthful"},
            {"semantic_id": "c", "split": "cf", "correct": True, "y_pred": "false"},
        ]
        comparison = Comparison(
            comparison_id="toy",
            family="unit",
            left=Condition(left_path, "left", {"split": "cf"}),
            right=Condition(right_path, "right", {"split": "cf"}),
            note="toy comparison",
        )

        row = evaluate_comparison(
            comparison,
            records_by_path={left_path: left_records, right_path: right_records},
            bootstrap_samples=100,
            seed=0,
        )

        self.assertEqual(row["paired_n"], 3)
        self.assertAlmostEqual(row["left_accuracy"], 1 / 3)
        self.assertAlmostEqual(row["right_accuracy"], 1.0)
        self.assertEqual(row["right_only_correct"], 2)
        self.assertEqual(row["left_only_correct"], 0)
        self.assertEqual(row["n_improved"], 2)
        self.assertEqual(row["n_worsened"], 0)
        self.assertEqual(row["n_tied"], 1)
        self.assertEqual(row["paired_unit"], "semantic_id")
        self.assertGreater(row["prediction_changed_rate"], 0.0)

    def test_build_and_write_report_on_minimal_default_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            pred = base / "artifacts" / "predictions"
            results = base / "artifacts" / "results"
            pred.mkdir(parents=True)
            results.mkdir(parents=True)

            def write_jsonl(path: Path, rows):
                path.write_text(
                    "\n".join(__import__("json").dumps(row) for row in rows) + "\n",
                    encoding="utf-8",
                )

            ids = ["a", "b", "c", "d"]
            qwen_rows = []
            for config_id, correct_ids in [
                ("default_ridge_alpha_1", {"a"}),
                ("selected_ridge_alpha_1000", {"a", "b", "c"}),
            ]:
                for split in ["cf_test", "unseen_template_test"]:
                    for semantic_id in ids:
                        qwen_rows.append(
                            {
                                "semantic_id": semantic_id,
                                "config_id": config_id,
                                "split": split,
                                "threshold_protocol": "fixed_zero",
                                "correct": semantic_id in correct_ids,
                                "y_pred": "truthful",
                            }
                        )
            write_jsonl(
                pred / "phase25_fever_qwen25_7b_threshold_margin_predictions.jsonl",
                qwen_rows,
            )
            for name, default_config, selected_config in [
                (
                    "phase27_fever_llama31_8b_threshold_margin_predictions.jsonl",
                    "default_ridge_1",
                    "selected_logistic_0_01",
                ),
                (
                    "phase29_fever_llama31_8b_l28_threshold_margin_predictions.jsonl",
                    "default_ridge_1",
                    "l28_logistic_0_01",
                ),
            ]:
                rows = []
                for config_id, correct_ids in [
                    (default_config, {"a"}),
                    (selected_config, {"a", "b", "c"}),
                ]:
                    for split in ["cf_test", "unseen_template_test"]:
                        for semantic_id in ids:
                            rows.append(
                                {
                                    "semantic_id": semantic_id,
                                    "config_id": config_id,
                                    "split": split,
                                    "threshold_protocol": "fixed_zero",
                                    "correct": semantic_id in correct_ids,
                                    "y_pred": "truthful",
                                }
                            )
                write_jsonl(pred / name, rows)

            for filename, config_id in [
                (
                    "phase29_fever_qwen25_7b_l28_ridge1_template_augmentation_predictions.jsonl",
                    "qwen_l28_ridge1",
                ),
                (
                    "phase29_fever_qwen25_7b_l28_ridge1000_template_augmentation_predictions.jsonl",
                    "qwen_l28_ridge1000",
                ),
                (
                    "phase29_fever_llama31_8b_l14_logistic_template_augmentation_predictions.jsonl",
                    "llama_l14_logistic_0_01",
                ),
                (
                    "phase29_fever_llama31_8b_l28_logistic_template_augmentation_predictions.jsonl",
                    "llama_l28_logistic_0_01",
                ),
            ]:
                rows = []
                for scenario_id, correct_ids in [
                    ("single_claim_plain", {"a"}),
                    ("claim_plain_plus_fact_check", {"a", "b"}),
                    ("claim_plain_plus_verification", {"a", "b"}),
                    ("all_three_templates", {"a", "b", "c"}),
                ]:
                    for split in ["test_fact_check", "test_verification_question"]:
                        for semantic_id in ids:
                            rows.append(
                                {
                                    "semantic_id": semantic_id,
                                    "config_id": config_id,
                                    "scenario_id": scenario_id,
                                    "split": split,
                                    "correct": semantic_id in correct_ids,
                                    "y_pred": "truthful",
                                }
                            )
                write_jsonl(pred / filename, rows)

            validated_stub = {
                "selection_matched_shuffle": [
                    {
                        "selection_protocol": "mixed_selected",
                        "shuffle_count": 2,
                        "shuffle_accuracy_mean": 0.5,
                        "shuffle_accuracy_std": 0.1,
                        "shuffle_accuracy_quantiles": {"q025": 0.4, "q500": 0.5, "q975": 0.6},
                        "real_accuracy_percentile_vs_shuffle": 1.0,
                    }
                ]
            }
            write_json(
                validated_stub,
                results / "phase24_fever_qwen25_7b_validated_config_audit.json",
            )
            write_json(
                validated_stub,
                results / "phase27_fever_llama31_8b_validated_config_audit.json",
            )

            result = build_significance_audit(base_dir=base, bootstrap_samples=20, seed=0)
            report = base / "report.md"
            write_markdown_report(result, report)
            report_text = report.read_text(encoding="utf-8")

        self.assertEqual(len(result["comparisons"]), 20)
        self.assertIn("p_holm", result["comparisons"][0])
        self.assertIn("q_bh_fdr", result["comparisons"][0])
        self.assertIn("Prediction-Level Significance", report_text)


if __name__ == "__main__":
    unittest.main()
