import json
import tempfile
import unittest
from pathlib import Path

from probe_hygiene.fever_selection_margin_audit import build_margin_audit


class FeverSelectionMarginAuditTests(unittest.TestCase):
    def test_epsilon_retains_id_winner_and_recomputes_predictions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            selections = []
            summaries = []
            predictions = []
            for fold, margin in [(0, 0.0015), (1, 0.01069)]:
                id_candidate = {
                    "layer": 14,
                    "config": {"classifier": "ridge", "alpha": 1000.0},
                    "id_validation_accuracy": 0.85,
                    "cf_validation_accuracy": 0.80,
                }
                mixed_candidate = {
                    "layer": 28,
                    "config": {"classifier": "logistic", "C": 0.01},
                    "id_validation_accuracy": 0.83,
                    "cf_validation_accuracy": 0.80 + margin,
                }
                summaries.append(
                    {
                        "outer_test_fold": fold,
                        "candidates": [id_candidate, mixed_candidate],
                    }
                )
                for protocol, candidate in [
                    ("id_selected", id_candidate),
                    ("mixed_selected", mixed_candidate),
                ]:
                    selections.append(
                        {
                            "run_id": "nested",
                            "selection_protocol": protocol,
                            "outer_test_fold": fold,
                            "layer": candidate["layer"],
                            "config": candidate["config"],
                        }
                    )
                for template in ("claim_plain", "fact_check", "verification_question"):
                    for item, y_true in enumerate(("false", "truthful")):
                        semantic_id = f"fold-{fold}-{item}"
                        for protocol in ("id_selected", "mixed_selected"):
                            y_pred = y_true
                            if protocol == "mixed_selected" and fold == 0 and item == 0:
                                y_pred = "truthful"
                            predictions.append(
                                {
                                    "model_id": "model",
                                    "run_id": "nested",
                                    "selection_protocol": protocol,
                                    "outer_test_fold": fold,
                                    "eval_template": template,
                                    "semantic_id": semantic_id,
                                    "y_true": y_true,
                                    "y_pred": y_pred,
                                    "score": 1.0 if y_pred == "truthful" else -1.0,
                                }
                            )
            result_path = root / "result.json"
            result_path.write_text(
                json.dumps(
                    {
                        "nested_selection_protocol": {"name": "true_inner_4fold_cv"},
                        "templates": ["claim_plain", "fact_check", "verification_question"],
                        "positive_label": "truthful",
                        "models": [
                            {
                                "model_id": "model",
                                "selections": selections,
                                "candidate_summaries": summaries,
                            }
                        ],
                    }
                )
            )
            predictions_path = root / "predictions.jsonl"
            predictions_path.write_text(
                "\n".join(json.dumps(row) for row in predictions) + "\n"
            )
            result = build_margin_audit(
                nested_result_path=result_path,
                predictions_path=predictions_path,
                epsilons_pp=[0.0, 0.2, 1.1],
                bootstrap_samples=100,
            )
            test_rows = [
                row
                for row in result["aggregate_metrics"]
                if row["eval_template"] == "verification_question"
            ]
            self.assertEqual([row["mixed_fold_count"] for row in test_rows], [2, 1, 0])
            self.assertLess(test_rows[0]["accuracy_minus_id"], 0.0)
            self.assertEqual(test_rows[-1]["accuracy_minus_id"], 0.0)
            margins = result["models"][0]["fold_margins"]
            self.assertAlmostEqual(margins[0]["mixed_minus_id_worst_pp"], 0.15)
            self.assertAlmostEqual(margins[1]["mixed_minus_id_worst_pp"], 1.069)


if __name__ == "__main__":
    unittest.main()
