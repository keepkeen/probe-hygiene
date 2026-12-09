import tempfile
import unittest
from pathlib import Path

from probe_hygiene.fever_mechanism_audit import build_mechanism_audit
from probe_hygiene.fever_nested_selection import write_jsonl


class FeverMechanismAuditTests(unittest.TestCase):
    def prediction_rows(self):
        rows = []
        labels = ["false", "false", "truthful", "truthful"]
        id_scores = [-1.0, -0.5, 0.5, 1.0]
        for fold in range(2):
            for index, (label, score) in enumerate(zip(labels, id_scores)):
                semantic_id = f"f{fold}-{index}"
                for template, shifted_score in [
                    ("plain", score),
                    ("translated", score + 2.0),
                    ("contracted", score * 0.5),
                ]:
                    rows.append(
                        {
                            "model_id": "model",
                            "run_id": "nested",
                            "selection_protocol": "id_selected",
                            "outer_test_fold": fold,
                            "eval_template": template,
                            "semantic_id": semantic_id,
                            "example_id": f"{semantic_id}:{template}",
                            "y_true": label,
                            "y_pred": "truthful" if shifted_score > 0 else "false",
                            "score": shifted_score,
                        }
                    )
        return rows

    def test_translation_and_separation_are_distinguished(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            write_jsonl(self.prediction_rows(), path)
            result = build_mechanism_audit(
                predictions_path=path,
                run_id="nested",
                id_template="plain",
                positive_label="truthful",
                bootstrap_samples=200,
                seed=7,
            )
        by_template = {row["shifted_template"]: row for row in result["environments"]}
        translated = by_template["translated"]
        self.assertGreater(translated["class_independent_translation"], 1.0)
        self.assertAlmostEqual(translated["class_separation_change"], 0.0, places=10)
        self.assertEqual(translated["mechanism_diagnostic"], "translation_dominant")
        self.assertEqual(
            translated["discriminative_metric_aggregation"],
            "outer_fold_size_weighted_mean",
        )
        self.assertEqual(len(translated["fold_discriminative_metrics"]), 2)
        self.assertAlmostEqual(translated["id_metrics"]["auroc_foldwise_weighted"], 1.0)
        contracted = by_template["contracted"]
        self.assertAlmostEqual(contracted["class_independent_translation"], 0.0, places=10)
        self.assertLess(contracted["class_separation_change"], 0.0)
        self.assertEqual(
            contracted["mechanism_diagnostic"],
            "separation_change_dominant",
        )

    def test_duplicate_prediction_fails(self):
        rows = self.prediction_rows()
        rows.append(dict(rows[0]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            write_jsonl(rows, path)
            with self.assertRaisesRegex(ValueError, "Duplicate prediction key"):
                build_mechanism_audit(
                    predictions_path=path,
                    run_id="nested",
                    id_template="plain",
                    positive_label="truthful",
                    bootstrap_samples=20,
                    seed=7,
                )


if __name__ == "__main__":
    unittest.main()
