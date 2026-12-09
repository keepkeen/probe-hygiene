import json
import tempfile
import unittest
from pathlib import Path

from probe_hygiene.calibration_baselines import build_calibration_baselines


class CalibrationBaselinesTests(unittest.TestCase):
    def test_calibration_baselines_on_shifted_scores(self):
        rows = []
        for split, shift in [
            ("train", 0.0),
            ("id_validation", 0.0),
            ("cf_validation", -1.0),
            ("id_test", 0.0),
            ("cf_test", -1.0),
            ("unseen_template_test", -0.5),
        ]:
            template = {
                "train": "claim_plain",
                "id_validation": "claim_plain",
                "cf_validation": "fact_check",
                "id_test": "claim_plain",
                "cf_test": "fact_check",
                "unseen_template_test": "verification_question",
            }[split]
            for index in range(12):
                label = "truthful" if index % 2 == 0 else "false"
                base_score = 1.5 if label == "truthful" else -1.5
                rows.append(
                    {
                        "config_id": "default",
                        "split": split,
                        "semantic_id": f"{split}:{index}",
                        "example_id": f"{split}:{index}",
                        "template_id": template,
                        "threshold_protocol": "fixed_zero",
                        "score": base_score + shift,
                        "y_true": label,
                        "y_pred": label,
                        "correct": True,
                    }
                )

        with tempfile.TemporaryDirectory() as tmp:
            predictions = Path(tmp) / "predictions.jsonl"
            output = Path(tmp) / "calibration.json"
            report = Path(tmp) / "calibration.md"
            predictions.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            result = build_calibration_baselines(
                predictions=predictions,
                output_json=output,
                report_md=report,
                config_ids=None,
                calibration_splits=["id_validation", "cf_validation", "mixed_validation"],
                test_splits=["cf_test", "unseen_template_test"],
                positive_label="truthful",
                seed=13,
            )

            self.assertTrue(output.exists())
            self.assertTrue(report.exists())

        methods = {row["method"] for row in result["rows"]}
        self.assertIn("fixed_zero", methods)
        self.assertIn("platt_cf_validation", methods)
        self.assertIn("isotonic_mixed_validation", methods)
        self.assertIn("template_threshold_cf_validation", methods)


if __name__ == "__main__":
    unittest.main()
