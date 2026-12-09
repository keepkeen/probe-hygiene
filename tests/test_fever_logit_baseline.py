import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from probe_hygiene.fever_logit_baseline import (
    audit_logit_margins,
    labels_from_scores,
    write_report,
)


class FeverLogitBaselineTests(unittest.TestCase):
    def test_labels_from_scores_respects_threshold(self):
        labels = labels_from_scores(
            np.asarray([-1.0, 0.0, 0.5]),
            threshold=0.0,
            positive_label="truthful",
            negative_label="false",
        )
        self.assertEqual(labels.tolist(), ["false", "false", "truthful"])

    def test_oof_threshold_audit_covers_all_templates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            fold_rows = []
            margins = []
            templates = ["original_claim_plain", "heldout"]
            for fold in range(5):
                for label, score in [("false", -1.0), ("truthful", 1.0)]:
                    for repeat in range(2):
                        semantic_id = f"{fold}-{label}-{repeat}"
                        fold_rows.append(
                            {
                                "semantic_id": semantic_id,
                                "template_id": "original_claim_plain",
                                "semantic_fold": fold,
                            }
                        )
                        for template in templates:
                            rows.append(
                                {
                                    "semantic_id": semantic_id,
                                    "example_id": f"{semantic_id}-{template}",
                                    "template_id": template,
                                    "target_label": label,
                                }
                            )
                            margins.append(score + (0.1 if template == "heldout" else 0.0))
            manifest = root / "factorial.jsonl"
            fold_manifest = root / "folds.jsonl"
            margin_path = root / "margins.npy"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            fold_manifest.write_text(
                "".join(json.dumps(row) + "\n" for row in fold_rows), encoding="utf-8"
            )
            np.save(margin_path, np.asarray(margins, dtype=np.float32))
            result, predictions = audit_logit_margins(
                margins_path=margin_path,
                manifest=manifest,
                fold_manifest=fold_manifest,
                primary_template="original_claim_plain",
                fold_primary_template=None,
                positive_label="truthful",
                negative_label="false",
            )
            self.assertEqual(len(result["thresholds"]), 5)
            self.assertEqual(len(predictions), len(rows) * 2)
            self.assertTrue(all(row["correct"] for row in predictions))
            self.assertEqual(
                {row["eval_template"] for row in result["aggregate_metrics"]},
                set(templates),
            )
            report_path = root / "report.md"
            write_report(result, report_path)
            self.assertIn("| fixed_zero | heldout |", report_path.read_text())


if __name__ == "__main__":
    unittest.main()
