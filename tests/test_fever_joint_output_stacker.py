import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from probe_hygiene.fever_joint_output_stacker import build_joint_audit, write_report


class FeverJointOutputStackerTests(unittest.TestCase):
    def test_joint_audit_is_cross_fitted_and_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            templates = ["claim_plain", "fact_check", "verification_question"]
            factorial_templates = {
                "claim_plain": "original_claim_plain",
                "fact_check": "original_fact_check",
                "verification_question": "original_verification_question",
            }
            metadata = []
            stacker_predictions = []
            logit_predictions = []
            feature_manifest = []
            output_features = []
            for fold in range(5):
                for label, sign in (("false", -1.0), ("truthful", 1.0)):
                    for repeat in range(3):
                        semantic_id = f"item-{fold}-{label}-{repeat}"
                        for template_index, template in enumerate(templates):
                            metadata.append(
                                {
                                    "semantic_id": semantic_id,
                                    "example_id": f"{semantic_id}-{template}",
                                    "semantic_fold": fold,
                                    "page_component": f"page-{fold}-{repeat}",
                                    "template_id": template,
                                    "target_label": label,
                                    "negation_flag": label == "false",
                                    "claim_length_words": 5 + repeat,
                                    "prompt_length_words": 10 + template_index,
                                    "source_family": f"source-{repeat}",
                                    "topic": f"topic-{repeat}",
                                }
                            )
                            for method, scale in (
                                ("tfidf_claim", 0.2),
                                ("e5_claim", 0.3),
                                ("activation_only", 1.0),
                            ):
                                stacker_predictions.append(
                                    {
                                        "model_id": "toy",
                                        "base_selection_protocol": "id_selected",
                                        "baseline_method": method,
                                        "eval_template": template,
                                        "outer_test_fold": fold,
                                        "semantic_id": semantic_id,
                                        "y_true": label,
                                        "score": sign * scale + repeat * 0.01,
                                    }
                                )
                            logit_predictions.append(
                                {
                                    "selection_protocol": "fixed_zero",
                                    "eval_template": factorial_templates[template],
                                    "outer_test_fold": fold,
                                    "semantic_id": semantic_id,
                                    "y_true": label,
                                    "score": sign * 0.4 + template_index * 0.01,
                                }
                            )
                            feature_manifest.append(
                                {
                                    "template_id": factorial_templates[template],
                                    "semantic_id": semantic_id,
                                }
                            )
                            output_features.append(
                                [
                                    sign * 0.4,
                                    0.5 - sign * 0.1,
                                    2.0 + template_index * 0.1,
                                    1.0 - sign * 0.1,
                                    -0.2 - template_index * 0.01,
                                ]
                            )

            def write_jsonl(path: Path, rows):
                path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

            metadata_path = root / "metadata.jsonl"
            stacker_path = root / "stacker.jsonl"
            logit_path = root / "logits.jsonl"
            feature_manifest_path = root / "feature_manifest.jsonl"
            output_feature_path = root / "output_features.npy"
            write_jsonl(metadata_path, metadata)
            write_jsonl(stacker_path, stacker_predictions)
            write_jsonl(logit_path, logit_predictions)
            write_jsonl(feature_manifest_path, feature_manifest)
            np.save(output_feature_path, np.asarray(output_features, dtype=np.float32))
            config_path = root / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "bootstrap_samples": 20,
                        "logit_predictions": {"toy": str(logit_path)},
                        "metadata": str(metadata_path),
                        "metadata_hash_dimensions": 4,
                        "output_feature_arrays": {"toy": str(output_feature_path)},
                        "output_feature_columns": [1, 2, 3, 4],
                        "output_feature_manifest": str(feature_manifest_path),
                        "output_feature_names": ["entropy", "vocab_entropy", "nll", "top1"],
                        "protocols": ["id_selected"],
                        "stacker_predictions": str(stacker_path),
                        "template_map": {value: key for key, value in factorial_templates.items()},
                        "templates": templates,
                    }
                ),
                encoding="utf-8",
            )
            result, predictions = build_joint_audit(
                config_path=config_path,
                base_dir=root,
            )
            self.assertEqual(len(predictions), 30 * 3 * 4)
            self.assertEqual(len(result["aggregate_metrics"]), 3 * 4)
            self.assertEqual(len(result["incremental_comparisons"]), 3)
            self.assertEqual(result["output_feature_limit"], None)
            self.assertEqual(
                {row["method"] for row in result["aggregate_metrics"]},
                {
                    "text_metadata",
                    "text_output",
                    "text_output_activation",
                    "activation_residual",
                },
            )
            self.assertTrue(
                all(
                    row["outer_test_fold"] not in row["meta_train_folds"]
                    for row in result["fold_records"]
                )
            )
            report_path = root / "report.md"
            write_report(result, report_path)
            report = report_path.read_text(encoding="utf-8")
            self.assertIn("Activation Increment", report)
            self.assertIn("`entropy`", report)
            self.assertNotIn("remain pending", report)
            self.assertIn("config_sha256", result)
            self.assertIn("stacker_predictions", result["input_sha256"])


if __name__ == "__main__":
    unittest.main()
