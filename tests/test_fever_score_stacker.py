import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from probe_hygiene.fever_score_stacker import build_score_stacker_audit, write_report


class FeverScoreStackerTests(unittest.TestCase):
    def test_nested_stacker_runs_without_outer_test_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            activations = []
            templates = ["claim_plain", "fact_check", "verification_question"]
            for fold in range(5):
                for label, sign in [("false", -1.0), ("truthful", 1.0)]:
                    for repeat in range(3):
                        semantic_id = f"{fold}-{label}-{repeat}"
                        for template in templates:
                            rows.append(
                                {
                                    "semantic_id": semantic_id,
                                    "example_id": f"{semantic_id}-{template}",
                                    "semantic_fold": fold,
                                    "template_id": template,
                                    "target_label": label,
                                    "claim": f"{label} signal example {repeat}",
                                }
                            )
                            activations.append([[sign, repeat / 10.0]])
            metadata_path = root / "metadata.jsonl"
            metadata_path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            activation_path = root / "acts.npz"
            np.savez_compressed(
                activation_path,
                activations=np.asarray(activations, dtype=np.float32),
                layers=np.asarray([0], dtype=np.int32),
            )
            sentence_rows = [row for row in rows if row["template_id"] == "claim_plain"]
            sentence_metadata_path = root / "sentence_metadata.jsonl"
            sentence_metadata_path.write_text(
                "".join(json.dumps(row) + "\n" for row in sentence_rows), encoding="utf-8"
            )
            sentence_embedding_path = root / "sentence_embeddings.npy"
            np.save(
                sentence_embedding_path,
                np.asarray(
                    [
                        [1.0 if row["target_label"] == "truthful" else -1.0, 0.0]
                        for row in sentence_rows
                    ],
                    dtype=np.float32,
                ),
            )
            selections = []
            for fold in range(5):
                validation_fold = (fold - 1) % 5
                train_folds = [item for item in range(5) if item not in {fold, validation_fold}]
                for protocol in ["id_selected", "mixed_selected"]:
                    selections.append(
                        {
                            "model_id": "toy",
                            "run_id": "nested",
                            "selection_protocol": protocol,
                            "outer_test_fold": fold,
                            "inner_validation_fold": validation_fold,
                            "inner_train_folds": train_folds,
                            "layer": 0,
                            "config": {"classifier": "ridge", "alpha": 1.0},
                        }
                    )
            nested_path = root / "nested.json"
            nested_path.write_text(
                json.dumps({"models": [{"model_id": "toy", "selections": selections}]}),
                encoding="utf-8",
            )
            config_path = root / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "models": [
                            {
                                "model_id": "toy",
                                "activations": str(activation_path),
                            }
                        ],
                        "templates": templates,
                        "target": "target_label",
                        "positive_label": "truthful",
                        "seed": 1,
                        "stacker_incremental_bootstrap_samples": 100,
                    }
                ),
                encoding="utf-8",
            )
            result, predictions = build_score_stacker_audit(
                config_path=config_path,
                nested_result_path=nested_path,
                metadata_path=metadata_path,
                base_dir=root,
                split_id="toy_folds",
                sentence_embeddings_path=sentence_embedding_path,
                sentence_metadata_path=sentence_metadata_path,
            )
            self.assertEqual(len(predictions), 30 * 3 * 2 * 5)
            self.assertTrue(all(row["correct"] for row in predictions))
            self.assertEqual(
                {row["selection_protocol"] for row in result["aggregate_metrics"]},
                {
                    "id_selected:activation_only",
                    "id_selected:tfidf_claim",
                    "id_selected:tfidf_activation_stacker",
                    "id_selected:e5_claim",
                    "id_selected:e5_activation_stacker",
                    "mixed_selected:activation_only",
                    "mixed_selected:tfidf_claim",
                    "mixed_selected:tfidf_activation_stacker",
                    "mixed_selected:e5_claim",
                    "mixed_selected:e5_activation_stacker",
                },
            )
            self.assertEqual(len(result["incremental_comparisons"]), 12)
            self.assertTrue(
                all(row["accuracy_delta"] == 0.0 for row in result["incremental_comparisons"])
            )
            self.assertTrue(
                all(row["auroc_delta"] == 0.0 for row in result["incremental_comparisons"])
            )
            report_path = root / "report.md"
            write_report(result, report_path)
            self.assertIn("Incremental Paired Comparisons", report_path.read_text())


if __name__ == "__main__":
    unittest.main()
