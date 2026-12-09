import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from probe_hygiene.activations import sha256_file
from probe_hygiene.fever_evidence_correctness_audit import (
    build_audit,
    output_features,
    select_candidate,
)


class FeverEvidenceCorrectnessAuditTests(unittest.TestCase):
    def test_output_features_include_signed_and_absolute_margin(self):
        row = {
            "true_false_margin": -2.5,
            "restricted_binary_entropy_nats": 0.2,
            "full_vocab_next_token_entropy_nats": 1.2,
            "prompt_mean_nll": 3.4,
            "top1_next_token_log_probability": -0.4,
            "output_format_valid": True,
        }
        features = output_features(row)
        np.testing.assert_allclose(features[:2], [-2.5, 2.5])
        self.assertEqual(features[-1], 1.0)

    def test_selection_uses_only_the_requested_objective_and_stable_ties(self):
        candidates = [
            {
                "candidate_id": "first",
                "id_balanced_accuracy": 0.7,
                "shift_balanced_accuracy": 0.5,
                "mixed_balanced_accuracy": 0.6,
            },
            {
                "candidate_id": "second",
                "id_balanced_accuracy": 0.6,
                "shift_balanced_accuracy": 0.8,
                "mixed_balanced_accuracy": 0.7,
            },
        ]
        self.assertEqual(
            select_candidate(candidates, protocol="id_selected")["candidate_id"],
            "first",
        )
        self.assertEqual(
            select_candidate(candidates, protocol="shift_selected")["candidate_id"],
            "second",
        )
        self.assertEqual(
            select_candidate(candidates, protocol="mixed_selected")["candidate_id"],
            "second",
        )

    def test_synthetic_five_fold_audit_runs_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.jsonl"
            predictions_path = root / "predictions.jsonl"
            activations_path = root / "activations.npy"
            summary_path = root / "summary.json"
            state_path = root / "state.json"
            config_path = root / "config.json"
            rows = []
            rng = np.random.default_rng(9)
            for semantic_index in range(20):
                target = "correct" if semantic_index % 2 == 0 else "incorrect"
                for template, role in (
                    ("direct", "train_id"),
                    ("formal", "shift_validation"),
                    ("question", "shift_test"),
                ):
                    rows.append(
                        {
                            "example_id": f"s{semantic_index}:{template}",
                            "semantic_id": f"s{semantic_index}",
                            "semantic_fold": semantic_index % 5,
                            "page_component": f"p{semantic_index}",
                            "template_id": template,
                            "environment_role": role,
                            "prompt": (
                                f"shared evidence claim group {semantic_index % 2} {template}"
                            ),
                            "correctness_label": target,
                            "true_false_margin": 2.0 if target == "correct" else -2.0,
                            "restricted_binary_entropy_nats": 0.2,
                            "full_vocab_next_token_entropy_nats": 1.0,
                            "prompt_mean_nll": 2.0,
                            "top1_next_token_log_probability": -0.2,
                            "output_format_valid": True,
                        }
                    )
            manifest_path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            predictions_path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            activations = rng.normal(size=(len(rows), 2, 4)).astype(np.float16)
            for index, row in enumerate(rows):
                direction = 1.0 if row["correctness_label"] == "correct" else -1.0
                activations[index, :, 0] = direction
            np.save(activations_path, activations)
            fingerprint = "synthetic-fingerprint"
            summary_path.write_text(
                json.dumps(
                    {
                        "manifest_sha256": sha256_file(manifest_path),
                        "extraction_fingerprint": fingerprint,
                        "activation_shape": list(activations.shape),
                        "resolved_layers": [0, 1],
                        "strict_correctness_counts": {"correct": 30, "incorrect": 30},
                        "invalid_output_rate": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            state_path.write_text(
                json.dumps(
                    {
                        "fingerprint": fingerprint,
                        "complete": True,
                        "completed_rows": len(rows),
                    }
                ),
                encoding="utf-8",
            )
            config = {
                "manifest": str(manifest_path),
                "manifest_sha256": sha256_file(manifest_path),
                "folds": [0, 1, 2, 3, 4],
                "templates": {
                    "train_id": "direct",
                    "shift_validation": "formal",
                    "shift_test": "question",
                },
                "target": "correctness_label",
                "selection_protocols": ["id_selected"],
                "activation_candidates": [
                    {
                        "candidate_id": "l1_ridge",
                        "layer": 1,
                        "config": {"classifier": "ridge", "alpha": 1.0},
                    }
                ],
                "layer0_baseline_layer": 0,
                "tfidf_cs": [1.0],
                "tfidf_max_features": 100,
                "output_cs": [1.0],
                "bootstrap_samples": 2,
                "seed": 1,
                "audit_models": {
                    "synthetic": {
                        "activations": str(activations_path),
                        "predictions": str(predictions_path),
                        "state": str(state_path),
                        "summary": str(summary_path),
                    }
                },
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result, predictions = build_audit(config_path=config_path, base_dir=root)
            self.assertTrue(predictions)
            self.assertEqual(result["protocol"], "phase39_fever_evidence_correctness_nested_v1")
            self.assertEqual(
                {row["outer_test_fold"] for row in predictions},
                {0, 1, 2, 3, 4},
            )


if __name__ == "__main__":
    unittest.main()
