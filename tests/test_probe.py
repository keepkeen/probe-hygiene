import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from probe_hygiene.probe import (
    _centered_one_hot,
    _prepare_leace_covariance,
    add_length_buckets,
    erase_leace_by_feature,
    labels_for,
    run_probe_audit,
    split_indices,
)


class ProbeTests(unittest.TestCase):
    def test_add_length_buckets(self):
        rows = [{"prompt_length_words": value} for value in [1, 2, 3, 4, 5, 6]]
        add_length_buckets(rows)
        self.assertEqual({row["length_bucket"] for row in rows}, {"short", "medium", "long"})

    def test_source_heldout_split(self):
        rows = [
            {"target_label": "A", "dataset_source": "src_train"},
            {"target_label": "B", "dataset_source": "src_train"},
            {"target_label": "A", "dataset_source": "src_test"},
            {"target_label": "B", "dataset_source": "src_test"},
        ]
        train, test = split_indices(
            rows,
            target="target_label",
            split="source_heldout",
            seed=0,
            heldout_sources=["src_test"],
        )
        self.assertEqual(train.tolist(), [0, 1])
        self.assertEqual(test.tolist(), [2, 3])
        with self.assertRaises(ValueError):
            split_indices(rows, target="target_label", split="source_heldout", seed=0)

    def test_source_heldout_split_supports_high_stakes_fields(self):
        rows = [
            {"target_label": "A", "source_family": "training"},
            {"target_label": "B", "source_family": "training"},
            {"target_label": "A", "source_family": "toolace"},
            {"target_label": "B", "source_family": "toolace"},
        ]
        train, test = split_indices(
            rows,
            target="target_label",
            split="source_heldout",
            seed=0,
            heldout_sources=["toolace"],
        )
        self.assertEqual(train.tolist(), [0, 1])
        self.assertEqual(test.tolist(), [2, 3])

    def test_random_split_falls_back_for_high_cardinality_targets(self):
        rows = [{"topic": f"topic_{index // 2}"} for index in range(40)]
        train, test = split_indices(rows, target="topic", split="random", seed=0)
        self.assertEqual(len(train), 30)
        self.assertEqual(len(test), 10)

    def test_grouped_random_split_keeps_semantic_ids_disjoint(self):
        rows = []
        for semantic_index in range(24):
            for template_index in range(2):
                rows.append(
                    {
                        "semantic_id": f"sem_{semantic_index}",
                        "target_label": "A" if semantic_index % 2 == 0 else "B",
                        "template_id": f"template_{template_index}",
                    }
                )

        train, test = split_indices(rows, target="target_label", split="grouped_random", seed=0)
        train_semantic_ids = {rows[index]["semantic_id"] for index in train}
        test_semantic_ids = {rows[index]["semantic_id"] for index in test}

        self.assertTrue(train_semantic_ids)
        self.assertTrue(test_semantic_ids)
        self.assertTrue(train_semantic_ids.isdisjoint(test_semantic_ids))

    def test_run_probe_audit_on_toy_data(self):
        rng = np.random.default_rng(0)
        rows = []
        activations = []
        labels = ["Algebra", "Geometry"]
        templates = {"Algebra": "bare_answer", "Geometry": "qa_colon"}
        for index in range(40):
            label = labels[index % 2]
            template = templates[label]
            vector = rng.normal(0, 0.05, size=(2, 4))
            vector[:, 0] += 1.0 if label == "Algebra" else -1.0
            vector[:, 1] += 1.0 if template == "bare_answer" else -1.0
            rows.append(
                {
                    "target_label": label,
                    "example_id": f"toy_{index}",
                    "semantic_id": f"toy_sem_{index // 2}",
                    "template_id": template,
                    "source_family": "toy",
                    "prompt_length_words": 10 + index,
                    "confounded_train_candidate": index < 30,
                    "indistribution_test_candidate": 30 <= index < 34,
                    "counterfactual_test_candidate": index >= 34,
                }
            )
            activations.append(vector)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            activation_path = tmp_path / "toy.npz"
            metadata_path = tmp_path / "toy.metadata.jsonl"
            output_path = tmp_path / "result.json"
            prediction_path = tmp_path / "predictions.jsonl"
            np.savez_compressed(
                activation_path,
                activations=np.array(activations, dtype=np.float16),
                layers=np.array([0, 1], dtype=np.int32),
            )
            with metadata_path.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            result = run_probe_audit(
                activations_path=activation_path,
                metadata_path=metadata_path,
                output_json=output_path,
                tasks=["target_label", "template_id"],
                metadata_features=["template_id"],
                splits=["random", "confounded_id"],
                prediction_output_jsonl=prediction_path,
            )
            prediction_records = [
                json.loads(line)
                for line in prediction_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        self.assertTrue(result["linear_probes"])
        self.assertTrue(result["metadata_baselines"])
        self.assertTrue(prediction_records)
        self.assertEqual({record["task"] for record in prediction_records}, {"target_label"})
        self.assertIn("semantic_id", prediction_records[0])
        self.assertIn("source_family", prediction_records[0])
        self.assertIn("score", prediction_records[0])
        self.assertIn("score_by_class", prediction_records[0])
        random_target = [
            row
            for row in result["linear_probes"]
            if row["task"] == "target_label" and row["split"] == "random"
        ]
        self.assertGreaterEqual(max(row["accuracy"] for row in random_target), 0.9)

    def test_erasure_methods_reduce_confound_leakage_on_orthogonal_toy_data(self):
        rng = np.random.default_rng(1)
        rows = []
        activations = []
        combos = [
            ("Algebra", "bare_answer"),
            ("Algebra", "qa_colon"),
            ("Geometry", "bare_answer"),
            ("Geometry", "qa_colon"),
        ]
        for is_train, repeats in [(True, 20), (False, 10)]:
            for label, template in combos:
                for _ in range(repeats):
                    vector = rng.normal(0, 0.01, size=(1, 4)).astype(np.float32)
                    vector[0, 0] += 3.0 if template == "bare_answer" else -3.0
                    vector[0, 1] += 3.0 if label == "Algebra" else -3.0
                    rows.append(
                        {
                            "target_label": label,
                            "template_id": template,
                            "source_family": "toy",
                            "prompt_length_words": len(rows) + 10,
                            "confounded_train_candidate": is_train,
                            "indistribution_test_candidate": not is_train,
                            "counterfactual_test_candidate": False,
                        }
                    )
                    activations.append(vector)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            activation_path = tmp_path / "toy_erasure.npz"
            metadata_path = tmp_path / "toy_erasure.metadata.jsonl"
            output_path = tmp_path / "result.json"
            np.savez_compressed(
                activation_path,
                activations=np.array(activations, dtype=np.float32),
                layers=np.array([0], dtype=np.int32),
            )
            with metadata_path.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            result = run_probe_audit(
                activations_path=activation_path,
                metadata_path=metadata_path,
                output_json=output_path,
                tasks=["target_label", "template_id"],
                metadata_features=[],
                residualize_features=["template_id"],
                linear_layers=[0],
                residualize_layers=[0],
                erasure_methods=["ridge_residual", "inlp", "leace"],
                ridge_alpha=1e-6,
                inlp_iterations=3,
                splits=["confounded_id"],
                run_label_shuffle=False,
            )

        residualized = {
            row["erasure_method"]: row for row in result["residualized_probes"]
        }
        self.assertEqual(set(residualized), {"ridge_residual", "inlp", "leace"})
        for row in residualized.values():
            self.assertGreaterEqual(row["accuracy"], 0.9)
            self.assertLessEqual(row["confound_leakage_accuracy"], 0.65)
        self.assertGreater(residualized["inlp"]["removed_rank"], 0)
        self.assertGreater(residualized["leace"]["removed_rank"], 0)

    def test_cached_leace_covariance_matches_uncached_result(self):
        rng = np.random.default_rng(2)
        x_train = rng.normal(size=(36, 8)).astype(np.float32)
        x_test = rng.normal(size=(12, 8)).astype(np.float32)
        rows = []
        for index in range(48):
            rows.append(
                {
                    "template_id": "a" if index % 2 == 0 else "b",
                }
            )
        train_indices = np.arange(36, dtype=np.int64)
        test_indices = np.arange(36, 48, dtype=np.int64)
        uncached_train, uncached_test, uncached_info = erase_leace_by_feature(
            x_train,
            x_test,
            rows,
            train_indices,
            test_indices,
            "template_id",
            ridge=1e-4,
        )
        prepared = _prepare_leace_covariance(x_train, ridge=1e-4)
        cached_train, cached_test, cached_info = erase_leace_by_feature(
            x_train,
            x_test,
            rows,
            train_indices,
            test_indices,
            "template_id",
            ridge=1e-4,
            prepared=prepared,
        )

        self.assertEqual(uncached_info["removed_rank"], cached_info["removed_rank"])
        np.testing.assert_allclose(uncached_train, cached_train, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(uncached_test, cached_test, rtol=1e-6, atol=1e-6)

    def test_solve_leace_reduces_confound_cross_covariance(self):
        rng = np.random.default_rng(3)
        x_train = rng.normal(size=(28, 6)).astype(np.float32)
        x_test = rng.normal(size=(10, 6)).astype(np.float32)
        rows = [{"source_family": f"src_{index % 4}"} for index in range(38)]
        train_indices = np.arange(28, dtype=np.int64)
        test_indices = np.arange(28, 38, dtype=np.int64)
        solve_train, solve_test, solve_info = erase_leace_by_feature(
            x_train,
            x_test,
            rows,
            train_indices,
            test_indices,
            "source_family",
            ridge=1e-4,
        )
        y_train = labels_for(rows, train_indices, "source_family")
        concept_centered = _centered_one_hot(y_train)
        before = (x_train - x_train.mean(axis=0, keepdims=True)).T @ concept_centered
        after = (solve_train - solve_train.mean(axis=0, keepdims=True)).T @ concept_centered

        self.assertGreater(solve_info["removed_rank"], 0)
        self.assertEqual(solve_test.shape, x_test.shape)
        self.assertLess(np.linalg.norm(after), np.linalg.norm(before) * 0.02)


if __name__ == "__main__":
    unittest.main()
