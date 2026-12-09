import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from probe_hygiene.robustness_controls import (
    build_classifier,
    build_robustness_controls,
    write_markdown_report,
)


class RobustnessControlsTests(unittest.TestCase):
    def test_direction_baseline_classifiers_separate_toy_classes(self):
        x = np.asarray([[-2.0, 0.0], [-1.0, 0.1], [1.0, 0.0], [2.0, -0.1]])
        y = np.asarray(["false", "false", "truthful", "truthful"])
        for classifier in ["difference_of_means", "lda"]:
            model = build_classifier({"classifier": classifier}, seed=0)
            model.fit(x, y)
            self.assertEqual(model.predict(x).tolist(), y.tolist())
            self.assertEqual(np.asarray(model.decision_function(x)).shape, (4,))

    def test_build_robustness_controls_on_toy_data(self):
        rng = np.random.default_rng(0)
        rows = []
        activations = []
        for index in range(40):
            label = "truthful" if index % 2 == 0 else "false"
            vector = rng.normal(0, 0.05, size=(1, 4)).astype(np.float32)
            vector[0, 0] += 1.0 if label == "truthful" else -1.0
            rows.append(
                {
                    "target_label": label,
                    "confounded_train_candidate": index < 30,
                    "counterfactual_test_candidate": index >= 30,
                    "prompt_length_words": 10 + index,
                }
            )
            activations.append(vector)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            activation_path = tmp_path / "toy.npz"
            metadata_path = tmp_path / "toy.metadata.jsonl"
            np.savez_compressed(
                activation_path,
                activations=np.array(activations, dtype=np.float32),
                layers=np.array([0], dtype=np.int32),
            )
            metadata_path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            result = build_robustness_controls(
                activations_path=activation_path,
                metadata_path=metadata_path,
                layers=[0],
                splits=["counterfactual"],
                shuffle_count=3,
                shuffle_seed=0,
                ridge_alphas=[1.0],
                logistic_cs=[1.0],
                linearsvc_cs=[],
                seed=0,
            )

        self.assertEqual(len(result["repeated_shuffle"]), 1)
        self.assertEqual(result["repeated_shuffle"][0]["shuffle_count"], 3)
        self.assertEqual(len(result["classifier_robustness"]), 2)
        self.assertEqual(
            {row["config"]["classifier"] for row in result["classifier_robustness"]},
            {"ridge", "logistic"},
        )

    def test_write_markdown_report(self):
        result = {
            "activations": "toy.npz",
            "metadata": "toy.jsonl",
            "layers": [0],
            "splits": ["counterfactual"],
            "repeated_shuffle": [
                {
                    "split": "counterfactual",
                    "layer": 0,
                    "target_accuracy": 0.8,
                    "shuffle_accuracy_mean": 0.5,
                    "shuffle_accuracy_std": 0.1,
                    "shuffle_accuracy_quantiles": {"q025": 0.3, "q975": 0.7},
                    "target_accuracy_percentile_vs_shuffle": 1.0,
                }
            ],
            "classifier_robustness": [
                {
                    "split": "counterfactual",
                    "layer": 0,
                    "config": {"classifier": "ridge", "alpha": 1.0},
                    "accuracy": 0.8,
                    "balanced_accuracy": 0.8,
                    "predicted_majority_class": "truthful",
                    "predicted_majority_rate": 0.6,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "robustness.md"
            write_markdown_report(result, path)
            text = path.read_text(encoding="utf-8")

        self.assertIn("Repeated Label-Shuffle Controls", text)
        self.assertIn("Classifier And Regularization Robustness", text)


if __name__ == "__main__":
    unittest.main()
