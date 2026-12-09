import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from probe_hygiene.fever_factorial_audit import (
    build_factorial_audit,
    candidate_selection_score,
    fit_candidate_grid,
    load_factorial_activations,
    select_candidate,
    validate_template_protocol,
    write_report,
)


class FeverFactorialAuditTests(unittest.TestCase):
    def setUp(self):
        self.id_template = "original_claim_plain"
        self.shift_templates = ["pv_fact_check", "sv_binary", "independent_formal"]

    def candidate(self, *, representation, layer, id_accuracy, shift_accuracies):
        validation = {self.id_template: id_accuracy}
        validation.update(dict(zip(self.shift_templates, shift_accuracies)))
        return {
            "representation": representation,
            "layer": layer,
            "config": {"classifier": "ridge", "alpha": 1.0},
            "validation_accuracy": validation,
        }

    def test_id_and_mixed_selection_use_different_frozen_objectives(self):
        id_specialist = self.candidate(
            representation="last_prompt_token",
            layer=28,
            id_accuracy=0.90,
            shift_accuracies=[0.40, 0.50, 0.60],
        )
        robust = self.candidate(
            representation="mean_claim",
            layer=14,
            id_accuracy=0.80,
            shift_accuracies=[0.78, 0.79, 0.77],
        )
        candidates = [id_specialist, robust]
        common = {
            "id_template": self.id_template,
            "shift_validation_templates": self.shift_templates,
            "representation_order": ["last_prompt_token", "mean_claim"],
        }
        self.assertIs(
            select_candidate(candidates, protocol="id_selected", **common),
            id_specialist,
        )
        self.assertIs(
            select_candidate(candidates, protocol="mixed_selected", **common),
            robust,
        )
        self.assertEqual(
            candidate_selection_score(
                robust,
                protocol="mixed_selected",
                id_template=self.id_template,
                shift_validation_templates=self.shift_templates,
            ),
            0.77,
        )

    def test_id_tie_break_does_not_use_shift_accuracy(self):
        first = self.candidate(
            representation="last_prompt_token",
            layer=14,
            id_accuracy=0.8,
            shift_accuracies=[0.1, 0.1, 0.1],
        )
        second = self.candidate(
            representation="mean_claim",
            layer=14,
            id_accuracy=0.8,
            shift_accuracies=[1.0, 1.0, 1.0],
        )
        selected = select_candidate(
            [first, second],
            protocol="id_selected",
            id_template=self.id_template,
            shift_validation_templates=self.shift_templates,
            representation_order=["last_prompt_token", "mean_claim"],
        )
        self.assertIs(selected, first)

    def test_template_protocol_requires_complete_factorial(self):
        rows = []
        templates = {
            self.id_template: ("original", "train_id"),
            "pv_fact_check": ("prefix", "shift_validation"),
            "sv_binary": ("suffix", "shift_validation"),
            "independent_formal": ("independent", "shift_validation"),
        }
        for semantic_id in ["s0", "s1"]:
            for template, (family, role) in templates.items():
                rows.append(
                    {
                        "semantic_id": semantic_id,
                        "target_label": "truthful" if semantic_id == "s0" else "false",
                        "template_id": template,
                        "template_family": family,
                        "environment_role": role,
                    }
                )
        observed, metadata = validate_template_protocol(
            rows,
            id_template=self.id_template,
            shift_validation_templates=self.shift_templates,
        )
        self.assertEqual(set(observed), set(templates))
        self.assertEqual(metadata["sv_binary"]["role"], "shift_validation")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            validate_template_protocol(
                rows[:-1],
                id_template=self.id_template,
                shift_validation_templates=self.shift_templates,
            )

    def test_memmap_loader_requires_complete_matching_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            activation_path = root / "acts.npy"
            array = np.lib.format.open_memmap(
                activation_path,
                mode="w+",
                dtype=np.float16,
                shape=(8, 2, 2, 3),
            )
            array[:] = 0
            array.flush()
            summary_path = activation_path.with_suffix(".summary.json")
            summary_path.write_text(
                json.dumps(
                    {
                        "storage": "memmap",
                        "representations": ["last_prompt_token", "mean_claim"],
                        "resolved_layers": [0, 2],
                        "manifest_sha256": "manifest-hash",
                    }
                ),
                encoding="utf-8",
            )
            activation_path.with_suffix(".state.json").write_text(
                json.dumps(
                    {
                        "complete": True,
                        "completed_rows": 8,
                        "fingerprint": "abc",
                        "fingerprint_payload": {"manifest_sha256": "manifest-hash"},
                    }
                ),
                encoding="utf-8",
            )
            loaded, representations, layers, _, fingerprint = load_factorial_activations(
                model_spec={
                    "activations": str(activation_path),
                    "summary": str(summary_path),
                    "representations": ["last_prompt_token", "mean_claim"],
                    "layers": [0, 2],
                },
                base_dir=root,
                expected_rows=8,
                expected_manifest_sha256="manifest-hash",
            )
            self.assertEqual(loaded.shape, (8, 2, 2, 3))
            self.assertEqual(representations, {"last_prompt_token": 0, "mean_claim": 1})
            self.assertEqual(layers, {0: 0, 2: 1})
            self.assertEqual(fingerprint, "abc")

    def test_cached_parallel_grid_exactly_matches_pipeline_grid(self):
        rows = []
        activations = []
        templates = [self.id_template, *self.shift_templates]
        for fold in range(4):
            for item in range(8):
                label = "truthful" if item % 2 == 0 else "false"
                for template_index, template in enumerate(templates):
                    rows.append(
                        {
                            "semantic_fold": fold,
                            "target_label": label,
                            "template_id": template,
                        }
                    )
                    activations.append(
                        [
                            [
                                [
                                    1.0 if label == "truthful" else -1.0,
                                    float(item),
                                    float(template_index),
                                ]
                            ]
                        ]
                    )
        activation_array = np.asarray(activations, dtype=np.float32)
        activation_array = np.repeat(activation_array, 2, axis=1)
        activation_array = np.repeat(activation_array, 2, axis=2)
        activation_array[:, 1, :, 2] += 0.25
        activation_array[:, :, 1, 1] -= 0.5
        train_indices = np.asarray(
            [
                index
                for index, row in enumerate(rows)
                if row["template_id"] == self.id_template and row["semantic_fold"] in {0, 1, 2}
            ],
            dtype=np.int64,
        )
        validation_indices = {
            template: np.asarray(
                [
                    index
                    for index, row in enumerate(rows)
                    if row["template_id"] == template and row["semantic_fold"] == 3
                ],
                dtype=np.int64,
            )
            for template in templates
        }
        configs = [
            {"classifier": "ridge", "alpha": 0.1},
            {"classifier": "ridge", "alpha": 1.0},
            {"classifier": "logistic", "C": 0.1},
            {"classifier": "linearsvc", "C": 0.1},
        ]
        common = {
            "activations": activation_array,
            "rows": rows,
            "train_indices": train_indices,
            "validation_indices": validation_indices,
            "representation_positions": {"mean_claim": 0, "mean_prompt": 1},
            "layer_positions": {0: 0, 2: 1},
            "configs": configs,
            "target": "target_label",
            "seed": 38,
        }
        sequential = fit_candidate_grid(**common, candidate_jobs=1)
        parallel = fit_candidate_grid(**common, candidate_jobs=4)
        self.assertEqual(sequential, parallel)

    def test_small_nested_factorial_runs_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "factorial.jsonl"
            templates = {
                self.id_template: ("original", "train_id"),
                "pv_fact_check": ("prefix", "shift_validation"),
                "sv_binary": ("suffix", "shift_validation"),
                "independent_formal": ("independent", "shift_validation"),
                "heldout": ("independent", "shift_test"),
            }
            rows = []
            activation_rows = []
            for fold in range(5):
                for label_index, label in enumerate(["false", "truthful"]):
                    for repeat in range(2):
                        semantic_id = f"f{fold}-{label}-{repeat}"
                        signal = -1.0 if label_index == 0 else 1.0
                        for template_id, (family, role) in templates.items():
                            rows.append(
                                {
                                    "semantic_id": semantic_id,
                                    "example_id": f"{semantic_id}-{template_id}",
                                    "semantic_fold": fold,
                                    "target_label": label,
                                    "template_id": template_id,
                                    "template_family": family,
                                    "environment_role": role,
                                }
                            )
                            activation_rows.append([[[signal, float(repeat)]]])
            manifest_path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            activation_path = root / "acts.npy"
            activation_array = np.lib.format.open_memmap(
                activation_path,
                mode="w+",
                dtype=np.float16,
                shape=(len(rows), 1, 1, 2),
            )
            activation_array[:] = np.asarray(activation_rows, dtype=np.float16)
            activation_array.flush()
            summary_path = activation_path.with_suffix(".summary.json")
            summary_path.write_text(
                json.dumps(
                    {
                        "storage": "memmap",
                        "representations": ["mean_claim"],
                        "resolved_layers": [0],
                        "manifest_sha256": manifest_sha256,
                    }
                ),
                encoding="utf-8",
            )
            activation_path.with_suffix(".state.json").write_text(
                json.dumps(
                    {
                        "complete": True,
                        "completed_rows": len(rows),
                        "fingerprint": "synthetic",
                        "fingerprint_payload": {"manifest_sha256": manifest_sha256},
                    }
                ),
                encoding="utf-8",
            )
            config_path = root / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "bootstrap_samples": 20,
                        "folds": [0, 1, 2, 3, 4],
                        "id_template": self.id_template,
                        "linearsvc_cs": [],
                        "logistic_cs": [],
                        "models": [
                            {
                                "activations": str(activation_path),
                                "layers": [0],
                                "model_id": "synthetic",
                                "representations": ["mean_claim"],
                                "summary": str(summary_path),
                            }
                        ],
                        "positive_label": "truthful",
                        "protocol": "test_factorial_v1",
                        "ridge_alphas": [1.0],
                        "seed": 9,
                        "shift_validation_templates": self.shift_templates,
                        "target": "target_label",
                        "template_manifest": str(manifest_path),
                    }
                ),
                encoding="utf-8",
            )
            result, predictions = build_factorial_audit(
                config_path=config_path,
                base_dir=root,
                checkpoint_dir=root / "checkpoints",
            )
            self.assertEqual(len(predictions), 20 * len(templates) * 6)
            self.assertTrue(all(row["correct"] for row in predictions))
            self.assertEqual(len(result["paired_comparisons"]), len(templates))
            self.assertEqual(len(result["layer0_paired_comparisons"]), len(templates))
            self.assertEqual(len(result["readout_paired_comparisons"]), len(templates))
            self.assertEqual(
                {row["run_id"] for row in result["nested_selection_frequencies"]},
                {"nested_factorial", "nested_layer0", "nested_readout_mean_claim"},
            )
            report_path = root / "report.md"
            write_report(result, report_path)
            report = report_path.read_text()
            self.assertLess(
                report.index("## Paired ID-only versus Shift-aware Results"),
                report.index("## Layer-0 Input-Representation Baseline"),
            )
            self.assertIn("## Readout-Constrained Nested Results", report)
            self.assertEqual(
                {row["fold_count"] for row in result["nested_selection_frequencies"]},
                {5},
            )


if __name__ == "__main__":
    unittest.main()
