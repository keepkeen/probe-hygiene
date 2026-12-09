import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from probe_hygiene.fever_nested_selection import (
    LEGACY_NESTED_SELECTION_PROTOCOL,
    NESTED_PIPELINE_PROTOCOL,
    TRUE_INNER_4FOLD_PIPELINE_PROTOCOL,
    TRUE_INNER_4FOLD_SELECTION_PROTOCOL,
    aggregate_inner_fold_candidates,
    aggregate_metrics,
    bootstrap_mean_ci_chunked,
    build_fever_nested_selection,
    inner_fold_splits,
    paired_inner_validation_indices,
    select_aggregated_candidate,
    write_markdown_report,
)


class FeverNestedSelectionTests(unittest.TestCase):
    def build_fixture(self, root: Path) -> Path:
        templates = ["claim_plain", "fact_check", "verification_question"]
        rows = []
        activation_rows = []
        for fold in range(5):
            for item in range(4):
                truthful = item % 2 == 0
                label = "truthful" if truthful else "false"
                sign = 1.0 if truthful else -1.0
                semantic_id = f"fold{fold}-item{item}"
                for template in templates:
                    rows.append(
                        {
                            "example_id": f"{semantic_id}::{template}",
                            "semantic_id": semantic_id,
                            "semantic_fold": fold,
                            "template_id": template,
                            "target_label": label,
                            "evidence_wiki_url": f"page-{item}",
                            "topic": f"topic-{item}",
                        }
                    )
                    robust = np.asarray([sign, 0.0], dtype=np.float32)
                    fragile_sign = -sign if template == "fact_check" else sign
                    fragile = np.asarray([fragile_sign, 0.0], dtype=np.float32)
                    activation_rows.append([robust, fragile])
        activations = np.asarray(activation_rows, dtype=np.float32)
        activation_path = root / "activations.npz"
        np.savez(activation_path, activations=activations, layers=np.asarray([0, 1]))
        metadata_path = root / "metadata.jsonl"
        with metadata_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        config = {
            "bootstrap_samples": 200,
            "current_test_fold": 4,
            "folds": [0, 1, 2, 3, 4],
            "linearsvc_cs": [],
            "logistic_cs": [],
            "models": [
                {
                    "activations": str(activation_path),
                    "fixed_baseline": {
                        "layer": 0,
                        "config": {"classifier": "ridge", "alpha": 1.0},
                    },
                    "layers": [0, 1],
                    "metadata": str(metadata_path),
                    "model_id": "synthetic",
                }
            ],
            "positive_label": "truthful",
            "ridge_alphas": [1.0],
            "seed": 38,
            "target": "target_label",
            "templates": ["claim_plain", "fact_check", "verification_question"],
        }
        config_path = root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        return config_path

    @staticmethod
    def candidate(layer, config, id_accuracy, cf_accuracy):
        return {
            "layer": layer,
            "layer_pos": layer,
            "config": config,
            "metrics": {
                "id_validation": {"accuracy": id_accuracy},
                "cf_validation": {"accuracy": cf_accuracy},
            },
        }

    def test_true_inner_fold_rotation_uses_each_outer_development_fold_once(self):
        for outer_test_fold in range(5):
            splits = inner_fold_splits(
                [0, 1, 2, 3, 4],
                outer_test_fold=outer_test_fold,
            )
            development_folds = set(range(5)) - {outer_test_fold}
            self.assertEqual([validation for validation, _ in splits], sorted(development_folds))
            for validation_fold, train_folds in splits:
                self.assertEqual(
                    set(train_folds),
                    development_folds - {validation_fold},
                )
                self.assertEqual(len(train_folds), 3)

    def test_inner_candidate_aggregation_and_mixed_ranking(self):
        candidates_by_fold = {}
        for fold, (left_id, left_cf, right_id, right_cf) in enumerate(
            [
                (0.8, 0.6, 0.6, 0.8),
                (0.6, 0.8, 0.8, 0.6),
                (1.0, 0.4, 0.4, 1.0),
                (0.8, 0.6, 0.6, 0.8),
            ]
        ):
            candidates_by_fold[fold] = [
                self.candidate(0, {"classifier": "ridge", "alpha": 1.0}, left_id, left_cf),
                self.candidate(1, {"classifier": "ridge", "alpha": 1.0}, right_id, right_cf),
            ]
        aggregated = aggregate_inner_fold_candidates(candidates_by_fold)
        self.assertAlmostEqual(aggregated[0]["metrics"]["id_validation"]["accuracy"], 0.8)
        self.assertAlmostEqual(aggregated[0]["metrics"]["cf_validation"]["accuracy"], 0.6)
        self.assertEqual(
            [row["inner_validation_fold"] for row in aggregated[0]["inner_fold_metrics"]],
            [0, 1, 2, 3],
        )
        self.assertEqual(select_aggregated_candidate(aggregated, "id_selected")["layer"], 0)
        self.assertEqual(select_aggregated_candidate(aggregated, "mixed_selected")["layer"], 0)

    def test_inner_pairing_rejects_missing_ids_and_label_mismatch(self):
        base_rows = [
            {
                "semantic_fold": 0,
                "semantic_id": "item-0",
                "target_label": "truthful",
                "template_id": "claim_plain",
            },
            {
                "semantic_fold": 0,
                "semantic_id": "item-0",
                "target_label": "truthful",
                "template_id": "fact_check",
            },
        ]
        missing_id = [dict(row) for row in base_rows]
        missing_id[1].pop("semantic_id")
        with self.assertRaisesRegex(ValueError, "no semantic_id"):
            paired_inner_validation_indices(
                missing_id,
                id_template="claim_plain",
                development_shift_template="fact_check",
                validation_fold=0,
                target="target_label",
            )

        mismatched_label = [dict(row) for row in base_rows]
        mismatched_label[1]["target_label"] = "false"
        with self.assertRaisesRegex(ValueError, "paired by semantic_id and target_label"):
            paired_inner_validation_indices(
                mismatched_label,
                id_template="claim_plain",
                development_shift_template="fact_check",
                validation_fold=0,
                target="target_label",
            )

    def test_aggregated_mixed_tie_break_is_deterministic(self):
        left = self.candidate(
            0,
            {"classifier": "ridge", "alpha": 1.0},
            0.8,
            0.6,
        )
        right = self.candidate(
            99,
            {"classifier": "ridge", "alpha": 1.0},
            0.6,
            0.8,
        )
        self.assertIs(select_aggregated_candidate([right, left], "mixed_selected"), left)

        def tied(layer, config):
            return self.candidate(layer, config, 0.7, 0.7)

        logistic = tied(99, {"classifier": "logistic", "C": 99.0})
        weak_ridge = tied(99, {"classifier": "ridge", "alpha": 0.5})
        low_layer = tied(0, {"classifier": "ridge", "alpha": 1.0, "variant": "z"})
        config_a = tied(1, {"classifier": "ridge", "alpha": 1.0, "variant": "a"})
        config_b = tied(1, {"classifier": "ridge", "alpha": 1.0, "variant": "b"})
        rows = [config_b, low_layer, logistic, config_a, weak_ridge]
        self.assertIs(select_aggregated_candidate(rows, "mixed_selected"), config_b)
        self.assertIs(select_aggregated_candidate(list(reversed(rows)), "mixed_selected"), config_b)

    def test_true_inner_cv_has_no_outer_test_selection_leakage(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            config_path = self.build_fixture(root)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["nested_selection_protocol"] = TRUE_INNER_4FOLD_SELECTION_PROTOCOL
            config_path.write_text(json.dumps(config), encoding="utf-8")
            result, predictions = build_fever_nested_selection(
                config_path=config_path,
                base_dir=root,
            )

        self.assertEqual(result["pipeline_protocol"], TRUE_INNER_4FOLD_PIPELINE_PROTOCOL)
        self.assertEqual(result["nested_selection_protocol"]["name"], "true_inner_4fold_cv")
        self.assertFalse(result["selection_definition"]["outer_test_metrics_used_for_selection"])
        self.assertFalse(any(row["run_id"] == "current_split" for row in predictions))
        nested = [row for row in predictions if row["run_id"] == "nested"]
        self.assertEqual(len(nested), 20 * 3 * 2)
        selections = result["models"][0]["selections"]
        self.assertEqual(
            {row["layer"] for row in selections if row["selection_protocol"] == "id_selected"},
            {1},
        )
        self.assertEqual(
            {
                row["layer"]
                for row in selections
                if row["selection_protocol"] == "mixed_selected"
            },
            {0},
        )

        for summary in result["models"][0]["candidate_summaries"]:
            outer_test_fold = summary["outer_test_fold"]
            development_folds = set(range(5)) - {outer_test_fold}
            self.assertEqual(set(summary["inner_validation_folds"]), development_folds)
            for validation, train_folds in summary[
                "inner_train_folds_by_validation_fold"
            ].items():
                self.assertEqual(
                    set(train_folds),
                    development_folds - {int(validation)},
                )
                self.assertNotIn(outer_test_fold, train_folds)
            for candidate in summary["candidates"]:
                self.assertEqual(
                    {row["inner_validation_fold"] for row in candidate["inner_fold_metrics"]},
                    development_folds,
                )

    def test_nested_selection_is_outer_fold_complete_and_paired(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            result, predictions = build_fever_nested_selection(
                config_path=self.build_fixture(root),
                base_dir=root,
            )

        nested = [row for row in predictions if row["run_id"] == "nested"]
        nested_fixed = [row for row in predictions if row["run_id"] == "nested_fixed"]
        current = [row for row in predictions if row["run_id"] == "current_split"]
        self.assertEqual(len(nested), 20 * 3 * 2)
        self.assertEqual(len(nested_fixed), 20 * 3)
        self.assertEqual({row["selection_protocol"] for row in nested_fixed}, {"fixed_baseline"})
        self.assertEqual(len(current), 4 * 3 * 2)
        for semantic_id in {row["semantic_id"] for row in nested}:
            rows = [row for row in nested if row["semantic_id"] == semantic_id]
            self.assertEqual(len(rows), 3 * 2)

        selections = result["models"][0]["selections"]
        nested_id = [
            row
            for row in selections
            if row["run_id"] == "nested" and row["selection_protocol"] == "id_selected"
        ]
        nested_mixed = [
            row
            for row in selections
            if row["run_id"] == "nested" and row["selection_protocol"] == "mixed_selected"
        ]
        self.assertEqual({row["layer"] for row in nested_id}, {1})
        self.assertEqual({row["layer"] for row in nested_mixed}, {0})
        self.assertTrue(all(row["outer_test_fold"] not in row["refit_folds"] for row in selections))

        fact_check = next(
            row
            for row in result["paired_comparisons"]
            if row["run_id"] == "nested" and row["eval_template"] == "fact_check"
        )
        self.assertEqual(fact_check["id_accuracy"], 0.0)
        self.assertEqual(fact_check["mixed_accuracy"], 1.0)
        self.assertEqual(fact_check["mixed_minus_id"], 1.0)

    def test_default_and_explicit_legacy_protocol_are_backwards_compatible(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            config_path = self.build_fixture(root)
            default_result, default_predictions = build_fever_nested_selection(
                config_path=config_path,
                base_dir=root,
            )
            explicit_result, explicit_predictions = build_fever_nested_selection(
                config_path=config_path,
                base_dir=root,
                nested_selection_protocol=LEGACY_NESTED_SELECTION_PROTOCOL,
            )
        self.assertEqual(default_result["pipeline_protocol"], NESTED_PIPELINE_PROTOCOL)
        self.assertEqual(
            default_result["pipeline_fingerprint"],
            explicit_result["pipeline_fingerprint"],
        )
        self.assertEqual(default_result["models"], explicit_result["models"])
        self.assertEqual(default_predictions, explicit_predictions)

    def test_chunked_bootstrap_is_deterministic_and_report_writes(self):
        values = np.asarray([-1.0, 0.0, 1.0, 1.0])
        left = bootstrap_mean_ci_chunked(values, samples=500, seed=7, batch_size=17)
        right = bootstrap_mean_ci_chunked(values, samples=500, seed=7, batch_size=17)
        self.assertEqual(left, right)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            result, _ = build_fever_nested_selection(
                config_path=self.build_fixture(root),
                base_dir=root,
            )
            report_path = root / "report.md"
            write_markdown_report(result, report_path)
            report = report_path.read_text(encoding="utf-8")
        self.assertIn("Nested Selection Frequencies", report)
        self.assertIn("outer-test metrics never participate", report.lower())

    def test_aggregate_ranking_metrics_are_foldwise_not_raw_score_pooled(self):
        predictions = []
        for fold, offset in [(0, 0.0), (1, 100.0)]:
            for item, (truth, score) in enumerate([("false", offset), ("truthful", offset + 1.0)]):
                predictions.append(
                    {
                        "model_id": "synthetic",
                        "run_id": "nested",
                        "selection_protocol": "id_selected",
                        "eval_template": "claim_plain",
                        "outer_test_fold": fold,
                        "semantic_id": f"{fold}-{item}",
                        "y_true": truth,
                        "y_pred": truth,
                        "score": score,
                    }
                )
        metrics = aggregate_metrics(predictions, positive_label="truthful")[0]
        self.assertEqual(metrics["auroc"], 1.0)
        self.assertEqual(metrics["auprc"], 1.0)
        self.assertEqual(
            metrics["discriminative_metric_aggregation"],
            "outer_fold_size_weighted_mean",
        )
        self.assertEqual(len(metrics["fold_discriminative_metrics"]), 2)
        self.assertNotIn("prior_shift_tv_from_train", metrics)
        self.assertEqual(metrics["prediction_label_tv"], 0.0)

    def test_checkpoints_resume_and_reject_changed_protocol(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            config_path = self.build_fixture(root)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["nested_selection_protocol"] = TRUE_INNER_4FOLD_SELECTION_PROTOCOL
            config_path.write_text(json.dumps(config), encoding="utf-8")
            checkpoint_dir = root / "checkpoints"
            first, first_predictions = build_fever_nested_selection(
                config_path=config_path,
                base_dir=root,
                checkpoint_dir=checkpoint_dir,
            )
            second, second_predictions = build_fever_nested_selection(
                config_path=config_path,
                base_dir=root,
                checkpoint_dir=checkpoint_dir,
            )
            self.assertEqual(first["paired_comparisons"], second["paired_comparisons"])
            self.assertEqual(first_predictions, second_predictions)
            self.assertEqual(len(list(checkpoint_dir.glob("*.json"))), 5)

            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                build_fever_nested_selection(
                    config_path=config_path,
                    base_dir=root,
                    checkpoint_dir=checkpoint_dir,
                    nested_selection_protocol=LEGACY_NESTED_SELECTION_PROTOCOL,
                )

            changed = json.loads(config_path.read_text(encoding="utf-8"))
            changed["seed"] = 99
            config_path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                build_fever_nested_selection(
                    config_path=config_path,
                    base_dir=root,
                    checkpoint_dir=checkpoint_dir,
                )


if __name__ == "__main__":
    unittest.main()
