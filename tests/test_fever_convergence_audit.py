import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from probe_hygiene.fever_convergence_audit import (
    acceptance_gate_passes,
    fit_with_warnings,
    load_replay_activations,
    prediction_reproduction_summary,
    robust_classifier,
)


class WarningEstimator:
    def fit(self, x_train, y_train):
        del x_train, y_train
        warnings.warn("not converged", ConvergenceWarning, stacklevel=2)
        return self


class FeverConvergenceAuditTests(unittest.TestCase):
    def test_warning_capture_is_explicit(self):
        records = fit_with_warnings(
            WarningEstimator(),
            np.asarray([[0.0], [1.0]]),
            np.asarray(["false", "truthful"]),
        )
        self.assertEqual(records[0]["category"], "ConvergenceWarning")

    def test_robust_refits_cover_primary_classifiers(self):
        x_train = np.asarray([[-2.0], [-1.0], [1.0], [2.0]])
        y_train = np.asarray(["false", "false", "truthful", "truthful"])
        for config in [
            {"classifier": "ridge", "alpha": 1.0},
            {"classifier": "logistic", "C": 1.0},
            {"classifier": "linearsvc", "C": 1.0},
        ]:
            model = robust_classifier(config, seed=1)
            self.assertEqual(fit_with_warnings(model, x_train, y_train), [])
            self.assertEqual(model.predict(x_train).tolist(), y_train.tolist())

    def test_acceptance_gate_requires_every_stability_check(self):
        passing = {
            "acceptance_gate": {
                "canonical_reproduced": True,
                "robust_refits_warning_free": True,
                "robust_sensitivity_stable": True,
            }
        }
        self.assertTrue(acceptance_gate_passes(passing))
        failing = {"acceptance_gate": {**passing["acceptance_gate"]}}
        failing["acceptance_gate"]["robust_sensitivity_stable"] = False
        self.assertFalse(acceptance_gate_passes(failing))

    def test_prediction_reproduction_reports_sparse_mismatches(self):
        summary = prediction_reproduction_summary(
            predicted=np.asarray(["false", "true", "false"]),
            canonical=np.asarray(["false", "false", "true"]),
            semantic_ids=["a", "b", "c"],
            sample_limit=1,
        )
        self.assertFalse(summary["canonical_reproduced"])
        self.assertEqual(summary["canonical_mismatch_count"], 2)
        self.assertAlmostEqual(summary["canonical_mismatch_rate"], 2 / 3)
        self.assertEqual(summary["canonical_mismatch_semantic_ids"], ["b"])
        self.assertTrue(summary["canonical_mismatch_sample_truncated"])

    def test_replay_casts_stored_activations_to_production_float32(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "activations.npz"
            np.savez(
                path,
                activations=np.asarray([[[1.0, 2.0]]], dtype=np.float16),
                layers=np.asarray([14]),
            )
            activations, layers = load_replay_activations(path)
        self.assertEqual(activations.dtype, np.float32)
        self.assertEqual(layers, [14])


if __name__ == "__main__":
    unittest.main()
