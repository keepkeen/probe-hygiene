import unittest

import numpy as np

from probe_hygiene.fever_factorial_convergence_audit import (
    audit_factorial_selected_configuration,
)
from probe_hygiene.robustness_controls import build_classifier
from probe_hygiene.validated_config_audit import indices_for_template_folds


class FeverFactorialConvergenceAuditTests(unittest.TestCase):
    def test_selected_factorial_configuration_reproduces_and_is_stable(self):
        rows = []
        values = []
        for fold in [0, 1]:
            for template in ["id", "shift"]:
                for label, value in [("false", -2.0), ("truthful", 2.0)]:
                    semantic_id = f"{fold}-{label}"
                    rows.append(
                        {
                            "semantic_id": semantic_id,
                            "template_id": template,
                            "semantic_fold": fold,
                            "target_label": label,
                        }
                    )
                    values.append(value)
        activations = np.asarray(values, dtype=np.float32).reshape(-1, 1, 1, 1)
        selection = {
            "run_id": "nested_factorial",
            "selection_protocol": "id_selected",
            "outer_test_fold": 1,
            "refit_folds": [0],
            "representation": "mean_claim",
            "layer": 14,
            "config": {"classifier": "ridge", "alpha": 1.0},
        }
        train_indices = indices_for_template_folds(rows, template_id="id", folds=[0])
        model = build_classifier(selection["config"], seed=12)
        model.fit(activations[train_indices, 0, 0, :], np.asarray(["false", "truthful"]))
        canonical = {}
        for template in ["id", "shift"]:
            indices = indices_for_template_folds(rows, template_id=template, folds=[1])
            predictions = model.predict(activations[indices, 0, 0, :])
            for index, prediction in zip(indices, predictions):
                canonical[
                    (
                        "model",
                        "nested_factorial",
                        "id_selected",
                        1,
                        template,
                        rows[int(index)]["semantic_id"],
                    )
                ] = str(prediction)
        audit = audit_factorial_selected_configuration(
            model_id="model",
            selection=selection,
            activations=activations,
            representation_positions={"mean_claim": 0},
            layer_positions={14: 0},
            rows=rows,
            templates=["id", "shift"],
            train_template="id",
            target="target_label",
            seed=11,
            canonical=canonical,
        )
        self.assertTrue(audit["canonical_reproduced"])
        self.assertTrue(audit["robust_sensitivity_stable"])
        self.assertEqual(audit["robust_fit_warnings"], [])
        for template in audit["templates"]:
            self.assertEqual(template["canonical_mismatch_count"], 0)
            self.assertEqual(template["canonical_mismatch_semantic_ids"], [])


if __name__ == "__main__":
    unittest.main()
