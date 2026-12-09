import unittest

from scripts.recompute_headline_metrics import (
    classification_metrics,
    fold_weighted_ranking_metrics,
)


class RecomputeHeadlineMetricsTest(unittest.TestCase):
    def test_accuracy_and_balanced_accuracy(self) -> None:
        rows = [
            {"y_true": "false", "y_pred": "false"},
            {"y_true": "false", "y_pred": "true"},
            {"y_true": "true", "y_pred": "true"},
            {"y_true": "true", "y_pred": "true"},
        ]
        metrics = classification_metrics(rows)
        self.assertEqual(metrics["n"], 4)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.75)

    def test_ranking_metrics_are_computed_within_fold(self) -> None:
        rows = [
            {
                "outer_test_fold": 0,
                "y_true": "false",
                "y_pred": "false",
                "score": -1.0,
            },
            {
                "outer_test_fold": 0,
                "y_true": "truthful",
                "y_pred": "truthful",
                "score": 1.0,
            },
            {
                "outer_test_fold": 1,
                "y_true": "false",
                "y_pred": "truthful",
                "score": 100.0,
            },
            {
                "outer_test_fold": 1,
                "y_true": "truthful",
                "y_pred": "truthful",
                "score": 101.0,
            },
        ]
        metrics = fold_weighted_ranking_metrics(rows, positive_label="truthful")
        self.assertEqual(metrics["auroc"], 1.0)
        self.assertEqual(metrics["positive_pred_rate"], 0.75)


if __name__ == "__main__":
    unittest.main()
