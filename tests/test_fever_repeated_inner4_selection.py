import unittest

from probe_hygiene.fever_repeated_inner4_selection import (
    SEEDS,
    endpoint_summaries,
    render_markdown,
    selector_assignment_matrix,
)


def result(delta: float) -> dict:
    return {
        "paired_comparisons": [
            {
                "run_id": "nested",
                "model_id": "model",
                "eval_template": "verification_question",
                "mixed_minus_id": delta,
            }
        ]
    }


class FeverRepeatedInner4SelectionTests(unittest.TestCase):
    def test_endpoint_summary_and_selector_matrix_preserve_assignments(self):
        inner_rows = [
            {
                "assignment_seed": seed,
                "model_id": "model",
                "eval_template": "verification_question",
                "mixed_minus_id": value,
            }
            for seed, value in zip(SEEDS, (-0.02, 0.0, 0.01, 0.02, -0.01))
        ]
        summary = endpoint_summaries(inner_rows)[0]
        self.assertEqual(summary["negative_count"], 2)
        self.assertEqual(summary["positive_count"], 2)
        self.assertEqual(summary["zero_count"], 1)
        historical_repeated = {
            "mixed_minus_id_summaries": [
                {
                    "model_id": "model",
                    "eval_template": "verification_question",
                    "mixed_minus_id_by_repeat": [
                        {"assignment_seed": seed, "value": 0.001 * index}
                        for index, seed in enumerate(SEEDS)
                    ],
                }
            ]
        }
        matrix = selector_assignment_matrix(
            historical_canonical=result(-0.0174),
            inner4_canonical=result(0.0156),
            historical_repeated=historical_repeated,
            inner4_repeated=inner_rows,
        )
        self.assertEqual(len(matrix), 6)
        self.assertEqual(matrix[0]["assignment"], "canonical")
        self.assertAlmostEqual(matrix[0]["inner4_minus_single_inner"], 0.033)
        self.assertEqual([row["assignment"] for row in matrix[1:]], list(SEEDS))

        report = render_markdown(
            {
                "protocol": "test",
                "status": "post-audit",
                "repeat_seeds": list(SEEDS),
                "mixed_minus_id_summaries": [summary],
                "selector_assignment_matrix": matrix,
            }
        )
        self.assertIn("Selector x Assignment Matrix", report)
        self.assertIn("+1.56", report)


if __name__ == "__main__":
    unittest.main()
