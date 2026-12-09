import json
import tempfile
import unittest
from pathlib import Path

from probe_hygiene.fever_factorial import (
    COMMON_PREFIX,
    COMMON_SUFFIX,
    TEMPLATE_SPECS,
    build_factorial_manifest,
    build_factorial_rows,
    write_template_report,
)


class FeverFactorialTests(unittest.TestCase):
    def source_rows(self):
        rows = []
        for item, label in [("a", "truthful"), ("b", "false")]:
            for template in ["claim_plain", "fact_check", "verification_question"]:
                rows.append(
                    {
                        "semantic_id": f"fever:{item}",
                        "example_id": f"fever:{item}::{template}",
                        "semantic_fold": 0 if item == "a" else 1,
                        "template_id": template,
                        "claim": f"Claim {item} is factual.",
                        "prompt": "old",
                        "target_label": label,
                    }
                )
        return rows

    def test_factorial_has_frozen_roles_and_exact_claim_spans(self):
        rows, summary = build_factorial_rows(self.source_rows())
        self.assertEqual(len(TEMPLATE_SPECS), 13)
        self.assertEqual(len(rows), 26)
        self.assertEqual(summary["selection_boundary"]["train_id"], ["original_claim_plain"])
        self.assertEqual(len(summary["selection_boundary"]["shift_validation"]), 3)
        self.assertEqual(len(summary["selection_boundary"]["test_only"]), 9)
        self.assertTrue(summary["claim_span_validation"]["all_spans_exact"])
        self.assertEqual(summary["claim_span_validation"]["rows_with_nonunique_claim_text"], 0)
        self.assertEqual(len({row["example_id"] for row in rows}), len(rows))
        for row in rows:
            self.assertEqual(
                row["prompt"][row["claim_char_start"] : row["claim_char_end"]],
                row["claim"],
            )

    def test_matched_template_families_preserve_the_declared_side(self):
        rows, _ = build_factorial_rows(self.source_rows())
        one_semantic = [row for row in rows if row["semantic_id"] == "fever:a"]
        prefix_varying = [
            row for row in one_semantic if row["template_family"] == "prefix_varying_suffix_matched"
        ]
        self.assertTrue(all(row["prompt"].endswith(COMMON_SUFFIX) for row in prefix_varying))
        suffix_varying = [
            row for row in one_semantic if row["template_family"] == "suffix_varying_prefix_matched"
        ]
        self.assertTrue(all(row["prompt"].startswith(COMMON_PREFIX) for row in suffix_varying))
        claim_ends = {row["prompt"][: row["claim_char_end"]] for row in suffix_varying}
        self.assertEqual(len(claim_ends), 1)

    def test_manifest_and_report_write(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source.jsonl"
            with source.open("w", encoding="utf-8") as handle:
                for row in self.source_rows():
                    handle.write(json.dumps(row) + "\n")
            output = root / "factorial.jsonl"
            summary = build_factorial_manifest(source, output)
            report = root / "factorial.md"
            write_template_report(summary, report)
            with output.open(encoding="utf-8") as handle:
                self.assertEqual(sum(1 for _ in handle), 26)
            self.assertIn("claim-only FEVER", report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
