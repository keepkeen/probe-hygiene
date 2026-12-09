import json
import tempfile
import unittest
from pathlib import Path

from probe_hygiene.manifest import build_manifest, normalize_domain, preferred_templates


class ManifestTests(unittest.TestCase):
    def test_normalize_domain(self):
        self.assertEqual(normalize_domain(["Mathematics -> Algebra -> Other"]), "Algebra")
        self.assertEqual(normalize_domain("Mathematics -> Discrete Mathematics -> Graph Theory"), "Combinatorics")
        self.assertEqual(normalize_domain("Precalculus"), "Algebra")

    def test_preferred_templates_use_unique_labels(self):
        mapping = preferred_templates(
            ["Algebra", "Algebra", "Geometry", "Geometry"],
            ["template_a", "template_b"],
        )
        self.assertEqual(mapping, {"Algebra": "template_a", "Geometry": "template_b"})

    def test_build_manifest_generates_counterfactual_rows(self):
        rows = [
            {
                "dataset": "toy",
                "id": "a1",
                "question": "Find x if x plus one equals two.",
                "gold_answer": "ALGEBRA_SENTINEL_ANSWER",
                "source": "src_a",
                "domain": "Algebra",
                "subset": "easy",
            },
            {
                "dataset": "toy",
                "id": "g1",
                "question": "Find the area of a square with side length three.",
                "gold_answer": "GEOMETRY_SENTINEL_ANSWER",
                "source": "src_b",
                "domain": "Geometry",
                "subset": "easy",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            input_path = Path(tmp) / "input.jsonl"
            output_path = Path(tmp) / "manifest.jsonl"
            with input_path.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")

            summary = build_manifest(
                inputs=[input_path],
                output=output_path,
                min_per_label=1,
                template_ids=["bare_answer", "qa_colon"],
                num_folds=2,
            )

            manifest_rows = [
                json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(summary["num_base_examples"], 2)
        self.assertEqual(summary["num_manifest_rows"], 4)
        self.assertTrue(any(row["counterfactual_test_candidate"] for row in manifest_rows))
        self.assertTrue(all(row["answer"] not in row["prompt"] for row in manifest_rows))


if __name__ == "__main__":
    unittest.main()
