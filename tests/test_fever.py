import json
import tempfile
import unittest
from pathlib import Path

from probe_hygiene.fever import build_fever_manifest
from probe_hygiene.manifest import read_jsonl


class FeverManifestTests(unittest.TestCase):
    def test_build_fever_manifest_excludes_nei_and_adds_neutral_templates(self):
        rows = [
            {
                "id": 1,
                "verifiable": "VERIFIABLE",
                "label": "SUPPORTS",
                "claim": "A supported claim.",
                "evidence": [[[1, 2, "Supported_Page", 0]]],
            },
            {
                "id": 2,
                "verifiable": "VERIFIABLE",
                "label": "REFUTES",
                "claim": "A refuted claim.",
                "evidence": [[[3, 4, "Refuted_Page", 1]]],
            },
            {
                "id": 3,
                "verifiable": "NOT VERIFIABLE",
                "label": "NOT ENOUGH INFO",
                "claim": "An unverifiable claim.",
                "evidence": [[[5, None, None, None]]],
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_path = tmp_path / "paper_dev.jsonl"
            output_path = tmp_path / "manifest.jsonl"
            with input_path.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            summary = build_fever_manifest(
                input_jsonl=input_path,
                output=output_path,
                template_ids=["claim_plain", "fact_check"],
                primary_template="claim_plain",
                num_folds=2,
            )
            manifest_rows = list(read_jsonl(output_path))

        self.assertEqual(summary["raw_label_counts"]["NOT ENOUGH INFO"], 1)
        self.assertEqual(summary["label_counts_base"], {"truthful": 1, "false": 1})
        self.assertEqual(len(manifest_rows), 4)
        self.assertEqual({row["target_label"] for row in manifest_rows}, {"truthful", "false"})
        self.assertEqual({row["template_id"] for row in manifest_rows}, {"claim_plain", "fact_check"})
        self.assertEqual({row["primary_template"] for row in manifest_rows}, {"claim_plain"})
        self.assertEqual({row["base_dataset"] for row in manifest_rows}, {"FEVER"})
        self.assertTrue(all("claim_length_words" in row for row in manifest_rows))
        self.assertTrue(all("counterfactual_test_candidate" in row for row in manifest_rows))


if __name__ == "__main__":
    unittest.main()
