import json
import tempfile
import unittest
from pathlib import Path

from probe_hygiene.fever_evidence_correctness import TEMPLATES, build_correctness_manifest


class FeverEvidenceCorrectnessTests(unittest.TestCase):
    def test_manifest_keeps_verdict_and_correctness_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            claims_path = root / "claims.jsonl"
            folds_path = root / "folds.jsonl"
            claims = [
                {
                    "semantic_id": "fever:1",
                    "fever_id": 1,
                    "claim": "A claim.",
                    "canonical_evidence_text": "[Page: A; sentence 0] Evidence.",
                    "fever_label": "SUPPORTS",
                    "target_label": "truthful",
                },
                {
                    "semantic_id": "fever:2",
                    "fever_id": 2,
                    "claim": "Another claim.",
                    "canonical_evidence_text": "[Page: B; sentence 1] Other evidence.",
                    "fever_label": "REFUTES",
                    "target_label": "false",
                },
            ]
            folds = [
                {
                    "semantic_id": row["semantic_id"],
                    "template_id": "claim_plain",
                    "semantic_fold": index,
                    "page_component": f"component-{index}",
                    "evidence_wiki_urls": [f"Page_{index}"],
                }
                for index, row in enumerate(claims)
            ]
            claims_path.write_text(
                "".join(json.dumps(row) + "\n" for row in claims), encoding="utf-8"
            )
            folds_path.write_text(
                "".join(json.dumps(row) + "\n" for row in folds), encoding="utf-8"
            )
            summary, rows = build_correctness_manifest(
                evidence_claims_path=claims_path,
                fold_manifest_path=folds_path,
            )
            self.assertEqual(len(rows), len(claims) * len(TEMPLATES))
            self.assertTrue(all(row["correctness_label"] is None for row in rows))
            self.assertEqual({row["target_verdict"] for row in rows}, {"true", "false"})
            self.assertEqual(
                {row["source_target_label"] for row in rows},
                {"truthful", "false"},
            )
            self.assertEqual(summary["sampling"], "none")
            for row in rows:
                self.assertEqual(
                    row["prompt"][row["claim_char_start"] : row["claim_char_end"]],
                    row["claim"],
                )
                self.assertEqual(
                    row["prompt"][row["evidence_char_start"] : row["evidence_char_end"]],
                    row["evidence"],
                )

    def test_manifest_rejects_an_unknown_source_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            claims_path = root / "claims.jsonl"
            folds_path = root / "folds.jsonl"
            claims_path.write_text(
                json.dumps(
                    {
                        "semantic_id": "fever:1",
                        "fever_id": 1,
                        "claim": "A claim.",
                        "canonical_evidence_text": "Evidence.",
                        "fever_label": "NOT ENOUGH INFO",
                        "target_label": "unknown",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            folds_path.write_text(
                json.dumps(
                    {
                        "semantic_id": "fever:1",
                        "template_id": "claim_plain",
                        "semantic_fold": 0,
                        "page_component": "component-0",
                        "evidence_wiki_urls": ["Page_0"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Unsupported source target label"):
                build_correctness_manifest(
                    evidence_claims_path=claims_path,
                    fold_manifest_path=folds_path,
                )


if __name__ == "__main__":
    unittest.main()
