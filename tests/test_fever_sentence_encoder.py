import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from probe_hygiene.fever_sentence_encoder import (
    nested_sentence_embedding_audit,
    primary_rows,
    write_audit_report,
)


class FeverSentenceEncoderTests(unittest.TestCase):
    def test_primary_rows_require_unique_semantic_ids(self):
        rows = [
            {"semantic_id": "a", "template_id": "claim_plain"},
            {"semantic_id": "a", "template_id": "fact_check"},
        ]
        self.assertEqual(len(primary_rows(rows, "claim_plain")), 1)
        with self.assertRaisesRegex(ValueError, "unique"):
            primary_rows([rows[0], rows[0]], "claim_plain")

    def test_nested_embedding_audit_runs_all_outer_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = []
            fold_rows = []
            vectors = []
            for fold in range(5):
                for label_index, label in enumerate(["false", "truthful"]):
                    for repeat in range(3):
                        semantic_id = f"f{fold}-{label}-{repeat}"
                        metadata.append(
                            {
                                "semantic_id": semantic_id,
                                "target_label": label,
                                "template_id": "claim_plain",
                            }
                        )
                        fold_rows.append(
                            {
                                "semantic_id": semantic_id,
                                "target_label": label,
                                "template_id": "claim_plain",
                                "semantic_fold": fold,
                            }
                        )
                        sign = -1.0 if label_index == 0 else 1.0
                        vectors.append([sign, float(repeat) / 10.0])
            embeddings_path = root / "embeddings.npy"
            np.save(embeddings_path, np.asarray(vectors, dtype=np.float16))
            metadata_path = root / "metadata.jsonl"
            fold_path = root / "folds.jsonl"
            metadata_path.write_text(
                "".join(json.dumps(row) + "\n" for row in metadata),
                encoding="utf-8",
            )
            fold_path.write_text(
                "".join(json.dumps(row) + "\n" for row in fold_rows),
                encoding="utf-8",
            )
            result, predictions = nested_sentence_embedding_audit(
                embeddings_path=embeddings_path,
                metadata_path=metadata_path,
                fold_manifest=fold_path,
                primary_template="claim_plain",
                c_values=[0.1, 1.0],
                seed=1,
                positive_label="truthful",
                bootstrap_samples=20,
            )
            self.assertEqual(len(result["selections"]), 5)
            self.assertEqual(len(predictions), 30)
            self.assertEqual(result["metrics"]["accuracy"], 1.0)
            self.assertEqual({row["outer_test_fold"] for row in predictions}, set(range(5)))
            report_path = root / "report.md"
            write_audit_report(result, report_path)
            self.assertIn("Predicted positive rate: 0.500", report_path.read_text())


if __name__ == "__main__":
    unittest.main()
