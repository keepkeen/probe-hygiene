import gzip
import json
import tempfile
import unittest
from pathlib import Path

from scripts.compact_prediction_jsonl import compact


class CompactPredictionJsonlTest(unittest.TestCase):
    def test_compacts_and_hashes_gzip_output(self) -> None:
        rows = [
            {"semantic_id": "a", "score": 0.5, "correct": True, "private": "/tmp/x"},
            {"semantic_id": "b", "score": -0.2, "correct": False, "private": "/tmp/y"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.jsonl"
            output = root / "output.jsonl.gz"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

            summary = compact(str(source), str(output), ("semantic_id", "score", "correct"))

            with gzip.open(output, "rt", encoding="utf-8") as handle:
                compact_rows = [json.loads(line) for line in handle]
            self.assertEqual(summary["rows"], 2)
            self.assertEqual(
                compact_rows,
                [
                    {"correct": True, "score": 0.5, "semantic_id": "a"},
                    {"correct": False, "score": -0.2, "semantic_id": "b"},
                ],
            )
            self.assertNotIn("private", compact_rows[0])


if __name__ == "__main__":
    unittest.main()
