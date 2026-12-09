import unittest

from probe_hygiene.fever_tokenization_audit import (
    build_tokenization_audit,
    parse_model_spec,
    summarize_tokenizations,
)


class FeverTokenizationAuditTests(unittest.TestCase):
    def test_summarizes_exact_template_tokenization(self):
        rows = [
            {"template_id": "a", "example_id": "a1"},
            {"template_id": "a", "example_id": "a2"},
            {"template_id": "b", "example_id": "b1"},
        ]
        summaries = summarize_tokenizations(
            rows,
            [[1, 2, 9], [1, 2, 3, 9], [4, 8]],
            token_for_id=lambda token_id: f"tok-{token_id}",
            max_length=3,
        )
        by_template = {row["template_id"]: row for row in summaries}
        self.assertEqual(by_template["a"]["n"], 2)
        self.assertEqual(by_template["a"]["over_max_length"], 1)
        self.assertEqual(by_template["a"]["unique_last_token_ids"], [9])
        self.assertEqual(by_template["b"]["unique_last_tokens"], ["tok-8"])

    def test_model_spec_requires_id_and_path(self):
        self.assertEqual(parse_model_spec("qwen=/models/qwen"), ("qwen", "/models/qwen"))
        with self.assertRaises(ValueError):
            parse_model_spec("/models/qwen")

    def test_build_accepts_a_versioned_protocol(self):
        from pathlib import Path
        from unittest.mock import patch

        rows = [{"template_id": "a", "example_id": "a1", "prompt": "Prompt"}]
        with patch(
            "probe_hygiene.fever_tokenization_audit.read_jsonl", return_value=rows
        ):
            with patch(
                "probe_hygiene.fever_tokenization_audit.audit_model_tokenization",
                return_value={"model_id": "mock"},
            ):
                result = build_tokenization_audit(
                    manifest=Path("manifest.jsonl"),
                    model_specs=["mock=/models/mock"],
                    prompt_field="prompt",
                    max_length=512,
                    batch_size=8,
                    protocol="phase39_evidence_correctness_tokenization_v1",
                )
        self.assertEqual(result["protocol"], "phase39_evidence_correctness_tokenization_v1")


if __name__ == "__main__":
    unittest.main()
