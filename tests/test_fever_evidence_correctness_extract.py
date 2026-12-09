import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from probe_hygiene.fever_evidence_correctness_extract import (
    open_outputs,
    parse_strict_verdict,
    prompt_output_features,
)


class FeverEvidenceCorrectnessExtractTests(unittest.TestCase):
    def test_strict_verdict_requires_an_unambiguous_leading_answer(self):
        self.assertEqual(parse_strict_verdict("true"), "true")
        self.assertEqual(
            parse_strict_verdict(" **False** because the evidence conflicts."), "false"
        )
        self.assertIsNone(parse_strict_verdict("The answer is true."))
        self.assertIsNone(parse_strict_verdict("true or false"))
        self.assertIsNone(parse_strict_verdict("I cannot determine this."))

    def test_resumable_outputs_validate_shapes_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {
                "activation_output": root / "activations.npy",
                "feature_output": root / "features.npy",
                "generated_ids_output": root / "generated.npy",
                "generated_lengths_output": root / "lengths.npy",
                "state_output": root / "state.json",
            }
            arrays = open_outputs(
                num_rows=3,
                num_layers=2,
                hidden_size=4,
                max_new_tokens=5,
                extraction_fingerprint="fingerprint",
                resume=False,
                **paths,
            )
            self.assertEqual(arrays[0].shape, (3, 2, 4))
            self.assertEqual(arrays[1].shape, (3, 5))
            self.assertEqual(arrays[2].shape, (3, 5))
            self.assertEqual(arrays[4], 0)

    @unittest.skipUnless(find_spec("torch"), "torch is required")
    def test_output_features_use_last_active_token_with_left_padding(self):
        import torch

        logits = torch.zeros((2, 4, 5), dtype=torch.float32)
        logits[0, 3, 3] = 4.0
        logits[1, 3, 3] = 3.0
        input_ids = torch.tensor([[0, 0, 1, 2], [0, 1, 2, 3]], dtype=torch.int64)
        attention_mask = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]], dtype=torch.int64)

        features, constrained_true, final_logits = prompt_output_features(
            logits=logits,
            input_ids=input_ids,
            attention_mask=attention_mask,
            positive_ids=[3],
            negative_ids=[4],
        )

        np.testing.assert_allclose(final_logits[:, 3].numpy(), [4.0, 3.0])
        self.assertEqual(constrained_true.tolist(), [True, True])
        self.assertTrue(torch.isfinite(features).all())

    @unittest.skipUnless(find_spec("torch"), "torch is required")
    def test_output_features_reject_empty_prompt(self):
        import torch

        with self.assertRaisesRegex(ValueError, "at least one non-padding token"):
            prompt_output_features(
                logits=torch.zeros((1, 2, 4)),
                input_ids=torch.zeros((1, 2), dtype=torch.int64),
                attention_mask=torch.zeros((1, 2), dtype=torch.int64),
                positive_ids=[1],
                negative_ids=[2],
            )


if __name__ == "__main__":
    unittest.main()
