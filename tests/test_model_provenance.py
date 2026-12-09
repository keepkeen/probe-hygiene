import json
import tempfile
import unittest
from pathlib import Path

from probe_hygiene.model_provenance import audit_models, sha256_file, write_report


class ModelProvenanceTests(unittest.TestCase):
    def build_fixture(self, root: Path) -> Path:
        model = root / "model"
        model.mkdir()
        metadata = {
            "config.json": {
                "architectures": ["ToyForCausalLM"],
                "model_type": "toy",
                "torch_dtype": "bfloat16",
                "transformers_version": "1.2.3",
            },
            "generation_config.json": {},
            "tokenizer_config.json": {
                "tokenizer_class": "ToyTokenizer",
                "chat_template": "{{ messages }}",
            },
            "tokenizer.json": {},
            "special_tokens_map.json": {},
            "model.safetensors.index.json": {
                "weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}
            },
        }
        for name, payload in metadata.items():
            (model / name).write_text(json.dumps(payload), encoding="utf-8")
        (model / "model-1.safetensors").write_bytes(b"one")
        (model / "model-2.safetensors").write_bytes(b"two")
        config = root / "config.json"
        config.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "model_id": "toy",
                            "hf_repo_id": "org/toy",
                            "local_snapshot_revision": "abc",
                            "path": str(model),
                            "expected_architecture": "ToyForCausalLM",
                            "expected_model_type": "toy",
                            "expected_torch_dtype": "bfloat16",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return config

    def test_exact_provenance_hashes_all_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.build_fixture(root)
            result = audit_models(config_path=config, require_weight_hashes=True)
            model = result["models"][0]
            self.assertTrue(result["exact_weight_content_identity"])
            self.assertEqual(model["weight_shard_count"], 2)
            self.assertEqual(model["total_weight_bytes"], 6)
            self.assertTrue(all(len(row["sha256"]) == 64 for row in model["weight_shards"]))
            self.assertEqual(
                model["weight_shards"][0]["sha256"],
                sha256_file(root / "model" / "model-1.safetensors"),
            )
            report = root / "report.md"
            write_report(result, report)
            self.assertIn("org/toy", report.read_text())

    def test_architecture_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.build_fixture(root)
            payload = json.loads(config.read_text())
            payload["models"][0]["expected_architecture"] = "WrongModel"
            config.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "architecture mismatch"):
                audit_models(config_path=config, require_weight_hashes=False)

    def test_optional_metadata_files_may_be_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.build_fixture(root)
            model_root = root / "model"
            (model_root / "generation_config.json").unlink()
            (model_root / "special_tokens_map.json").unlink()

            result = audit_models(config_path=config, require_weight_hashes=False)
            model = result["models"][0]
            self.assertEqual(
                model["missing_optional_metadata_files"],
                ["generation_config.json", "special_tokens_map.json"],
            )


if __name__ == "__main__":
    unittest.main()
