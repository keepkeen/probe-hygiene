"""Record exact local Hugging Face checkpoint provenance without loading a model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from probe_hygiene.validated_config_audit import write_json

REQUIRED_SMALL_FILES = (
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "model.safetensors.index.json",
)

OPTIONAL_SMALL_FILES = (
    "generation_config.json",
    "special_tokens_map.json",
)


def sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def audit_model(
    spec: Mapping[str, Any],
    *,
    require_weight_hashes: bool,
) -> Dict[str, Any]:
    root = Path(str(spec["path"]))
    if not root.is_dir():
        raise ValueError(f"Model path is not a directory: {root}")
    config = read_json(root / "config.json")
    tokenizer_config = read_json(root / "tokenizer_config.json")
    index = read_json(root / "model.safetensors.index.json")
    expected_architecture = str(spec["expected_architecture"])
    architectures = [str(item) for item in config.get("architectures", [])]
    if expected_architecture not in architectures:
        raise ValueError(
            f"{spec['model_id']} architecture mismatch: "
            f"expected {expected_architecture}, observed {architectures}"
        )
    for key in ["model_type", "torch_dtype"]:
        expected = str(spec[f"expected_{key}"])
        if str(config.get(key)) != expected:
            raise ValueError(
                f"{spec['model_id']} {key} mismatch: expected {expected}, "
                f"observed {config.get(key)}"
            )
    chat_template = str(tokenizer_config.get("chat_template", ""))
    if not chat_template:
        raise ValueError(f"{spec['model_id']} has no bundled chat template")

    small_files: List[Dict[str, Any]] = []
    for name in REQUIRED_SMALL_FILES:
        path = root / name
        if not path.is_file():
            raise ValueError(f"Missing checkpoint metadata file: {path}")
        small_files.append(
            {
                "name": name,
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        )
    missing_optional_files: List[str] = []
    for name in OPTIONAL_SMALL_FILES:
        path = root / name
        if not path.is_file():
            missing_optional_files.append(name)
            continue
        small_files.append(
            {
                "name": name,
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        )

    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{spec['model_id']} has an empty safetensors weight map")
    shard_names = sorted({str(name) for name in weight_map.values()})
    shards: List[Dict[str, Any]] = []
    for name in shard_names:
        path = root / name
        if not path.is_file():
            raise ValueError(f"Missing weight shard: {path}")
        row = {
            "name": name,
            "bytes": int(path.stat().st_size),
        }
        if require_weight_hashes:
            row["sha256"] = sha256_file(path)
        shards.append(row)
    if require_weight_hashes and any(len(str(row.get("sha256", ""))) != 64 for row in shards):
        raise ValueError(f"Incomplete weight hashes for {spec['model_id']}")

    return {
        "model_id": str(spec["model_id"]),
        "hf_repo_id": str(spec["hf_repo_id"]),
        "local_snapshot_revision": str(spec["local_snapshot_revision"]),
        "local_path": str(root),
        "architectures": architectures,
        "model_type": str(config["model_type"]),
        "declared_torch_dtype": str(config["torch_dtype"]),
        "transformers_version_in_config": str(config.get("transformers_version", "")),
        "tokenizer_class": str(tokenizer_config.get("tokenizer_class", "")),
        "chat_template_sha256": hashlib.sha256(chat_template.encode("utf-8")).hexdigest(),
        "quantization_config_present": "quantization_config" in config,
        "metadata_files": small_files,
        "missing_optional_metadata_files": missing_optional_files,
        "weight_shards": shards,
        "weight_shard_count": len(shards),
        "total_weight_bytes": int(sum(int(row["bytes"]) for row in shards)),
        "all_weight_shards_hashed": bool(require_weight_hashes),
    }


def audit_models(
    *,
    config_path: Path,
    require_weight_hashes: bool,
) -> Dict[str, Any]:
    config = read_json(config_path)
    models = [
        audit_model(spec, require_weight_hashes=require_weight_hashes) for spec in config["models"]
    ]
    return {
        "protocol": "local_hf_checkpoint_provenance_v1",
        "config": str(config_path),
        "exact_weight_content_identity": bool(require_weight_hashes),
        "models": models,
    }


def write_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 38 Model Provenance",
        "",
        "The local snapshots do not retain a recoverable Hugging Face commit revision.",
        "The artifact therefore records the declared repository plus exact hashes of every",
        "metadata file and safetensors shard; this identifies the evaluated bytes directly.",
        "",
        "| model | repository | architecture | dtype | shards | total GiB | chat hash |",
        "| --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    for model in result["models"]:
        lines.append(
            f"| {model['model_id']} | `{model['hf_repo_id']}` | "
            f"{','.join(model['architectures'])} | {model['declared_torch_dtype']} | "
            f"{model['weight_shard_count']} | "
            f"{model['total_weight_bytes'] / (1024**3):.2f} | "
            f"`{model['chat_template_sha256']}` |"
        )
    lines.extend(["", "## Weight Shards", ""])
    for model in result["models"]:
        lines.append(f"### {model['model_id']}")
        lines.append("")
        for shard in model["weight_shards"]:
            lines.append(
                f"- `{shard['name']}`: {shard['bytes']} bytes, "
                f"SHA-256 `{shard.get('sha256', 'not computed')}`"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--require-weight-hashes", action="store_true")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = audit_models(
        config_path=Path(args.config),
        require_weight_hashes=args.require_weight_hashes,
    )
    write_json(result, Path(args.output_json))
    write_report(result, Path(args.report_md))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
