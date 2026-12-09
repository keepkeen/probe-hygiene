"""Strictly refresh provenance fields on a legacy Phase 38 nested result."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from probe_hygiene.activations import sha256_file
from probe_hygiene.fever_nested_selection import (
    NESTED_PIPELINE_PROTOCOL,
    NESTED_SELECTION_IMPLEMENTATION,
    canonical_json_sha256,
    classifier_configs,
    nested_pipeline_fingerprint,
    write_json,
)

REFRESH_PROTOCOL = "phase40_phase38_nested_provenance_refresh_v1"


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def refresh_nested_provenance(
    *,
    source_result_path: Path,
    config_path: Path,
    base_dir: Path,
) -> Dict[str, Any]:
    source = read_json(source_result_path)
    config = read_json(config_path)
    expected_grid = classifier_configs(
        ridge_alphas=[float(item) for item in config["ridge_alphas"]],
        logistic_cs=[float(item) for item in config["logistic_cs"]],
        linearsvc_cs=[float(item) for item in config["linearsvc_cs"]],
    )
    exact_fields = {
        "templates": [str(item) for item in config["templates"]],
        "folds": [int(item) for item in config["folds"]],
        "current_test_fold": int(config["current_test_fold"]),
        "target": str(config["target"]),
        "positive_label": str(config["positive_label"]),
        "seed": int(config["seed"]),
        "classifier_grid": expected_grid,
    }
    mismatches = [key for key, expected in exact_fields.items() if source.get(key) != expected]
    if mismatches:
        raise ValueError(f"Legacy result/config mismatch: {', '.join(mismatches)}")

    specs = {str(item["model_id"]): item for item in config["models"]}
    models = source.get("models")
    if not isinstance(models, list):
        raise ValueError("Legacy result models are missing")
    result_ids = [str(item.get("model_id", "")) for item in models]
    if len(result_ids) != len(set(result_ids)) or set(result_ids) != set(specs):
        raise ValueError("Legacy result/config model mismatch")

    refreshed = copy.deepcopy(source)
    metadata_hashes: Dict[str, str] = {}
    activation_hashes: Dict[str, str] = {}
    for model in refreshed["models"]:
        model_id = str(model["model_id"])
        spec = specs[model_id]
        expected_layers = [int(item) for item in spec["layers"]]
        if [int(item) for item in model.get("layers", [])] != expected_layers:
            raise ValueError(f"{model_id} layer mismatch")
        if model.get("fixed_baseline") != spec.get("fixed_baseline"):
            raise ValueError(f"{model_id} fixed baseline mismatch")
        activation_path = resolve_path(base_dir, str(spec["activations"]))
        metadata_path = resolve_path(base_dir, str(spec["metadata"]))
        activation_hash = sha256_file(activation_path)
        metadata_hash = sha256_file(metadata_path)
        expected_activation = spec.get("activations_sha256")
        expected_metadata = spec.get("metadata_sha256")
        if expected_activation is not None and str(expected_activation) != activation_hash:
            raise ValueError(f"{model_id} activation SHA-256 mismatch")
        if expected_metadata is not None and str(expected_metadata) != metadata_hash:
            raise ValueError(f"{model_id} metadata SHA-256 mismatch")
        legacy_metadata = model.get("metadata_sha256")
        if legacy_metadata is not None and str(legacy_metadata) != metadata_hash:
            raise ValueError(f"{model_id} legacy metadata SHA-256 mismatch")
        if str(model.get("activations")) != str(spec["activations"]):
            raise ValueError(f"{model_id} activation path mismatch")
        if str(model.get("metadata")) != str(spec["metadata"]):
            raise ValueError(f"{model_id} metadata path mismatch")
        model["activations_sha256"] = activation_hash
        model["metadata_sha256"] = metadata_hash
        activation_hashes[model_id] = activation_hash
        metadata_hashes[model_id] = metadata_hash

    refreshed.update(
        {
            "pipeline_protocol": NESTED_PIPELINE_PROTOCOL,
            "selection_implementation": NESTED_SELECTION_IMPLEMENTATION,
            "config": str(config_path),
            "config_sha256": canonical_json_sha256(config),
            "metadata_sha256_by_model": metadata_hashes,
            "activation_sha256_by_model": activation_hashes,
        }
    )
    refreshed["pipeline_fingerprint"] = nested_pipeline_fingerprint(
        config=config,
        metadata_sha256_by_model=metadata_hashes,
        activation_sha256_by_model=activation_hashes,
    )
    refreshed["provenance_refresh"] = {
        "protocol": REFRESH_PROTOCOL,
        "source_result": str(source_result_path),
        "source_result_sha256": sha256_file(source_result_path),
        "config": str(config_path),
        "config_sha256": refreshed["config_sha256"],
        "metric_or_selection_values_recomputed": False,
        "activation_extraction_performed": False,
        "added_top_level_fields": [
            "activation_sha256_by_model",
            "config_sha256",
            "metadata_sha256_by_model",
            "pipeline_fingerprint",
            "pipeline_protocol",
            "selection_implementation",
        ],
        "added_per_model_fields": ["activations_sha256"],
    }
    return refreshed


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-result", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = refresh_nested_provenance(
        source_result_path=Path(args.source_result),
        config_path=Path(args.config),
        base_dir=Path(args.base_dir),
    )
    write_json(result, Path(args.output_json))
    if not args.quiet:
        print(json.dumps(result["provenance_refresh"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
