"""Aggregate exact Phase 38 factorial selection-matched permutations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from probe_hygiene.fever_permutation_aggregate import endpoint_summary
from probe_hygiene.prediction_significance import holm_bonferroni
from probe_hygiene.validated_config_audit import write_json

PRIMARY_PROTOCOLS = ("id_selected", "mixed_selected")
REAL_RUN_ID = "nested_factorial"


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def real_endpoints(
    factorial_result: Mapping[str, Any],
    *,
    primary_test_template: str,
) -> Dict[Tuple[str, str], float]:
    output: Dict[Tuple[str, str], float] = {}
    for row in factorial_result["aggregate_metrics"]:
        if str(row["run_id"]) != REAL_RUN_ID:
            continue
        if str(row["eval_template"]) != primary_test_template:
            continue
        protocol = str(row["selection_protocol"])
        if protocol not in PRIMARY_PROTOCOLS:
            continue
        key = (str(row["model_id"]), protocol)
        if key in output:
            raise ValueError(f"Duplicate real factorial endpoint: {key}")
        output[key] = float(row["accuracy"])
    return output


def aggregate_factorial_permutations(
    *,
    chunk_paths: Sequence[Path],
    factorial_result_path: Path,
    expected_permutations: int,
) -> Dict[str, Any]:
    if expected_permutations <= 0:
        raise ValueError("expected_permutations must be positive")
    if not chunk_paths:
        raise ValueError("No factorial permutation chunks found")

    reference: Optional[Dict[str, Any]] = None
    values: Dict[Tuple[str, str], Dict[int, float]] = {}
    hashes: Dict[Tuple[str, str], Dict[int, str]] = {}
    model_ids: set[str] = set()
    for path in sorted(chunk_paths):
        chunk = read_json(path)
        identity = {
            "protocol": str(chunk["protocol"]),
            "template_manifest_sha256": str(chunk["template_manifest_sha256"]),
            "permutation_unit": str(chunk["permutation_unit"]),
            "id_template": str(chunk["id_template"]),
            "shift_validation_templates": list(chunk["shift_validation_templates"]),
            "primary_test_template": str(chunk["primary_test_template"]),
            "classifier_grid": list(chunk["classifier_grid"]),
            "folds": list(chunk["folds"]),
        }
        if reference is None:
            reference = identity
        elif identity != reference:
            raise ValueError(f"Factorial permutation protocol changed in {path}")

        declared_seeds = {int(seed) for seed in chunk["permutation_seeds"]}
        if len(declared_seeds) != len(chunk["permutation_seeds"]):
            raise ValueError(f"Duplicate declared permutation seed in {path}")
        for row in chunk["permutation_results"]:
            model_id = str(row["model_id"])
            protocol = str(row["selection_protocol"])
            if protocol not in PRIMARY_PROTOCOLS:
                raise ValueError(f"Unexpected selection protocol in {path}: {protocol}")
            seed = int(row["permutation_seed"])
            if seed not in declared_seeds:
                raise ValueError(f"Undeclared permutation seed {seed} in {path}")
            digest = str(row.get("permutation_sha256", ""))
            if len(digest) != 64:
                raise ValueError(f"Missing permutation SHA-256 for seed {seed} in {path}")
            key = (model_id, protocol)
            if seed in values.setdefault(key, {}):
                raise ValueError(f"Duplicate factorial permutation {key} seed {seed}")
            values[key][seed] = float(row["fold_size_weighted_mean_accuracy"])
            hashes.setdefault(key, {})[seed] = digest
            model_ids.add(model_id)

    assert reference is not None
    expected_keys = {
        (model_id, protocol) for model_id in model_ids for protocol in PRIMARY_PROTOCOLS
    }
    if set(values) != expected_keys:
        raise ValueError(
            f"Incomplete model/protocol factorial null: expected={sorted(expected_keys)} "
            f"observed={sorted(values)}"
        )
    reference_key = sorted(expected_keys)[0]
    reference_seeds = set(values[reference_key])
    if len(reference_seeds) != expected_permutations:
        raise ValueError(
            f"Found {len(reference_seeds)} factorial permutations, expected {expected_permutations}"
        )
    for key in sorted(expected_keys):
        if set(values[key]) != reference_seeds:
            raise ValueError(f"Factorial permutation seed set differs for {key}")
        mismatched = [
            seed
            for seed in sorted(reference_seeds)
            if hashes[key][seed] != hashes[reference_key][seed]
        ]
        if mismatched:
            raise ValueError(f"Factorial permutation hashes differ for {key}: {mismatched[:5]}")
    unique_hashes = set(hashes[reference_key].values())
    if len(unique_hashes) != expected_permutations:
        raise ValueError(
            f"Found {len(unique_hashes)} unique factorial permutation hashes, "
            f"expected {expected_permutations}"
        )

    factorial_result = read_json(factorial_result_path)
    if str(factorial_result.get("template_manifest_sha256")) != str(
        reference["template_manifest_sha256"]
    ):
        raise ValueError("Real factorial result and permutation manifest hashes differ")
    primary_template = str(reference["primary_test_template"])
    observed = real_endpoints(
        factorial_result,
        primary_test_template=primary_template,
    )
    if set(observed) != expected_keys:
        raise ValueError(
            f"Real factorial endpoints are incomplete: expected={sorted(expected_keys)} "
            f"observed={sorted(observed)}"
        )

    endpoints: List[Dict[str, Any]] = []
    for key in sorted(expected_keys):
        summary = endpoint_summary(
            [values[key][seed] for seed in sorted(reference_seeds)],
            observed[key],
        )
        endpoints.append(
            {
                "model_id": key[0],
                "selection_protocol": key[1],
                "eval_template": primary_template,
                **summary,
            }
        )
    corrected = holm_bonferroni([float(row["plus_one_monte_carlo_p"]) for row in endpoints])
    for row, adjusted in zip(endpoints, corrected):
        row["holm_corrected_p"] = float(adjusted)

    return {
        "protocol": "phase38_factorial_semantic_permutation_aggregate_v1",
        "source_protocol": reference["protocol"],
        "factorial_result": str(factorial_result_path),
        "template_manifest_sha256": reference["template_manifest_sha256"],
        "permutation_unit": "semantic_id",
        "within_claim_labels_shared_across_templates": True,
        "selection_pipeline_repeated": True,
        "sampling_or_approximation": False,
        "expected_permutations": int(expected_permutations),
        "unique_seed_count": len(reference_seeds),
        "unique_permutation_hash_count": len(unique_hashes),
        "primary_test_template": primary_template,
        "primary_family": "two models x ID-only/mixed factorial selection",
        "endpoints": endpoints,
    }


def write_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 38 Factorial Selection-Matched Permutation Null",
        "",
        "Every semantic-label permutation is shared across all 13 prompt variants and",
        "repeats the complete nested readout/layer/classifier/regularization selection",
        "pipeline. The frozen primary test template is",
        f"`{result['primary_test_template']}`.",
        "",
        "| model | protocol | real | null mean | null 95% | exceed | p+1 | Holm p |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in result["endpoints"]:
        quantiles = row["shuffle_quantiles"]
        lines.append(
            f"| {row['model_id']} | {row['selection_protocol']} | {row['real']:.3f} | "
            f"{row['shuffle_mean']:.3f} | "
            f"[{quantiles['q025']:.3f}, {quantiles['q975']:.3f}] | "
            f"{row['exceedances']}/{row['shuffle_count']} | "
            f"{row['plus_one_monte_carlo_p']:.4f} | {row['holm_corrected_p']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-dir", required=True)
    parser.add_argument("--chunk-glob", default="factorial_chunk_*.json")
    parser.add_argument("--factorial-result", required=True)
    parser.add_argument("--expected-permutations", type=int, required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    chunk_paths = sorted(Path(args.chunk_dir).glob(args.chunk_glob))
    result = aggregate_factorial_permutations(
        chunk_paths=chunk_paths,
        factorial_result_path=Path(args.factorial_result),
        expected_permutations=args.expected_permutations,
    )
    write_json(result, Path(args.output_json))
    write_report(result, Path(args.report_md))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
