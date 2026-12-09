"""Aggregate exact five-fold nested FEVER selection-matched permutations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from probe_hygiene.fever_permutation_aggregate import endpoint_summary
from probe_hygiene.prediction_significance import holm_bonferroni
from probe_hygiene.validated_config_audit import write_json

PRIMARY_PROTOCOLS = ("id_selected", "mixed_selected")
REAL_RUN_ID = "nested"
AGGREGATE_PROTOCOL = "phase38_three_template_nested_semantic_permutation_aggregate_v2"


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def validate_endpoint_row(
    row: Mapping[str, Any],
    *,
    identity: Mapping[str, Any],
    path: Path,
) -> float:
    model_id = str(row["model_id"])
    protocol = str(row["selection_protocol"])
    template = str(row["eval_template"])
    folds = [int(item) for item in identity["folds"]]
    if model_id not in identity["configured_model_ids"]:
        raise ValueError(f"Unexpected model in {path}: {model_id}")
    if protocol not in PRIMARY_PROTOCOLS:
        raise ValueError(f"Unexpected selection protocol in {path}: {protocol}")
    if template not in identity["eval_templates"]:
        raise ValueError(f"Unexpected evaluation template in {path}: {template}")

    outer_rows = list(row.get("outer_folds", []))
    observed_outer = [int(item["outer_test_fold"]) for item in outer_rows]
    if observed_outer != folds:
        raise ValueError(
            f"Malformed outer-fold sequence in {path}: expected={folds} observed={observed_outer}"
        )
    expected_candidate_count = int(identity["expected_candidate_count_by_model"][model_id])
    allowed_layers = {int(item) for item in identity["model_layers"][model_id]}
    allowed_configs = {canonical_json(item) for item in identity["classifier_grid"]}
    total_size = 0
    total_correct = 0
    for outer_index, fold_row in enumerate(outer_rows):
        outer_fold = folds[outer_index]
        validation_fold = folds[(outer_index - 1) % len(folds)]
        expected_train = [fold for fold in folds if fold not in {outer_fold, validation_fold}]
        expected_refit = [fold for fold in folds if fold != outer_fold]
        if int(fold_row["inner_validation_fold"]) != validation_fold:
            raise ValueError(f"Inner-validation rotation changed in {path}")
        if [int(item) for item in fold_row["inner_train_folds"]] != expected_train:
            raise ValueError(f"Inner-training folds changed in {path}")
        if [int(item) for item in fold_row["refit_folds"]] != expected_refit:
            raise ValueError(f"Refit folds changed in {path}")
        if int(fold_row["candidate_count"]) != expected_candidate_count:
            raise ValueError(f"Candidate-grid size changed in {path}")
        selected = fold_row["selected"]
        if int(selected["layer"]) not in allowed_layers:
            raise ValueError(f"Selected layer is outside the frozen grid in {path}")
        if canonical_json(selected["config"]) not in allowed_configs:
            raise ValueError(f"Selected classifier is outside the frozen grid in {path}")
        eval_metrics = fold_row["eval_templates"]
        if set(eval_metrics) != set(identity["eval_templates"]):
            raise ValueError(f"Fold evaluation templates changed in {path}")
        for eval_template in identity["eval_templates"]:
            metric = eval_metrics[eval_template]
            fold_size = int(metric["fold_size"])
            correct = int(metric["correct"])
            accuracy = float(metric["accuracy"])
            if fold_size <= 0 or correct < 0 or correct > fold_size:
                raise ValueError(f"Invalid fold counts in {path}")
            if not math.isfinite(accuracy) or not math.isclose(
                accuracy,
                correct / fold_size,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(f"Fold accuracy/count mismatch in {path}")
        endpoint_metric = eval_metrics[template]
        total_size += int(endpoint_metric["fold_size"])
        total_correct += int(endpoint_metric["correct"])

    reported_size = int(row["total_size"])
    reported_correct = int(row["total_correct"])
    reported_accuracy = float(row["fold_size_weighted_mean_accuracy"])
    recomputed_accuracy = total_correct / total_size
    if reported_size != total_size or reported_correct != total_correct:
        raise ValueError(f"Endpoint aggregate counts do not match folds in {path}")
    if not math.isfinite(reported_accuracy) or not math.isclose(
        reported_accuracy,
        recomputed_accuracy,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError(f"Endpoint aggregate accuracy does not match folds in {path}")
    return float(recomputed_accuracy)


def validate_real_provenance(
    nested_result: Mapping[str, Any],
    *,
    reference: Mapping[str, Any],
) -> None:
    checks = {
        "pipeline_protocol": reference["pipeline_protocol"],
        "pipeline_fingerprint": reference["pipeline_fingerprint"],
        "config_sha256": reference["config_sha256"],
        "metadata_sha256_by_model": reference["metadata_sha256_by_model"],
        "activation_sha256_by_model": reference["activation_sha256_by_model"],
    }
    for key, expected in checks.items():
        if nested_result.get(key) != expected:
            raise ValueError(f"Real nested result provenance mismatch: {key}")


def real_endpoints(
    nested_result: Mapping[str, Any],
    *,
    eval_templates: Sequence[str],
) -> Dict[Tuple[str, str, str], float]:
    output: Dict[Tuple[str, str, str], float] = {}
    for row in nested_result["aggregate_metrics"]:
        if str(row["run_id"]) != REAL_RUN_ID:
            continue
        protocol = str(row["selection_protocol"])
        template = str(row["eval_template"])
        if protocol not in PRIMARY_PROTOCOLS or template not in eval_templates:
            continue
        key = (str(row["model_id"]), protocol, template)
        if key in output:
            raise ValueError(f"Duplicate real nested endpoint: {key}")
        output[key] = float(row["accuracy"])
    return output


def aggregate_nested_permutations(
    *,
    chunk_paths: Sequence[Path],
    nested_result_path: Path,
    expected_permutations: int,
) -> Dict[str, Any]:
    if expected_permutations <= 0:
        raise ValueError("expected_permutations must be positive")
    if not chunk_paths:
        raise ValueError("No nested permutation chunks found")
    reference: Optional[Dict[str, Any]] = None
    values: Dict[Tuple[str, str, str], Dict[int, float]] = {}
    hashes: Dict[Tuple[str, str, str], Dict[int, str]] = {}
    fold_structures: Dict[Tuple[str, str, int], str] = {}
    for path in sorted(chunk_paths):
        chunk = read_json(path)
        identity = {
            "protocol": str(chunk["protocol"]),
            "pipeline_protocol": str(chunk["pipeline_protocol"]),
            "pipeline_fingerprint": str(chunk["pipeline_fingerprint"]),
            "config_sha256": str(chunk["config_sha256"]),
            "semantic_metadata_sha256": str(chunk["semantic_metadata_sha256"]),
            "metadata_sha256_by_model": dict(chunk["metadata_sha256_by_model"]),
            "activation_sha256_by_model": dict(chunk["activation_sha256_by_model"]),
            "configured_model_ids": list(chunk["configured_model_ids"]),
            "permutation_unit": str(chunk["permutation_unit"]),
            "folds": list(chunk["folds"]),
            "templates": list(chunk["templates"]),
            "id_template": str(chunk["id_template"]),
            "shift_validation_template": str(chunk["shift_validation_template"]),
            "eval_templates": list(chunk["eval_templates"]),
            "classifier_grid": list(chunk["classifier_grid"]),
            "model_layers": dict(chunk["model_layers"]),
            "expected_candidate_count_by_model": dict(chunk["expected_candidate_count_by_model"]),
            "candidate_jobs": int(chunk["candidate_jobs"]),
            "target": str(chunk["target"]),
            "positive_label": str(chunk["positive_label"]),
            "estimator_seed": int(chunk["estimator_seed"]),
            "primary_family": str(chunk["primary_family"]),
        }
        if reference is None:
            reference = identity
        elif identity != reference:
            raise ValueError(f"Nested permutation protocol changed in {path}")
        declared_seeds = {int(seed) for seed in chunk["permutation_seeds"]}
        if len(declared_seeds) != len(chunk["permutation_seeds"]):
            raise ValueError(f"Duplicate declared permutation seed in {path}")
        processed_model_ids = {str(item) for item in chunk["processed_model_ids"]}
        if not processed_model_ids or not processed_model_ids.issubset(
            set(identity["configured_model_ids"])
        ):
            raise ValueError(f"Invalid processed model set in {path}")
        for row in chunk["permutation_results"]:
            model_id = str(row["model_id"])
            protocol = str(row["selection_protocol"])
            template = str(row["eval_template"])
            if model_id not in processed_model_ids:
                raise ValueError(f"Result for undeclared processed model in {path}: {model_id}")
            seed = int(row["permutation_seed"])
            if seed not in declared_seeds:
                raise ValueError(f"Undeclared permutation seed {seed} in {path}")
            digest = str(row.get("permutation_sha256", ""))
            if len(digest) != 64:
                raise ValueError(f"Missing permutation SHA-256 for seed {seed} in {path}")
            key = (model_id, protocol, template)
            if seed in values.setdefault(key, {}):
                raise ValueError(f"Duplicate nested permutation {key} seed {seed}")
            values[key][seed] = validate_endpoint_row(row, identity=identity, path=path)
            hashes.setdefault(key, {})[seed] = digest
            structure_key = (model_id, protocol, seed)
            structure = canonical_json(row["outer_folds"])
            previous_structure = fold_structures.setdefault(structure_key, structure)
            if previous_structure != structure:
                raise ValueError(f"Endpoint fold structures differ for {structure_key}")

    assert reference is not None
    expected_keys = {
        (str(model_id), protocol, str(template))
        for model_id in reference["configured_model_ids"]
        for protocol in PRIMARY_PROTOCOLS
        for template in reference["eval_templates"]
    }
    if set(values) != expected_keys:
        raise ValueError(
            f"Incomplete nested null: expected={sorted(expected_keys)} observed={sorted(values)}"
        )
    reference_key = sorted(expected_keys)[0]
    reference_seeds = set(values[reference_key])
    if len(reference_seeds) != expected_permutations:
        raise ValueError(
            f"Found {len(reference_seeds)} nested permutations, expected {expected_permutations}"
        )
    for key in sorted(expected_keys):
        if set(values[key]) != reference_seeds:
            raise ValueError(f"Nested permutation seed set differs for {key}")
        mismatched = [
            seed
            for seed in sorted(reference_seeds)
            if hashes[key][seed] != hashes[reference_key][seed]
        ]
        if mismatched:
            raise ValueError(f"Nested permutation hashes differ for {key}: {mismatched[:5]}")
    unique_hashes = set(hashes[reference_key].values())
    if len(unique_hashes) != expected_permutations:
        raise ValueError(
            f"Found {len(unique_hashes)} unique nested permutation hashes, "
            f"expected {expected_permutations}"
        )

    nested_result = read_json(nested_result_path)
    validate_real_provenance(nested_result, reference=reference)
    observed = real_endpoints(
        nested_result,
        eval_templates=reference["eval_templates"],
    )
    if set(observed) != expected_keys:
        raise ValueError(
            f"Real nested endpoints are incomplete: expected={sorted(expected_keys)} "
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
                "eval_template": key[2],
                **summary,
            }
        )
    corrected = holm_bonferroni([float(row["plus_one_monte_carlo_p"]) for row in endpoints])
    for row, adjusted in zip(endpoints, corrected):
        row["holm_corrected_p"] = float(adjusted)
    return {
        "protocol": AGGREGATE_PROTOCOL,
        "source_protocol": reference["protocol"],
        "pipeline_protocol": reference["pipeline_protocol"],
        "pipeline_fingerprint": reference["pipeline_fingerprint"],
        "config_sha256": reference["config_sha256"],
        "nested_result": str(nested_result_path),
        "semantic_metadata_sha256": reference["semantic_metadata_sha256"],
        "metadata_sha256_by_model": reference["metadata_sha256_by_model"],
        "activation_sha256_by_model": reference["activation_sha256_by_model"],
        "permutation_unit": "semantic_id",
        "within_claim_labels_shared_across_templates": True,
        "selection_pipeline_repeated": True,
        "five_fold_nested_selection_repeated": True,
        "sampling_or_approximation": False,
        "expected_permutations": int(expected_permutations),
        "unique_seed_count": len(reference_seeds),
        "unique_permutation_hash_count": len(unique_hashes),
        "primary_family": reference["primary_family"],
        "eval_templates": list(reference["eval_templates"]),
        "endpoints": endpoints,
    }


def write_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 38 Three-Template Nested Selection-Matched Null",
        "",
        "Each semantic-label permutation is shared across all prompt variants and repeats",
        "all five outer folds, inner ID/mixed configuration selection, four-fold refitting,",
        "and both shifted endpoint evaluations. No rows or candidate configurations are sampled.",
        "",
        "| model | protocol | template | real | null mean | null 95% | exceed | p+1 | Holm p |",
        "| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in result["endpoints"]:
        quantiles = row["shuffle_quantiles"]
        lines.append(
            f"| {row['model_id']} | {row['selection_protocol']} | {row['eval_template']} | "
            f"{row['real']:.3f} | {row['shuffle_mean']:.3f} | "
            f"[{quantiles['q025']:.3f}, {quantiles['q975']:.3f}] | "
            f"{row['exceedances']}/{row['shuffle_count']} | "
            f"{row['plus_one_monte_carlo_p']:.4f} | {row['holm_corrected_p']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-dir", required=True)
    parser.add_argument("--chunk-glob", default="nested_*_chunk_*.json")
    parser.add_argument("--nested-result", required=True)
    parser.add_argument("--expected-permutations", type=int, required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = aggregate_nested_permutations(
        chunk_paths=sorted(Path(args.chunk_dir).glob(args.chunk_glob)),
        nested_result_path=Path(args.nested_result),
        expected_permutations=args.expected_permutations,
    )
    write_json(result, Path(args.output_json))
    write_report(result, Path(args.report_md))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
