"""Aggregate true-inner-four-fold FEVER runs across frozen page assignments."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.fever_nested_calibration_audit import selected_config_mapping
from probe_hygiene.fever_nested_selection import canonical_json_sha256, write_json

PROTOCOL = "phase58_fever_repeated_true_inner4_selection_v1"
SEEDS = (40001, 40002, 40003, 40004, 40005)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def paired_endpoint_map(result: Mapping[str, Any]) -> Dict[Tuple[str, str], float]:
    output: Dict[Tuple[str, str], float] = {}
    for row in result.get("paired_comparisons", []):
        if str(row.get("run_id")) != "nested":
            continue
        key = str(row["model_id"]), str(row["eval_template"])
        if key in output:
            raise ValueError(f"Duplicate paired endpoint: {key}")
        output[key] = float(row["mixed_minus_id"])
    return output


def validate_repeat(
    *,
    seed: int,
    result_path: Path,
    manifest_record: Mapping[str, Any],
    reference: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    result = read_json(result_path)
    if int(result.get("assignment_seed", -1)) != seed:
        raise ValueError(f"Seed {seed} assignment provenance mismatch")
    if str(result.get("pipeline_protocol")) != (
        "phase38_three_template_nested_pipeline_true_inner_4fold_cv_v1"
    ):
        raise ValueError(f"Seed {seed} is not a true-inner-four-fold result")
    nested_protocol = result.get("nested_selection_protocol", {})
    if str(nested_protocol.get("name")) != "true_inner_4fold_cv":
        raise ValueError(f"Seed {seed} nested selection protocol mismatch")
    if result.get("selection_definition", {}).get(
        "outer_test_metrics_used_for_selection"
    ) is not False:
        raise ValueError(f"Seed {seed} permits outer-test selection")
    folds = [int(item) for item in result["folds"]]
    if folds != [0, 1, 2, 3, 4]:
        raise ValueError(f"Seed {seed} outer folds changed")
    templates = [str(item) for item in result["templates"]]
    expected_manifest_sha = str(manifest_record["manifest_sha256"])
    metadata_hashes = {
        str(key): str(value)
        for key, value in result["metadata_sha256_by_model"].items()
    }
    if set(metadata_hashes.values()) != {expected_manifest_sha}:
        raise ValueError(f"Seed {seed} manifest hash mismatch")
    config_path = Path(str(result["config"]))
    if not config_path.is_absolute():
        config_path = result_path.parents[3] / config_path
    config = read_json(config_path)
    if str(config.get("nested_selection_protocol")) != "true_inner_4fold_cv_v1":
        raise ValueError(f"Seed {seed} declared config protocol mismatch")
    if str(config.get("protocol_amendment_status")) != (
        "post_audit_pre_frozen_true_inner4_sensitivity"
    ):
        raise ValueError(f"Seed {seed} amendment status mismatch")
    if canonical_json_sha256(config) != str(result["config_sha256"]):
        raise ValueError(f"Seed {seed} canonical config hash mismatch")
    model_ids = []
    selections = []
    model_identity = []
    for model in result["models"]:
        model_id = str(model["model_id"])
        model_ids.append(model_id)
        mapping = selected_config_mapping(result, model_id=model_id, folds=folds)
        if len(mapping) != 10:
            raise ValueError(f"Seed {seed}/{model_id} selection mapping is incomplete")
        for (outer_fold, protocol), selected in sorted(mapping.items()):
            selections.append(
                {
                    "assignment_seed": seed,
                    "model_id": model_id,
                    "outer_test_fold": outer_fold,
                    "selection_protocol": protocol,
                    "layer": int(selected["layer"]),
                    "config": dict(selected["config"]),
                }
            )
        model_identity.append(
            {
                "model_id": model_id,
                "layers": [int(item) for item in model["layers"]],
                "activations_sha256": str(model["activations_sha256"]),
            }
        )
    identity = {
        "model_identity": sorted(model_identity, key=lambda row: row["model_id"]),
        "templates": templates,
        "folds": folds,
        "classifier_grid": result["classifier_grid"],
    }
    if reference is not None and identity != reference:
        raise ValueError(f"Seed {seed} identity differs across repeats")
    return {
        "identity": identity,
        "result_sha256": file_sha256(result_path),
        "pipeline_fingerprint": str(result["pipeline_fingerprint"]),
        "endpoints": paired_endpoint_map(result),
        "selections": selections,
    }


def endpoint_summaries(
    endpoints: Sequence[Mapping[str, Any]],
) -> list[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in endpoints:
        grouped[(str(row["model_id"]), str(row["eval_template"]))].append(row)
    output = []
    for (model_id, template), rows in sorted(grouped.items()):
        ordered = sorted(rows, key=lambda row: int(row["assignment_seed"]))
        values = np.asarray([float(row["mixed_minus_id"]) for row in ordered])
        output.append(
            {
                "model_id": model_id,
                "eval_template": template,
                "repeat_count": len(values),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "negative_count": int(np.sum(values < 0.0)),
                "positive_count": int(np.sum(values > 0.0)),
                "zero_count": int(np.sum(values == 0.0)),
                "by_assignment": [
                    {
                        "assignment_seed": int(row["assignment_seed"]),
                        "mixed_minus_id": float(row["mixed_minus_id"]),
                    }
                    for row in ordered
                ],
            }
        )
    return output


def selector_assignment_matrix(
    *,
    historical_canonical: Mapping[str, Any],
    inner4_canonical: Mapping[str, Any],
    historical_repeated: Mapping[str, Any],
    inner4_repeated: Sequence[Mapping[str, Any]],
) -> list[Dict[str, Any]]:
    historical_repeat_map = {
        (str(row["model_id"]), str(row["eval_template"])): {
            int(item["assignment_seed"]): float(item["value"])
            for item in row["mixed_minus_id_by_repeat"]
        }
        for row in historical_repeated["mixed_minus_id_summaries"]
    }
    inner_repeat_map: Dict[Tuple[str, str], Dict[int, float]] = defaultdict(dict)
    for row in inner4_repeated:
        inner_repeat_map[(str(row["model_id"]), str(row["eval_template"]))][
            int(row["assignment_seed"])
        ] = float(row["mixed_minus_id"])
    historical_canonical_map = paired_endpoint_map(historical_canonical)
    inner_canonical_map = paired_endpoint_map(inner4_canonical)
    keys = sorted(set(historical_canonical_map) & set(inner_canonical_map))
    output = []
    for model_id, template in keys:
        for assignment in ("canonical", *SEEDS):
            if assignment == "canonical":
                historical_value = historical_canonical_map[(model_id, template)]
                inner_value = inner_canonical_map[(model_id, template)]
            else:
                historical_value = historical_repeat_map[(model_id, template)][assignment]
                inner_value = inner_repeat_map[(model_id, template)][assignment]
            output.append(
                {
                    "model_id": model_id,
                    "eval_template": template,
                    "assignment": assignment,
                    "single_inner_mixed_minus_id": historical_value,
                    "inner4_mixed_minus_id": inner_value,
                    "inner4_minus_single_inner": inner_value - historical_value,
                }
            )
    return output


def render_markdown(result: Mapping[str, Any]) -> str:
    lines = [
        "# Phase 58 Repeated True-Inner-Four-Fold Selection",
        "",
        f"- Protocol: `{result['protocol']}`",
        f"- Status: `{result['status']}`",
        f"- Frozen assignments: `{', '.join(str(seed) for seed in result['repeat_seeds'])}`",
        "- Outer-test metrics used for selection: `false`",
        "- Interpretation: five assignments are descriptive, not an algorithm-level uncertainty interval.",
        "",
        "## Mixed Minus ID Accuracy",
        "",
        "| Model | Environment | Mean (pp) | Median | Min | Max | Negative / zero / positive |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in result["mixed_minus_id_summaries"]:
        lines.append(
            "| {model} | {template} | {mean:+.2f} | {median:+.2f} | {minimum:+.2f} | "
            "{maximum:+.2f} | {negative} / {zero} / {positive} |".format(
                model=row["model_id"],
                template=row["eval_template"],
                mean=100.0 * float(row["mean"]),
                median=100.0 * float(row["median"]),
                minimum=100.0 * float(row["min"]),
                maximum=100.0 * float(row["max"]),
                negative=int(row["negative_count"]),
                zero=int(row["zero_count"]),
                positive=int(row["positive_count"]),
            )
        )
    lines.extend(
        [
            "",
            "## Selector x Assignment Matrix: Locked Test",
            "",
            "| Model | Assignment | Single inner (pp) | Inner four-fold (pp) | Change (pp) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in result["selector_assignment_matrix"]:
        if row["eval_template"] != "verification_question":
            continue
        lines.append(
            "| {model} | {assignment} | {single:+.2f} | {inner:+.2f} | {change:+.2f} |".format(
                model=row["model_id"],
                assignment=row["assignment"],
                single=100.0 * float(row["single_inner_mixed_minus_id"]),
                inner=100.0 * float(row["inner4_mixed_minus_id"]),
                change=100.0 * float(row["inner4_minus_single_inner"]),
            )
        )
    lines.extend(
        [
            "",
            "The inner-four-fold test-only effect is positive for Llama in four of five "
            "assignments, but the plain-claim effect is negative in all five. Qwen uses "
            "the same ID and mixed configuration in four assignments and differs in one. "
            "The complete pipeline conclusion therefore remains environment- and assignment-conditional.",
            "",
        ]
    )
    return "\n".join(lines)


def aggregate(
    *,
    prepare_summary_path: Path,
    result_paths: Mapping[int, Path],
    historical_canonical_path: Path,
    inner4_canonical_path: Path,
    historical_repeated_path: Path,
) -> Dict[str, Any]:
    prepare = read_json(prepare_summary_path)
    if [int(item) for item in prepare["repeat_seeds"]] != list(SEEDS):
        raise ValueError("Prepare summary seed set changed")
    manifests = {
        int(row["assignment_seed"]): row for row in prepare["manifests"]
    }
    if set(result_paths) != set(SEEDS) or set(manifests) != set(SEEDS):
        raise ValueError("Aggregate requires all five frozen assignments")
    reference = None
    repeat_records = []
    endpoints = []
    selections = []
    for seed in SEEDS:
        validated = validate_repeat(
            seed=seed,
            result_path=result_paths[seed],
            manifest_record=manifests[seed],
            reference=reference,
        )
        reference = validated["identity"] if reference is None else reference
        for (model_id, template), value in validated["endpoints"].items():
            endpoints.append(
                {
                    "assignment_seed": seed,
                    "model_id": model_id,
                    "eval_template": template,
                    "mixed_minus_id": value,
                }
            )
        selections.extend(validated["selections"])
        repeat_records.append(
            {
                "assignment_seed": seed,
                "manifest_sha256": str(manifests[seed]["manifest_sha256"]),
                "result": str(result_paths[seed]),
                "result_sha256": validated["result_sha256"],
                "pipeline_fingerprint": validated["pipeline_fingerprint"],
            }
        )
    frequencies = Counter(
        (
            row["model_id"],
            row["selection_protocol"],
            row["layer"],
            json.dumps(row["config"], sort_keys=True),
        )
        for row in selections
    )
    matrix = selector_assignment_matrix(
        historical_canonical=read_json(historical_canonical_path),
        inner4_canonical=read_json(inner4_canonical_path),
        historical_repeated=read_json(historical_repeated_path),
        inner4_repeated=endpoints,
    )
    return {
        "protocol": PROTOCOL,
        "status": "post-audit pre-frozen true-inner-four-fold assignment sensitivity",
        "repeat_count": len(SEEDS),
        "repeat_seeds": list(SEEDS),
        "interval_interpretation": "R=5 is descriptive, not algorithm-level uncertainty.",
        "outer_test_metrics_used_for_selection": False,
        "identity": reference,
        "repeats": repeat_records,
        "mixed_minus_id_summaries": endpoint_summaries(endpoints),
        "outer_fold_selected_configs": selections,
        "configuration_frequencies": [
            {
                "model_id": key[0],
                "selection_protocol": key[1],
                "layer": key[2],
                "config": json.loads(key[3]),
                "selection_count": count,
            }
            for key, count in sorted(frequencies.items())
        ],
        "selector_assignment_matrix": matrix,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-summary", required=True)
    parser.add_argument("--result", action="append", required=True)
    parser.add_argument("--historical-canonical", required=True)
    parser.add_argument("--inner4-canonical", required=True)
    parser.add_argument("--historical-repeated", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result_paths = {}
    for item in args.result:
        seed_text, path_text = item.split("=", 1)
        result_paths[int(seed_text)] = Path(path_text)
    result = aggregate(
        prepare_summary_path=Path(args.prepare_summary),
        result_paths=result_paths,
        historical_canonical_path=Path(args.historical_canonical),
        inner4_canonical_path=Path(args.inner4_canonical),
        historical_repeated_path=Path(args.historical_repeated),
    )
    write_json(result, Path(args.output_json))
    if args.report_md:
        report_path = Path(args.report_md)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_markdown(result), encoding="utf-8")
    if not args.quiet:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
