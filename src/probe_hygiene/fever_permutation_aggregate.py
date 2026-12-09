"""Aggregate checkpointed FEVER full-pipeline permutation chunks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.prediction_significance import holm_bonferroni
from probe_hygiene.validated_config_audit import write_json

PRIMARY_PROTOCOLS = ["id_selected", "mixed_selected"]


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def selected_by_protocol(result: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    return {
        str(row["selection_protocol"]): row
        for row in result["selected_protocols"]
        if str(row["selection_protocol"]) in PRIMARY_PROTOCOLS
    }


def shuffle_by_protocol(result: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    return {
        str(row["selection_protocol"]): row
        for row in result["selection_matched_shuffle"]
        if str(row["selection_protocol"]) in PRIMARY_PROTOCOLS
    }


def endpoint_summary(values: Sequence[float], real: float) -> Dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    exceedances = int(np.sum(array >= float(real)))
    return {
        "real": float(real),
        "shuffle_count": int(len(array)),
        "shuffle_mean": float(np.mean(array)),
        "shuffle_std": float(np.std(array)),
        "shuffle_quantiles": {
            "q005": float(np.quantile(array, 0.005)),
            "q025": float(np.quantile(array, 0.025)),
            "q500": float(np.quantile(array, 0.5)),
            "q975": float(np.quantile(array, 0.975)),
            "q995": float(np.quantile(array, 0.995)),
        },
        "exceedances": exceedances,
        "plus_one_monte_carlo_p": float((exceedances + 1) / (len(array) + 1)),
        "real_percentile": float(np.mean(array <= float(real))),
    }


def aggregate_model_chunks(
    *,
    model_id: str,
    chunk_paths: Sequence[Path],
    expected_shuffles: int,
) -> Dict[str, Any]:
    if not chunk_paths:
        raise ValueError(f"No chunks found for {model_id}")
    real_rows: Optional[Dict[str, Mapping[str, Any]]] = None
    seeds_by_protocol: Dict[str, set[int]] = {
        protocol: set() for protocol in PRIMARY_PROTOCOLS
    }
    hashes_by_protocol: Dict[str, Dict[int, str]] = {
        protocol: {} for protocol in PRIMARY_PROTOCOLS
    }
    values: Dict[Tuple[str, str], List[float]] = {}
    for path in sorted(chunk_paths):
        result = read_json(path)
        current_real = selected_by_protocol(result)
        if set(current_real) != set(PRIMARY_PROTOCOLS):
            raise ValueError(f"Missing primary protocol in {path}")
        if real_rows is None:
            real_rows = current_real
        else:
            for protocol in PRIMARY_PROTOCOLS:
                expected = real_rows[protocol]
                observed = current_real[protocol]
                identity = ["layer", "config", "cf_test_accuracy", "unseen_template_test_accuracy"]
                if any(expected.get(field) != observed.get(field) for field in identity):
                    raise ValueError(f"Real selection changed across chunks: {path}")
        current_shuffles = shuffle_by_protocol(result)
        if set(current_shuffles) != set(PRIMARY_PROTOCOLS):
            raise ValueError(f"Missing primary shuffle protocol in {path}")
        for protocol, shuffle in current_shuffles.items():
            for row in shuffle["shuffled_selected_rows"]:
                seed = int(row["shuffle_seed"])
                if seed in seeds_by_protocol[protocol]:
                    raise ValueError(f"Duplicate {protocol} shuffle seed {seed}")
                seeds_by_protocol[protocol].add(seed)
                permutation_sha256 = str(row.get("permutation_sha256", ""))
                if len(permutation_sha256) != 64:
                    raise ValueError(
                        f"Missing permutation SHA-256 for {protocol} seed {seed}"
                    )
                hashes_by_protocol[protocol][seed] = permutation_sha256
                values.setdefault((protocol, "cf_test_accuracy"), []).append(
                    float(row["cf_test_accuracy"])
                )
                unseen = row.get("unseen_template_test_accuracy")
                if unseen is not None:
                    values.setdefault((protocol, "unseen_template_test_accuracy"), []).append(
                        float(unseen)
                    )
    for protocol, seeds in seeds_by_protocol.items():
        if len(seeds) != expected_shuffles:
            raise ValueError(
                f"{model_id} {protocol} has {len(seeds)} unique shuffles, "
                f"expected {expected_shuffles}"
            )
    reference_seeds = seeds_by_protocol[PRIMARY_PROTOCOLS[0]]
    for protocol in PRIMARY_PROTOCOLS[1:]:
        if seeds_by_protocol[protocol] != reference_seeds:
            missing = sorted(reference_seeds - seeds_by_protocol[protocol])
            extra = sorted(seeds_by_protocol[protocol] - reference_seeds)
            raise ValueError(
                f"{model_id} {protocol} seed set differs from {PRIMARY_PROTOCOLS[0]}: "
                f"missing={missing[:5]} extra={extra[:5]}"
            )
        mismatched = [
            seed
            for seed in sorted(reference_seeds)
            if hashes_by_protocol[protocol][seed]
            != hashes_by_protocol[PRIMARY_PROTOCOLS[0]][seed]
        ]
        if mismatched:
            raise ValueError(
                f"{model_id} {protocol} permutation hashes differ for seeds "
                f"{mismatched[:5]}"
            )
    reference_hashes = set(hashes_by_protocol[PRIMARY_PROTOCOLS[0]].values())
    if len(reference_hashes) != expected_shuffles:
        raise ValueError(
            f"{model_id} has {len(reference_hashes)} unique permutation hashes, "
            f"expected {expected_shuffles}"
        )
    assert real_rows is not None
    protocols: List[Dict[str, Any]] = []
    for protocol in PRIMARY_PROTOCOLS:
        real = real_rows[protocol]
        endpoints = {
            "cf_test_accuracy": endpoint_summary(
                values[(protocol, "cf_test_accuracy")],
                float(real["cf_test_accuracy"]),
            )
        }
        unseen_key = (protocol, "unseen_template_test_accuracy")
        if unseen_key in values:
            endpoints["unseen_template_test_accuracy"] = endpoint_summary(
                values[unseen_key],
                float(real["unseen_template_test_accuracy"]),
            )
        protocols.append(
            {
                "selection_protocol": protocol,
                "selected_layer": int(real["layer"]),
                "selected_config": dict(real["config"]),
                "endpoints": endpoints,
            }
        )
    return {
        "model_id": model_id,
        "chunk_count": len(chunk_paths),
        "shuffle_count": len(reference_seeds),
        "shuffle_counts_by_protocol": {
            protocol: len(seeds) for protocol, seeds in seeds_by_protocol.items()
        },
        "unique_permutation_hash_count": len(reference_hashes),
        "shuffle_seed_min": min(reference_seeds),
        "shuffle_seed_max": max(reference_seeds),
        "protocols": protocols,
    }


def aggregate_permutations(
    *,
    chunk_dir: Path,
    model_prefixes: Mapping[str, str],
    expected_shuffles: int,
) -> Dict[str, Any]:
    models = [
        aggregate_model_chunks(
            model_id=model_id,
            chunk_paths=sorted(chunk_dir.glob(f"{prefix}_chunk_*.json")),
            expected_shuffles=expected_shuffles,
        )
        for model_id, prefix in model_prefixes.items()
    ]
    primary_rows = [(model, protocol) for model in models for protocol in model["protocols"]]
    raw_p = [
        float(protocol["endpoints"]["cf_test_accuracy"]["plus_one_monte_carlo_p"])
        for model, protocol in primary_rows
    ]
    adjusted = holm_bonferroni(raw_p)
    for (_model, protocol), corrected in zip(primary_rows, adjusted):
        protocol["endpoints"]["cf_test_accuracy"]["holm_corrected_p"] = float(corrected)
    return {
        "protocol": "phase38_semantic_group_full_pipeline_permutation_v1",
        "permutation_unit": "training semantic claim",
        "selection_pipeline_repeated": True,
        "primary_endpoint": "fact_check held-out-fold accuracy",
        "primary_family": "two models x ID-only/mixed selection",
        "expected_shuffles_per_model": int(expected_shuffles),
        "models": models,
    }


def write_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 38 FEVER Full-Pipeline Permutation Null",
        "",
        "Each label permutation is applied at the training semantic-claim level and repeats",
        "the complete layer/classifier/regularization selection pipeline.",
        "",
        (
            "| model | protocol | layer/config | real CF | null mean | null 95% | "
            "exceed | p+1 | Holm p |"
        ),
        "| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for model in result["models"]:
        for protocol in model["protocols"]:
            endpoint = protocol["endpoints"]["cf_test_accuracy"]
            quantiles = endpoint["shuffle_quantiles"]
            lines.append(
                f"| {model['model_id']} | {protocol['selection_protocol']} | "
                f"L{protocol['selected_layer']} "
                f"`{json.dumps(protocol['selected_config'], sort_keys=True)}` | "
                f"{endpoint['real']:.3f} | {endpoint['shuffle_mean']:.3f} | "
                f"[{quantiles['q025']:.3f}, {quantiles['q975']:.3f}] | "
                f"{endpoint['exceedances']}/{endpoint['shuffle_count']} | "
                f"{endpoint['plus_one_monte_carlo_p']:.4f} | "
                f"{endpoint['holm_corrected_p']:.4f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_model_prefixes(values: Sequence[str]) -> Dict[str, str]:
    output: Dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--model-prefix must be MODEL_ID=FILE_PREFIX")
        model_id, prefix = value.split("=", 1)
        output[model_id] = prefix
    return output


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-dir", required=True)
    parser.add_argument("--model-prefix", action="append", required=True)
    parser.add_argument("--expected-shuffles", type=int, default=1000)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = aggregate_permutations(
        chunk_dir=Path(args.chunk_dir),
        model_prefixes=parse_model_prefixes(args.model_prefix),
        expected_shuffles=args.expected_shuffles,
    )
    write_json(result, Path(args.output_json))
    write_report(result, Path(args.report_md))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
