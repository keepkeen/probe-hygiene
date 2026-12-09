"""Build finite-sample outer confidence supersets for FEVER probe configurations."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from probe_hygiene.fever_probe_multiplicity import _candidate_key
from probe_hygiene.fever_selection_transport import (
    load_factorial_landscapes,
    read_json,
    sha256_file,
    validate_exclusion_provenance,
    write_json,
)
from probe_hygiene.probe import read_jsonl

PROTOCOL = "phase44_fever_probe_confidence_superset_v1"
SCHEMA_VERSION = 1


def cluster_sizes_by_fold(
    rows: Sequence[Mapping[str, Any]], folds: Sequence[int]
) -> Dict[int, list[int]]:
    semantic: Dict[str, tuple[int, str]] = {}
    for row in rows:
        semantic_id = str(row["semantic_id"])
        value = (int(row["semantic_fold"]), str(row["page_component"]))
        if semantic_id in semantic and semantic[semantic_id] != value:
            raise ValueError(f"Inconsistent component assignment for {semantic_id}")
        semantic[semantic_id] = value
    output: Dict[int, list[int]] = {}
    for fold in folds:
        counts = Counter(component for assigned, component in semantic.values() if assigned == fold)
        if not counts:
            raise ValueError(f"No validation clusters for fold {fold}")
        output[int(fold)] = sorted(counts.values(), reverse=True)
    return output


def simultaneous_cluster_hoeffding_halfwidth(
    cluster_sizes: Sequence[int], *, comparisons: int, alpha: float
) -> float:
    """One-sided familywise half-width for paired accuracy differences.

    The bound treats page components as independent clusters and allows arbitrary dependence
    within each component. Each paired correctness difference lies in [-1, 1].
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    if comparisons <= 0:
        return 0.0
    if not cluster_sizes or any(int(size) <= 0 for size in cluster_sizes):
        raise ValueError("cluster sizes must be positive")
    n = float(sum(int(size) for size in cluster_sizes))
    squared_mass = float(sum(int(size) ** 2 for size in cluster_sizes))
    return math.sqrt(2.0 * squared_mass / (n * n) * math.log(comparisons / alpha))


def outer_confidence_superset(
    candidates: Sequence[Mapping[str, Any]],
    *,
    environment: str,
    epsilon: float,
    halfwidth: float,
) -> list[Mapping[str, Any]]:
    """Return a simultaneous outer superset of epsilon-optimal configurations."""
    if not candidates:
        raise ValueError("candidate family is empty")
    if epsilon < 0.0 or halfwidth < 0.0:
        raise ValueError("epsilon and halfwidth must be nonnegative")
    scores = [float(row["validation_accuracy"][environment]) for row in candidates]
    best = max(scores)
    return [
        row
        for row, score in zip(candidates, scores)
        if best - score <= float(epsilon) + float(halfwidth) + 1e-12
    ]


def build_analysis(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    base_dir: Path,
) -> Dict[str, Any]:
    source_path = base_dir / str(config["source_factorial"])
    convergence_path = base_dir / str(config["source_factorial_convergence"])
    component_path = base_dir / str(config["page_component_manifest"])
    factorial = read_json(source_path)
    convergence = read_json(convergence_path)
    validate_exclusion_provenance(config, convergence)
    landscapes = load_factorial_landscapes(factorial, config)
    fold_sizes = cluster_sizes_by_fold(read_jsonl(component_path), config["outer_folds"])
    id_environment = str(config["id_environment"])
    alpha = float(config["familywise_alpha"])
    epsilon = float(config["epsilon"])
    events = []
    for landscape in landscapes:
        candidates = list(landscape["candidates"])
        fold = int(landscape["outer_test_fold"])
        comparisons = len(candidates) * (len(candidates) - 1)
        halfwidth = simultaneous_cluster_hoeffding_halfwidth(
            fold_sizes[fold], comparisons=comparisons, alpha=alpha
        )
        confidence_set = outer_confidence_superset(
            candidates,
            environment=id_environment,
            epsilon=epsilon,
            halfwidth=halfwidth,
        )
        empirical_set = outer_confidence_superset(
            candidates,
            environment=id_environment,
            epsilon=epsilon,
            halfwidth=0.0,
        )
        scores = [float(row["validation_accuracy"][id_environment]) for row in candidates]
        events.append(
            {
                "model_id": str(landscape["model_id"]),
                "outer_test_fold": fold,
                "candidate_count": len(candidates),
                "ordered_pair_comparison_count": comparisons,
                "validation_item_count": sum(fold_sizes[fold]),
                "validation_cluster_count": len(fold_sizes[fold]),
                "largest_cluster_size": max(fold_sizes[fold]),
                "effective_cluster_sample_size": (
                    sum(fold_sizes[fold]) ** 2
                    / sum(size * size for size in fold_sizes[fold])
                ),
                "familywise_alpha": alpha,
                "epsilon": epsilon,
                "simultaneous_halfwidth": halfwidth,
                "empirical_best_accuracy": max(scores),
                "empirical_set_size": len(empirical_set),
                "confidence_superset_size": len(confidence_set),
                "confidence_superset_fraction": len(confidence_set) / len(candidates),
                "confidence_superset_candidate_keys": sorted(
                    _candidate_key(row) for row in confidence_set
                ),
            }
        )
    maximum_size = int(config["practical_gate"]["maximum_cell_set_size"])
    maximum_median_fraction = float(
        config["practical_gate"]["maximum_median_set_fraction_per_model"]
    )
    model_summaries = []
    for model_id in config["models"]:
        cells = [row for row in events if row["model_id"] == model_id]
        model_summaries.append(
            {
                "model_id": model_id,
                "median_confidence_superset_size": statistics.median(
                    row["confidence_superset_size"] for row in cells
                ),
                "maximum_confidence_superset_size": max(
                    row["confidence_superset_size"] for row in cells
                ),
                "median_confidence_superset_fraction": statistics.median(
                    row["confidence_superset_fraction"] for row in cells
                ),
                "median_simultaneous_halfwidth": statistics.median(
                    row["simultaneous_halfwidth"] for row in cells
                ),
            }
        )
    gate_pass = all(
        row["maximum_confidence_superset_size"] <= maximum_size
        and row["median_confidence_superset_fraction"] <= maximum_median_fraction
        for row in model_summaries
    )
    return {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "status": "finite-sample simultaneous outer-confidence-superset audit",
        "claim_boundary": config["claim_boundary"],
        "assumptions": [
            "the fixed candidate grid is independent of each inner validation fold",
            "page components are independent; dependence within a component is unrestricted",
            "the guarantee covers only the declared candidate family and ID environment",
        ],
        "provenance": {
            "config": str(config_path),
            "config_sha256": sha256_file(config_path),
            "source_factorial_sha256": sha256_file(source_path),
            "source_factorial_convergence_sha256": sha256_file(convergence_path),
            "page_component_manifest_sha256": sha256_file(component_path),
        },
        "events": events,
        "model_summaries": model_summaries,
        "practical_gate": {
            "status": "pass" if gate_pass else "fail",
            "maximum_cell_set_size": maximum_size,
            "maximum_median_set_fraction_per_model": maximum_median_fraction,
            "next_step": (
                "refit the certified supersets for pointwise risk-coverage analysis"
                if gate_pass
                else "the finite-sample bound is too conservative; do not claim a practical PSC"
            ),
        },
    }


def write_report(result: Mapping[str, Any], path: Path) -> None:
    lines = [
        "# Phase 44 FEVER Simultaneous Confidence Superset",
        "",
        f"Practical-size gate: **{result['practical_gate']['status']}**.",
        "",
        "This is a one-sided familywise Hoeffding outer superset over all ordered candidate",
        "pairs, clustered by evidence-page component. It is finite-sample under the stated",
        "cluster-independence assumption, but it does not certify correctness or future shifts.",
        "",
        "| model | median set | max set | median fraction | median half-width |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in result["model_summaries"]:
        lines.append(
            f"| {row['model_id']} | {row['median_confidence_superset_size']:.1f} | "
            f"{row['maximum_confidence_superset_size']} | "
            f"{row['median_confidence_superset_fraction']:.3f} | "
            f"{row['median_simultaneous_halfwidth']:.3f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    config = read_json(args.config)
    if config.get("protocol") != PROTOCOL:
        raise ValueError(f"Expected protocol {PROTOCOL}")
    result = build_analysis(config=config, config_path=args.config, base_dir=args.base_dir)
    write_json(result, args.output)
    write_report(result, args.report)
    print(json.dumps(result["practical_gate"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
