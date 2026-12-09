"""Retrospective disagreement-guided FEVER prompt-environment identification."""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from probe_hygiene.fever_probe_stability import validated_exports
from probe_hygiene.fever_selection_transport import read_json, sha256_file, write_json

PROTOCOL = "phase44_fever_disagreement_identification_v2"
SCHEMA_VERSION = 1


def read_predictions(path: Path) -> Iterable[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def index_predictions(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    points: Dict[tuple[str, str, str], Dict[str, str]] = defaultdict(dict)
    truths: Dict[tuple[str, str, str], str] = {}
    winner_ids = set()
    candidate_ids = set()
    for row in rows:
        key = (str(row["split"]), str(row["environment"]), str(row["semantic_id"]))
        candidate_id = str(row["candidate_id"])
        prediction = str(row["y_pred"])
        truth = str(row["y_true"])
        if candidate_id in points[key]:
            raise ValueError(f"Duplicate candidate prediction for {key}")
        points[key][candidate_id] = prediction
        if key in truths and truths[key] != truth:
            raise ValueError(f"Inconsistent truth for {key}")
        truths[key] = truth
        candidate_ids.add(candidate_id)
        if bool(row["is_id_winner"]):
            winner_ids.add(candidate_id)
    if len(winner_ids) != 1:
        raise ValueError(f"Expected exactly one ID winner, got {len(winner_ids)}")
    expected = set(candidate_ids)
    for key, predictions in points.items():
        if set(predictions) != expected:
            raise ValueError(f"Incomplete candidate coverage for {key}")
    return {
        "points": points,
        "truths": truths,
        "candidate_ids": sorted(candidate_ids),
        "winner_id": next(iter(winner_ids)),
    }


def candidate_accuracies(
    index: Mapping[str, Any], *, split: str, environments: Sequence[str]
) -> Dict[str, Dict[str, float]]:
    correct: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    totals: Dict[str, int] = defaultdict(int)
    for key, predictions in index["points"].items():
        row_split, environment, _ = key
        if row_split != split or environment not in environments:
            continue
        totals[environment] += 1
        truth = index["truths"][key]
        for candidate_id, prediction in predictions.items():
            correct[candidate_id][environment] += int(prediction == truth)
    if any(totals[environment] <= 0 for environment in environments):
        raise ValueError("Missing accuracy environment")
    return {
        candidate_id: {
            environment: correct[candidate_id][environment] / totals[environment]
            for environment in environments
        }
        for candidate_id in index["candidate_ids"]
    }


def disagreement_score(
    index: Mapping[str, Any], *, candidate_ids: Sequence[str], environment: str
) -> float:
    candidate_set = set(candidate_ids)
    if len(candidate_set) <= 1:
        return 0.0
    values = []
    denominator = len(candidate_set) * (len(candidate_set) - 1) / 2
    for key, predictions in index["points"].items():
        if key[0] != "inner_validation" or key[1] != environment:
            continue
        counts: Dict[str, int] = defaultdict(int)
        for candidate_id in candidate_set:
            counts[predictions[candidate_id]] += 1
        disagreeing = sum(
            left * right
            for (_, left), (_, right) in itertools.combinations(counts.items(), 2)
        )
        values.append(disagreeing / denominator)
    if not values:
        raise ValueError(f"No validation predictions for {environment}")
    return float(statistics.mean(values))


def update_set(
    candidate_ids: Sequence[str],
    *,
    accuracies: Mapping[str, Mapping[str, float]],
    environments: Sequence[str],
    epsilon: float,
) -> list[str]:
    best_by_environment = {
        environment: max(
            accuracies[candidate_id][environment] for candidate_id in candidate_ids
        )
        for environment in environments
    }
    return sorted(
        candidate_id
        for candidate_id in candidate_ids
        if all(
            best_by_environment[environment]
            - accuracies[candidate_id][environment]
            <= epsilon + 1e-12
            for environment in environments
        )
    )


def evaluate_set(
    index: Mapping[str, Any], *, candidate_ids: Sequence[str], environments: Sequence[str]
) -> Dict[str, Any]:
    candidate_set = set(candidate_ids)
    winner_id = str(index["winner_id"])
    if winner_id not in index["candidate_ids"]:
        raise ValueError("Missing winner prediction")
    point_count = stable_count = stable_errors = winner_errors = majority_errors = 0
    majority_count = 0
    for key, predictions in index["points"].items():
        if key[0] != "outer_test" or key[1] not in environments:
            continue
        point_count += 1
        truth = index["truths"][key]
        if candidate_set:
            selected = [predictions[candidate_id] for candidate_id in candidate_set]
            labels = set(selected)
            if len(labels) == 1:
                stable_count += 1
                stable_errors += int(selected[0] != truth)
            counts: Dict[str, int] = defaultdict(int)
            for prediction in selected:
                counts[prediction] += 1
            ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            if len(ordered) == 1 or ordered[0][1] > ordered[1][1]:
                majority_count += 1
                majority_errors += int(ordered[0][0] != truth)
        winner_errors += int(predictions[winner_id] != truth)
    if point_count == 0:
        raise ValueError("No outer-test evaluation points")
    coverage = stable_count / point_count
    stable_error = stable_errors / stable_count if stable_count else None
    return {
        "candidate_set_size": len(candidate_set),
        "point_count": point_count,
        "stable_coverage": coverage,
        "stable_error": stable_error,
        "stable_correct_mass": (stable_count - stable_errors) / point_count,
        "stable_net_benefit": (stable_count - 2 * stable_errors) / point_count,
        "winner_error": winner_errors / point_count,
        "majority_coverage": majority_count / point_count,
        "majority_error": majority_errors / majority_count if majority_count else None,
    }


def run_cell(index: Mapping[str, Any], config: Mapping[str, Any]) -> Dict[str, Any]:
    id_environment = str(config["id_environment"])
    pool = [str(value) for value in config["candidate_environment_pool"]]
    test_environments = [str(value) for value in config["retrospective_test_environments"]]
    epsilon = float(config["epsilon"])
    accuracies = candidate_accuracies(
        index, split="inner_validation", environments=[id_environment, *pool]
    )
    initial = list(index["candidate_ids"])
    maximum_steps = min(int(config["maximum_steps"]), len(pool))
    selected = []
    current = initial
    guided = []
    for step in range(1, maximum_steps + 1):
        scores = {
            environment: disagreement_score(
                index, candidate_ids=current, environment=environment
            )
            for environment in pool
            if environment not in selected
        }
        chosen = max(scores, key=lambda environment: (scores[environment], environment))
        selected.append(chosen)
        current = update_set(
            initial,
            accuracies=accuracies,
            environments=[id_environment, *selected],
            epsilon=epsilon,
        )
        guided.append(
            {
                "step": step,
                "selected_environments": list(selected),
                "chosen_disagreement": scores[chosen],
                **evaluate_set(index, candidate_ids=current, environments=test_environments),
            }
        )
    random_exact = []
    for step in range(1, maximum_steps + 1):
        rows = []
        for environments in itertools.combinations(pool, step):
            candidate_set = update_set(
                initial,
                accuracies=accuracies,
                environments=[id_environment, *environments],
                epsilon=epsilon,
            )
            rows.append(
                {
                    "selected_environments": list(environments),
                    **evaluate_set(
                        index, candidate_ids=candidate_set, environments=test_environments
                    ),
                }
            )
        metrics = [
            "candidate_set_size",
            "stable_coverage",
            "stable_error",
            "stable_correct_mass",
            "stable_net_benefit",
        ]
        random_exact.append(
            {
                "step": step,
                "combination_count": len(rows),
                "mean": {
                    metric: statistics.mean(
                        float(row[metric]) for row in rows if row[metric] is not None
                    )
                    for metric in metrics
                },
                "rows": rows,
            }
        )
    fixed_order = [str(value) for value in config["fixed_environment_order"]]
    fixed = []
    for step in range(1, maximum_steps + 1):
        environments = fixed_order[:step]
        candidate_set = update_set(
            initial,
            accuracies=accuracies,
            environments=[id_environment, *environments],
            epsilon=epsilon,
        )
        fixed.append(
            {
                "step": step,
                "selected_environments": environments,
                **evaluate_set(index, candidate_ids=candidate_set, environments=test_environments),
            }
        )
    return {
        "initial": evaluate_set(
            index, candidate_ids=initial, environments=test_environments
        ),
        "guided": guided,
        "random_exact": random_exact,
        "fixed": fixed,
    }


def aggregate_cells(
    cells: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> Dict[str, Any]:
    maximum_steps = int(config["maximum_steps"])
    summary = []
    wins = 0
    for step in range(1, maximum_steps + 1):
        guided = [row["result"]["guided"][step - 1] for row in cells]
        random = [row["result"]["random_exact"][step - 1]["mean"] for row in cells]
        fixed = [row["result"]["fixed"][step - 1] for row in cells]
        step_wins = sum(
            float(g["stable_net_benefit"]) > float(r["stable_net_benefit"])
            for g, r in zip(guided, random)
        )
        wins += step_wins
        summary.append(
            {
                "step": step,
                "guided_mean_set_size": statistics.mean(
                    float(row["candidate_set_size"]) for row in guided
                ),
                "guided_mean_stable_coverage": statistics.mean(
                    float(row["stable_coverage"]) for row in guided
                ),
                "guided_mean_stable_error": statistics.mean(
                    float(row["stable_error"]) for row in guided if row["stable_error"] is not None
                ),
                "guided_mean_stable_net_benefit": statistics.mean(
                    float(row["stable_net_benefit"]) for row in guided
                ),
                "random_mean_stable_net_benefit": statistics.mean(
                    float(row["stable_net_benefit"]) for row in random
                ),
                "fixed_mean_stable_net_benefit": statistics.mean(
                    float(row["stable_net_benefit"]) for row in fixed
                ),
                "guided_cell_wins_vs_random_mean": step_wins,
            }
        )
    required = int(config["discovery_gate"]["minimum_cell_step_wins_vs_random"])
    return {
        "summary": summary,
        "discovery_gate": {
            "status": "pass" if wins >= required else "fail",
            "cell_step_wins_vs_random": wins,
            "required_cell_step_wins_vs_random": required,
            "primary_metric": "stable_net_benefit = stable correct mass - stable error mass",
        },
    }


def run_analysis(
    *, config: Mapping[str, Any], config_path: Path, base_dir: Path, summary_dir: Path
) -> Dict[str, Any]:
    stability_config_path = base_dir / str(config["stability_config"])
    stability_config = read_json(stability_config_path)
    exports = validated_exports(
        config=stability_config,
        config_path=stability_config_path,
        base_dir=base_dir,
        summary_paths=sorted(summary_dir.glob("*.summary.json")),
    )
    cells = []
    for summary, prediction_path in exports:
        result = run_cell(index_predictions(read_predictions(prediction_path)), config)
        cells.append(
            {
                "model_id": str(summary["model_id"]),
                "outer_test_fold": int(summary["outer_test_fold"]),
                "prediction_sha256": sha256_file(prediction_path),
                "result": result,
            }
        )
    aggregate = aggregate_cells(cells, config)
    return {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "status": "retrospective disagreement-guided identification discovery",
        "claim_boundary": config["claim_boundary"],
        "provenance": {
            "config": str(config_path),
            "config_sha256": sha256_file(config_path),
            "stability_config_sha256": sha256_file(stability_config_path),
        },
        "cells": cells,
        **aggregate,
    }


def write_report(result: Mapping[str, Any], path: Path) -> None:
    gate = result["discovery_gate"]
    lines = [
        "# Phase 44 FEVER Disagreement-Guided Identification",
        "",
        f"Discovery gate: **{gate['status']}** ({gate['cell_step_wins_vs_random']} / "
        f"{gate['required_cell_step_wins_vs_random']} required cell-step wins).",
        "",
        "This reuses inspected Phase 38 templates and is retrospective discovery, not a",
        "prospective environment-selection result.",
        "",
        "| environments | guided set | guided coverage | guided error | guided net | "
        "random net | fixed net | wins |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["summary"]:
        lines.append(
            f"| {row['step']} | {row['guided_mean_set_size']:.2f} | "
            f"{row['guided_mean_stable_coverage']:.3f} | {row['guided_mean_stable_error']:.3f} | "
            f"{row['guided_mean_stable_net_benefit']:.3f} | "
            f"{row['random_mean_stable_net_benefit']:.3f} | "
            f"{row['fixed_mean_stable_net_benefit']:.3f} | "
            f"{row['guided_cell_wins_vs_random_mean']} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--summary-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    config = read_json(args.config)
    if config.get("protocol") != PROTOCOL:
        raise ValueError(f"Expected protocol {PROTOCOL}")
    result = run_analysis(
        config=config,
        config_path=args.config,
        base_dir=args.base_dir,
        summary_dir=args.summary_dir,
    )
    write_json(result, args.output)
    write_report(result, args.report)
    print(json.dumps(result["discovery_gate"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
