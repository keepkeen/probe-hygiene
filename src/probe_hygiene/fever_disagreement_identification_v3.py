"""Retrospective behavior-class-guided FEVER environment identification."""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from probe_hygiene.fever_probe_stability import validated_exports
from probe_hygiene.fever_selection_transport import read_json, sha256_file, write_json

PROTOCOL = "phase46_fever_disagreement_identification_v3"
SCHEMA_VERSION = 1
NET_BENEFIT_LAMBDAS = (0.5, 1.0, 2.0, 4.0)


def read_predictions(path: Path) -> Iterable[Dict[str, Any]]:
    """Read the Phase43 validated-export gzip JSONL schema."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def index_predictions(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Index candidate hard predictions, native truths, and the fixed ID winner."""
    points: Dict[Tuple[str, str, str], Dict[str, str]] = defaultdict(dict)
    truths: Dict[Tuple[str, str, str], str] = {}
    winners: Dict[Tuple[str, str, str], List[str]] = defaultdict(list)
    candidate_ids = set()
    for row in rows:
        key = (str(row["split"]), str(row["environment"]), str(row["semantic_id"]))
        candidate_id = str(row["candidate_id"])
        if candidate_id in points[key]:
            raise ValueError(f"Duplicate candidate prediction for {key}")
        points[key][candidate_id] = str(row["y_pred"])
        truth = str(row["y_true"])
        if key in truths and truths[key] != truth:
            raise ValueError(f"Inconsistent truth for {key}")
        truths[key] = truth
        candidate_ids.add(candidate_id)
        if bool(row["is_id_winner"]):
            winners[key].append(candidate_id)
    if not points:
        raise ValueError("No prediction rows")
    expected = set(candidate_ids)
    winner_ids = set()
    for key, predictions in points.items():
        if set(predictions) != expected:
            raise ValueError(f"Incomplete candidate coverage for {key}")
        if len(winners[key]) != 1:
            raise ValueError(f"Expected one ID winner prediction for {key}")
        winner_ids.add(winners[key][0])
    if len(winner_ids) != 1:
        raise ValueError(f"Expected one consistent ID winner, got {len(winner_ids)}")
    return {
        "points": dict(points),
        "truths": truths,
        "candidate_ids": sorted(candidate_ids),
        "winner_id": next(iter(winner_ids)),
    }


def candidate_accuracies(
    index: Mapping[str, Any], *, split: str, environments: Sequence[str]
) -> Dict[str, Dict[str, float]]:
    correct: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    totals: Dict[str, int] = defaultdict(int)
    requested = set(environments)
    for key, predictions in index["points"].items():
        row_split, environment, _ = key
        if row_split != split or environment not in requested:
            continue
        totals[environment] += 1
        truth = index["truths"][key]
        for candidate_id, prediction in predictions.items():
            correct[candidate_id][environment] += int(prediction == truth)
    missing = [environment for environment in environments if totals[environment] <= 0]
    if missing:
        raise ValueError(f"Missing accuracy environments: {missing}")
    return {
        candidate_id: {
            environment: correct[candidate_id][environment] / totals[environment]
            for environment in environments
        }
        for candidate_id in index["candidate_ids"]
    }


def behavior_classes(
    index: Mapping[str, Any],
    *,
    candidate_ids: Sequence[str],
    observed_environments: Sequence[str],
) -> List[List[str]]:
    """Group candidates by their exact observed inner-validation prediction vector."""
    candidates = sorted(set(candidate_ids))
    if not candidates:
        raise ValueError("Behavior classes require a nonempty candidate set")
    unknown = set(candidates) - set(index["candidate_ids"])
    if unknown:
        raise ValueError(f"Unknown candidates: {sorted(unknown)}")
    requested = set(observed_environments)
    keys = sorted(
        key for key in index["points"] if key[0] == "inner_validation" and key[1] in requested
    )
    observed = {key[1] for key in keys}
    missing = requested - observed
    if missing:
        raise ValueError(f"Missing observed inner-validation environments: {sorted(missing)}")
    if not keys:
        raise ValueError("No observed inner-validation predictions")
    grouped: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
    for candidate_id in candidates:
        signature = tuple(index["points"][key][candidate_id] for key in keys)
        grouped[signature].append(candidate_id)
    return sorted((sorted(members) for members in grouped.values()), key=lambda row: tuple(row))


def _class_weighted_ambiguity(
    predictions: Mapping[str, str], classes: Sequence[Sequence[str]]
) -> float:
    probabilities: Dict[str, float] = defaultdict(float)
    class_weight = 1.0 / len(classes)
    for members in classes:
        labels = {predictions[candidate_id] for candidate_id in members}
        label_weight = class_weight / len(labels)
        for label in labels:
            probabilities[label] += label_weight
    return 1.0 - sum(probability * probability for probability in probabilities.values())


def disagreement_score(
    index: Mapping[str, Any],
    *,
    candidate_ids: Sequence[str],
    observed_environments: Sequence[str],
    environment: str,
) -> float:
    """Score an unobserved environment with equal class/distinct-label weighting."""
    classes = behavior_classes(
        index,
        candidate_ids=candidate_ids,
        observed_environments=observed_environments,
    )
    values = [
        _class_weighted_ambiguity(predictions, classes)
        for key, predictions in index["points"].items()
        if key[0] == "inner_validation" and key[1] == environment
    ]
    if not values:
        raise ValueError(f"No inner-validation predictions for {environment}")
    return float(statistics.mean(values))


def update_set(
    candidate_ids: Sequence[str],
    *,
    accuracies: Mapping[str, Mapping[str, float]],
    environments: Sequence[str],
    epsilon: float,
) -> Dict[str, Any]:
    """Apply relative minimax regret and return the full candidate regret audit."""
    candidates = sorted(set(candidate_ids))
    if not candidates:
        raise ValueError("Minimax update requires candidates")
    if not environments:
        raise ValueError("Minimax update requires environments")
    if epsilon < 0:
        raise ValueError("epsilon must be nonnegative")
    best_by_environment = {
        environment: max(accuracies[candidate_id][environment] for candidate_id in candidates)
        for environment in environments
    }
    regrets = {
        candidate_id: max(
            best_by_environment[environment] - accuracies[candidate_id][environment]
            for environment in environments
        )
        for candidate_id in candidates
    }
    best_regret = min(regrets.values())
    retained = sorted(
        candidate_id
        for candidate_id, regret in regrets.items()
        if regret <= best_regret + epsilon + 1e-12
    )
    if not retained:
        retained = sorted(
            candidate_id for candidate_id, regret in regrets.items() if regret == best_regret
        )
    if not retained:
        raise AssertionError("Relative minimax update produced an empty set")
    return {
        "candidate_ids": retained,
        "candidate_regrets": regrets,
        "best_regret": best_regret,
    }


def tie_invariant_aurc(scores: Sequence[float], outcomes: Sequence[int]) -> float:
    """Discrete AURC, averaging over all orders within equal-score groups."""
    if len(scores) != len(outcomes) or not scores:
        raise ValueError("AURC requires equally sized nonempty score/outcome sequences")
    grouped: Dict[float, List[int]] = defaultdict(list)
    for score, outcome in zip(scores, outcomes):
        if int(outcome) not in (0, 1):
            raise ValueError("AURC outcomes must be binary")
        grouped[float(score)].append(int(outcome))
    area = 0.0
    accepted = 0
    errors = 0.0
    for score in sorted(grouped):
        group = grouped[score]
        group_errors = float(sum(group))
        for offset in range(1, len(group) + 1):
            expected_errors = errors + offset * group_errors / len(group)
            area += expected_errors / (accepted + offset)
        accepted += len(group)
        errors += group_errors
    return area / len(scores)


def _lambda_key(value: float) -> str:
    return str(int(value)) if value.is_integer() else str(value)


def evaluate_set(
    index: Mapping[str, Any],
    *,
    candidate_ids: Sequence[str],
    behavior_environments: Sequence[str],
    environments: Sequence[str],
) -> Dict[str, Any]:
    candidates = sorted(set(candidate_ids))
    if not candidates:
        raise ValueError("Evaluation requires the guaranteed-nonempty minimax set")
    classes = behavior_classes(
        index,
        candidate_ids=candidates,
        observed_environments=behavior_environments,
    )
    winner_id = str(index["winner_id"])
    point_count = stable_count = stable_errors = winner_errors = 0
    ambiguity_scores: List[float] = []
    winner_error_outcomes: List[int] = []
    requested = set(environments)
    for key, predictions in index["points"].items():
        if key[0] != "outer_test" or key[1] not in requested:
            continue
        point_count += 1
        truth = index["truths"][key]
        labels = {predictions[candidate_id] for candidate_id in candidates}
        if len(labels) == 1:
            stable_count += 1
            stable_errors += int(next(iter(labels)) != truth)
        winner_error = int(predictions[winner_id] != truth)
        winner_errors += winner_error
        winner_error_outcomes.append(winner_error)
        ambiguity_scores.append(_class_weighted_ambiguity(predictions, classes))
    if point_count == 0:
        raise ValueError("No outer-test evaluation points")
    stable_correct_mass = (stable_count - stable_errors) / point_count
    stable_error_mass = stable_errors / point_count
    return {
        "candidate_set_size": len(candidates),
        "behavior_class_count": len(classes),
        "point_count": point_count,
        "stable_coverage": stable_count / point_count,
        "stable_error": stable_errors / stable_count if stable_count else None,
        "stable_correct_mass": stable_correct_mass,
        "stable_error_mass": stable_error_mass,
        "winner_error": winner_errors / point_count,
        "mean_class_weighted_ambiguity": statistics.mean(ambiguity_scores),
        "ambiguity_aurc": tie_invariant_aurc(ambiguity_scores, winner_error_outcomes),
        "stable_net_benefit": {
            _lambda_key(value): stable_correct_mass - value * stable_error_mass
            for value in NET_BENEFIT_LAMBDAS
        },
    }


def _evaluated_update(
    index: Mapping[str, Any],
    update: Mapping[str, Any],
    *,
    behavior_environments: Sequence[str],
    test_environments: Sequence[str],
) -> Dict[str, Any]:
    return {
        "candidate_ids": list(update["candidate_ids"]),
        "candidate_regrets": dict(update["candidate_regrets"]),
        "best_regret": float(update["best_regret"]),
        **evaluate_set(
            index,
            candidate_ids=update["candidate_ids"],
            behavior_environments=behavior_environments,
            environments=test_environments,
        ),
    }


def _mean_optional(rows: Sequence[Mapping[str, Any]], metric: str) -> Optional[float]:
    values = [float(row[metric]) for row in rows if row[metric] is not None]
    return statistics.mean(values) if values else None


def _mean_evaluations(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    metrics = (
        "candidate_set_size",
        "behavior_class_count",
        "stable_coverage",
        "stable_error",
        "stable_correct_mass",
        "stable_error_mass",
        "winner_error",
        "mean_class_weighted_ambiguity",
        "ambiguity_aurc",
    )
    return {
        **{metric: _mean_optional(rows, metric) for metric in metrics},
        "stable_net_benefit": {
            _lambda_key(value): statistics.mean(
                float(row["stable_net_benefit"][_lambda_key(value)]) for row in rows
            )
            for value in NET_BENEFIT_LAMBDAS
        },
    }


def run_cell(index: Mapping[str, Any], config: Mapping[str, Any]) -> Dict[str, Any]:
    id_environment = str(config["id_environment"])
    pool = [str(value) for value in config["candidate_environment_pool"]]
    test_environments = [str(value) for value in config["retrospective_test_environments"]]
    fixed_order = [str(value) for value in config["fixed_environment_order"]]
    if len(pool) != len(set(pool)) or id_environment in pool:
        raise ValueError("Candidate environment pool must be unique and exclude the ID environment")
    maximum_steps = min(int(config["maximum_steps"]), len(pool))
    if maximum_steps <= 0:
        raise ValueError("maximum_steps must be positive")
    if len(fixed_order) < maximum_steps or not set(fixed_order[:maximum_steps]) <= set(pool):
        raise ValueError("fixed_environment_order does not cover the requested pool steps")
    epsilon = float(config["epsilon"])
    accuracies = candidate_accuracies(
        index, split="inner_validation", environments=[id_environment, *pool]
    )
    initial = list(index["candidate_ids"])

    selected: List[str] = []
    current = initial
    guided = []
    for step in range(1, maximum_steps + 1):
        observed = [id_environment, *selected]
        scores = {
            environment: disagreement_score(
                index,
                candidate_ids=current,
                observed_environments=observed,
                environment=environment,
            )
            for environment in pool
            if environment not in selected
        }
        chosen = max(scores, key=lambda environment: (scores[environment], environment))
        selected.append(chosen)
        observed = [id_environment, *selected]
        update = update_set(
            initial,
            accuracies=accuracies,
            environments=observed,
            epsilon=epsilon,
        )
        current = list(update["candidate_ids"])
        guided.append(
            {
                "step": step,
                "selected_environments": list(selected),
                "environment_disagreement_scores": scores,
                "chosen_disagreement": scores[chosen],
                **_evaluated_update(
                    index,
                    update,
                    behavior_environments=observed,
                    test_environments=test_environments,
                ),
            }
        )

    random_exact = []
    for step in range(1, maximum_steps + 1):
        rows = []
        for environments in itertools.combinations(pool, step):
            observed = [id_environment, *environments]
            update = update_set(
                initial,
                accuracies=accuracies,
                environments=observed,
                epsilon=epsilon,
            )
            rows.append(
                {
                    "selected_environments": list(environments),
                    **_evaluated_update(
                        index,
                        update,
                        behavior_environments=observed,
                        test_environments=test_environments,
                    ),
                }
            )
        random_exact.append(
            {
                "step": step,
                "combination_count": len(rows),
                "mean": _mean_evaluations(rows),
                "rows": rows,
            }
        )

    fixed = []
    for step in range(1, maximum_steps + 1):
        environments = fixed_order[:step]
        observed = [id_environment, *environments]
        update = update_set(
            initial,
            accuracies=accuracies,
            environments=observed,
            epsilon=epsilon,
        )
        fixed.append(
            {
                "step": step,
                "selected_environments": environments,
                **_evaluated_update(
                    index,
                    update,
                    behavior_environments=observed,
                    test_environments=test_environments,
                ),
            }
        )
    return {
        "initial": {
            "candidate_ids": initial,
            **evaluate_set(
                index,
                candidate_ids=initial,
                behavior_environments=[id_environment],
                environments=test_environments,
            ),
        },
        "guided": guided,
        "random_exact": random_exact,
        "fixed": fixed,
    }


def aggregate_cells(
    cells: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> Dict[str, Any]:
    if not cells:
        raise ValueError("Cannot aggregate zero cells")
    step_counts = {len(cell["result"]["guided"]) for cell in cells}
    if len(step_counts) != 1:
        raise ValueError("Cells have inconsistent guided step counts")
    maximum_steps = next(iter(step_counts))
    summary = []
    primary_wins = 0
    primary_wins_by_model: Dict[str, int] = defaultdict(int)
    aurc_improvements: List[float] = []
    secondary_wins = {_lambda_key(value): 0 for value in NET_BENEFIT_LAMBDAS}
    for step in range(1, maximum_steps + 1):
        guided = [cell["result"]["guided"][step - 1] for cell in cells]
        random = [cell["result"]["random_exact"][step - 1]["mean"] for cell in cells]
        fixed = [cell["result"]["fixed"][step - 1] for cell in cells]
        step_primary_wins = sum(
            float(guided_row["ambiguity_aurc"]) < float(random_row["ambiguity_aurc"])
            for guided_row, random_row in zip(guided, random)
        )
        primary_wins += step_primary_wins
        for cell, guided_row, random_row in zip(cells, guided, random):
            improvement = float(random_row["ambiguity_aurc"]) - float(
                guided_row["ambiguity_aurc"]
            )
            aurc_improvements.append(improvement)
            if improvement > 0.0:
                primary_wins_by_model[str(cell["model_id"])] += 1
        step_secondary_wins = {}
        for value in NET_BENEFIT_LAMBDAS:
            key = _lambda_key(value)
            wins = sum(
                float(guided_row["stable_net_benefit"][key])
                > float(random_row["stable_net_benefit"][key])
                for guided_row, random_row in zip(guided, random)
            )
            secondary_wins[key] += wins
            step_secondary_wins[key] = wins
        summary.append(
            {
                "step": step,
                "guided_mean_set_size": statistics.mean(
                    float(row["candidate_set_size"]) for row in guided
                ),
                "guided_mean_behavior_class_count": statistics.mean(
                    float(row["behavior_class_count"]) for row in guided
                ),
                "guided_mean_stable_coverage": statistics.mean(
                    float(row["stable_coverage"]) for row in guided
                ),
                "guided_mean_stable_error": _mean_optional(guided, "stable_error"),
                "guided_mean_ambiguity_aurc": statistics.mean(
                    float(row["ambiguity_aurc"]) for row in guided
                ),
                "random_mean_ambiguity_aurc": statistics.mean(
                    float(row["ambiguity_aurc"]) for row in random
                ),
                "fixed_mean_ambiguity_aurc": statistics.mean(
                    float(row["ambiguity_aurc"]) for row in fixed
                ),
                "guided_model_fold_wins_vs_random_mean_aurc": step_primary_wins,
                "guided_mean_stable_net_benefit": {
                    _lambda_key(value): statistics.mean(
                        float(row["stable_net_benefit"][_lambda_key(value)]) for row in guided
                    )
                    for value in NET_BENEFIT_LAMBDAS
                },
                "random_mean_stable_net_benefit": {
                    _lambda_key(value): statistics.mean(
                        float(row["stable_net_benefit"][_lambda_key(value)]) for row in random
                    )
                    for value in NET_BENEFIT_LAMBDAS
                },
                "guided_model_fold_wins_vs_random_mean_stable_net_benefit": (step_secondary_wins),
            }
        )
    gate_config = config["discovery_gate"]
    total_threshold = gate_config.get(
        "minimum_model_fold_step_wins_vs_random",
        gate_config.get("minimum_cell_step_wins_vs_random"),
    )
    if total_threshold is None:
        raise ValueError("Missing model-fold/step discovery-gate threshold")
    required_total = int(total_threshold)
    required_per_model = int(gate_config["minimum_wins_per_model"])
    required_mean_improvement = float(gate_config["minimum_mean_aurc_improvement"])
    observed_mean_improvement = statistics.mean(aurc_improvements)
    models = sorted({str(cell["model_id"]) for cell in cells})
    per_model_pass = all(
        primary_wins_by_model[model] >= required_per_model for model in models
    )
    gate_pass = (
        primary_wins >= required_total
        and per_model_pass
        and observed_mean_improvement >= required_mean_improvement
    )
    return {
        "summary": summary,
        "discovery_gate": {
            "status": "pass" if gate_pass else "fail",
            "model_fold_step_wins_vs_random": primary_wins,
            "required_model_fold_step_wins_vs_random": required_total,
            "model_fold_step_wins_vs_random_by_model": dict(primary_wins_by_model),
            "required_wins_per_model": required_per_model,
            "mean_random_minus_guided_aurc": observed_mean_improvement,
            "required_mean_random_minus_guided_aurc": required_mean_improvement,
            "primary_metric": "guided ambiguity_aurc < exact-random mean ambiguity_aurc",
            "secondary_metric": "stable net benefit by lambda (descriptive, not gating)",
            "secondary_model_fold_step_wins_vs_random": secondary_wins,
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
        cells.append(
            {
                "model_id": str(summary["model_id"]),
                "outer_test_fold": int(summary["outer_test_fold"]),
                "prediction_sha256": sha256_file(prediction_path),
                "result": run_cell(index_predictions(read_predictions(prediction_path)), config),
            }
        )
    return {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "status": "retrospective behavior-class-guided identification discovery",
        "claim_boundary": str(config["claim_boundary"]),
        "retrospective_claim_boundary": (
            "Uses previously observed Phase43 inner-validation and outer-test exports; "
            "it is not prospective environment selection, a confidence set, or a "
            "correctness certificate. Outer-test labels are used only for retrospective "
            "evaluation after each environment-selection path is fixed."
        ),
        "provenance": {
            "config": str(config_path),
            "config_sha256": sha256_file(config_path),
            "stability_config_sha256": sha256_file(stability_config_path),
        },
        "cells": cells,
        **aggregate_cells(cells, config),
    }


def _format_optional(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def write_report(result: Mapping[str, Any], path: Path) -> None:
    gate = result["discovery_gate"]
    lines = [
        "# Phase 46 FEVER Behavior-Class Disagreement Identification V3",
        "",
        f"Discovery gate: **{gate['status']}** "
        f"({gate['model_fold_step_wins_vs_random']} / "
        f"{gate['required_model_fold_step_wins_vs_random']} required model-fold/step wins).",
        f"Per-model wins: {gate['model_fold_step_wins_vs_random_by_model']}; "
        f"required per model: {gate['required_wins_per_model']}.",
        f"Mean random-minus-guided AURC: {gate['mean_random_minus_guided_aurc']:.4f}; "
        f"required: {gate['required_mean_random_minus_guided_aurc']:.4f}.",
        "",
        str(result["retrospective_claim_boundary"]),
        "",
        f"Configured claim boundary: {result['claim_boundary']}",
        "",
        "| environments | guided set | behavior classes | coverage | stable error | "
        "guided AURC | random AURC | fixed AURC | AURC wins | guided NB (lambda=2) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["summary"]:
        lines.append(
            f"| {row['step']} | {row['guided_mean_set_size']:.2f} | "
            f"{row['guided_mean_behavior_class_count']:.2f} | "
            f"{row['guided_mean_stable_coverage']:.3f} | "
            f"{_format_optional(row['guided_mean_stable_error'])} | "
            f"{row['guided_mean_ambiguity_aurc']:.3f} | "
            f"{row['random_mean_ambiguity_aurc']:.3f} | "
            f"{row['fixed_mean_ambiguity_aurc']:.3f} | "
            f"{row['guided_model_fold_wins_vs_random_mean_aurc']} | "
            f"{row['guided_mean_stable_net_benefit']['2']:.3f} |"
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
