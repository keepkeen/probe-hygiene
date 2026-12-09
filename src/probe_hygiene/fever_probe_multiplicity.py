"""Retrospective aggregate-only FEVER probe-multiplicity discovery audit."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.fever_selection_transport import (
    load_factorial_landscapes,
    read_json,
    sha256_file,
    validate_exclusion_provenance,
    write_json,
)

PROTOCOL = "phase43_fever_probe_multiplicity_discovery_v1"
SCHEMA_VERSION = 1


def _candidate_identity(candidate: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "representation": str(candidate.get("representation", "last_prompt_token")),
        "layer": int(candidate["layer"]),
        "config": dict(candidate["config"]),
    }


def _candidate_key(candidate: Mapping[str, Any]) -> str:
    return json.dumps(
        _candidate_identity(candidate),
        sort_keys=True,
        separators=(",", ":"),
    )


def _objective(candidate: Mapping[str, Any], environments: Sequence[str]) -> float:
    if not environments:
        raise ValueError("At least one identification environment is required")
    return float(
        np.mean(
            [float(candidate["validation_accuracy"][environment]) for environment in environments]
        )
    )


def admissible_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    identification_environments: Sequence[str],
    epsilon: float,
) -> Tuple[List[Mapping[str, Any]], float]:
    """Return the fixed-tolerance near-optimal set, without confidence-set semantics."""
    if not candidates:
        raise ValueError("Cannot construct an admissible set from an empty candidate family")
    if epsilon < 0.0:
        raise ValueError("epsilon must be nonnegative")
    scores = [_objective(candidate, identification_environments) for candidate in candidates]
    best = max(scores)
    tolerance = 1e-12
    selected = [
        candidate
        for candidate, score in zip(candidates, scores)
        if best - score <= float(epsilon) + tolerance
    ]
    return selected, float(best)


def _entropy(values: Iterable[str]) -> Optional[float]:
    counts = Counter(values)
    if len(counts) <= 1:
        return 0.0 if counts else None
    probabilities = np.asarray(list(counts.values()), dtype=np.float64)
    probabilities /= probabilities.sum()
    return float(-np.sum(probabilities * np.log(probabilities)) / math.log(len(counts)))


def _composition(candidates: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    representations = [str(row.get("representation", "last_prompt_token")) for row in candidates]
    layers = [str(int(row["layer"])) for row in candidates]
    classifiers = [str(row["config"]["classifier"]) for row in candidates]
    return {
        "representations": dict(sorted(Counter(representations).items())),
        "layers": dict(sorted(Counter(layers).items(), key=lambda item: int(item[0]))),
        "classifiers": dict(sorted(Counter(classifiers).items())),
        "grid_frequency_entropy": {
            "representation": _entropy(representations),
            "layer": _entropy(layers),
            "classifier": _entropy(classifiers),
        },
    }


def _candidate_scopes(
    candidates: Sequence[Mapping[str, Any]],
) -> List[Tuple[str, List[Mapping[str, Any]]]]:
    scopes: List[Tuple[str, List[Mapping[str, Any]]]] = [("all_candidates", list(candidates))]
    representations = sorted(
        {str(candidate.get("representation", "last_prompt_token")) for candidate in candidates}
    )
    for representation in representations:
        scopes.append(
            (
                f"readout:{representation}",
                [
                    candidate
                    for candidate in candidates
                    if str(candidate.get("representation", "last_prompt_token")) == representation
                ],
            )
        )
    return scopes


def build_events(
    landscapes: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> List[Dict[str, Any]]:
    environments = [str(value) for value in config["environments"]]
    id_environment = str(config["id_environment"])
    shifts = [environment for environment in environments if environment != id_environment]
    epsilons = [float(value) for value in config["epsilons"]]
    events: List[Dict[str, Any]] = []

    for landscape in landscapes:
        candidates = list(landscape["candidates"])
        for scope, scoped_candidates in _candidate_scopes(candidates):
            for shift_count in range(len(shifts) + 1):
                for selected_shifts in itertools.combinations(shifts, shift_count):
                    identification = [id_environment, *selected_shifts]
                    heldout = [
                        environment for environment in shifts if environment not in selected_shifts
                    ]
                    for epsilon in epsilons:
                        admissible, best = admissible_candidates(
                            scoped_candidates,
                            identification_environments=identification,
                            epsilon=epsilon,
                        )
                        objective_scores = sorted(
                            (
                                _objective(candidate, identification)
                                for candidate in scoped_candidates
                            ),
                            reverse=True,
                        )
                        top2_gap = (
                            float(objective_scores[0] - objective_scores[1])
                            if len(objective_scores) > 1
                            else None
                        )
                        heldout_rows = []
                        for environment in heldout:
                            values = [
                                float(candidate["validation_accuracy"][environment])
                                for candidate in admissible
                            ]
                            all_values = [
                                float(candidate["validation_accuracy"][environment])
                                for candidate in scoped_candidates
                            ]
                            winner = max(
                                admissible,
                                key=lambda candidate: (
                                    _objective(candidate, identification),
                                    _candidate_key(candidate),
                                ),
                            )
                            winner_value = float(winner["validation_accuracy"][environment])
                            heldout_rows.append(
                                {
                                    "environment": environment,
                                    "minimum_accuracy": float(min(values)),
                                    "maximum_accuracy": float(max(values)),
                                    "accuracy_diameter": float(max(values) - min(values)),
                                    "accuracy_sd": float(np.std(values, ddof=0)),
                                    "winner_accuracy": winner_value,
                                    "winner_regret_to_scope_oracle": float(
                                        max(all_values) - winner_value
                                    ),
                                }
                            )
                        events.append(
                            {
                                "model_id": str(landscape["model_id"]),
                                "outer_test_fold": int(landscape["outer_test_fold"]),
                                "scope": scope,
                                "identification_environments": identification,
                                "identification_shift_count": shift_count,
                                "epsilon": epsilon,
                                "candidate_count": len(scoped_candidates),
                                "admissible_set_size": len(admissible),
                                "admissible_fraction": len(admissible) / len(scoped_candidates),
                                "best_objective": best,
                                "top2_objective_gap": top2_gap,
                                "admissible_candidate_keys": sorted(
                                    _candidate_key(candidate) for candidate in admissible
                                ),
                                "composition": _composition(admissible),
                                "heldout": heldout_rows,
                            }
                        )
    return events


def _jaccard(left: Sequence[str], right: Sequence[str]) -> float:
    left_set, right_set = set(left), set(right)
    union = left_set | right_set
    return float(len(left_set & right_set) / len(union)) if union else 1.0


def cross_fold_overlap(events: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = {}
    for event in events:
        key = (
            event["model_id"],
            event["scope"],
            tuple(event["identification_environments"]),
            float(event["epsilon"]),
        )
        grouped.setdefault(key, []).append(event)
    output = []
    for key, rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        overlaps = [
            _jaccard(left["admissible_candidate_keys"], right["admissible_candidate_keys"])
            for left, right in itertools.combinations(rows, 2)
        ]
        if not overlaps:
            continue
        output.append(
            {
                "model_id": key[0],
                "scope": key[1],
                "identification_environments": list(key[2]),
                "epsilon": key[3],
                "fold_pair_count": len(overlaps),
                "mean_jaccard": float(np.mean(overlaps)),
                "minimum_jaccard": float(min(overlaps)),
            }
        )
    return output


def summarize_events(events: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, int, float], List[Mapping[str, Any]]] = {}
    for event in events:
        key = (
            str(event["model_id"]),
            str(event["scope"]),
            int(event["identification_shift_count"]),
            float(event["epsilon"]),
        )
        grouped.setdefault(key, []).append(event)
    output = []
    for key, rows in sorted(grouped.items()):
        diameters = [
            float(heldout["accuracy_diameter"]) for row in rows for heldout in row["heldout"]
        ]
        regrets = [
            float(heldout["winner_regret_to_scope_oracle"])
            for row in rows
            for heldout in row["heldout"]
        ]
        sizes = [int(row["admissible_set_size"]) for row in rows]
        output.append(
            {
                "model_id": key[0],
                "scope": key[1],
                "identification_shift_count": key[2],
                "epsilon": key[3],
                "event_count": len(rows),
                "non_singleton_rate": float(np.mean([size > 1 for size in sizes])),
                "median_set_size": float(statistics.median(sizes)),
                "maximum_set_size": max(sizes),
                "heldout_environment_count": len(diameters),
                "median_heldout_accuracy_diameter": (
                    float(statistics.median(diameters)) if diameters else None
                ),
                "maximum_heldout_accuracy_diameter": max(diameters) if diameters else None,
                "median_winner_regret": float(statistics.median(regrets)) if regrets else None,
            }
        )
    return output


def evaluate_gate(events: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> Dict[str, Any]:
    gate = config["discovery_gate"]
    epsilon = float(gate["epsilon"])
    diameter_threshold = float(gate["heldout_accuracy_diameter"])
    primary = [
        event
        for event in events
        if event["scope"] == "all_candidates"
        and int(event["identification_shift_count"]) == 0
        and float(event["epsilon"]) == epsilon
    ]
    cell_count = len(primary)
    non_singleton = sum(int(event["admissible_set_size"]) > 1 for event in primary)
    large_diameter = sum(
        max(
            (float(row["accuracy_diameter"]) for row in event["heldout"]),
            default=0.0,
        )
        >= diameter_threshold
        for event in primary
    )
    required = int(gate["minimum_model_fold_cells"])
    passed = cell_count > 0 and non_singleton >= required and large_diameter >= required
    return {
        "status": "pass" if passed else "fail",
        "meaning": "aggregate multiplicity feasibility only; not pointwise PSC validation",
        "primary_cell_count": cell_count,
        "required_model_fold_cells": required,
        "non_singleton_cell_count": non_singleton,
        "large_heldout_diameter_cell_count": large_diameter,
        "epsilon": epsilon,
        "heldout_accuracy_diameter": diameter_threshold,
        "next_step": (
            "recover frozen activations and freeze all-candidate refit/export protocol"
            if passed
            else "stop PSC pivot; retain the result as retrospective multiplicity evidence"
        ),
    }


def build_audit(config: Mapping[str, Any], config_path: Path) -> Dict[str, Any]:
    source_path = Path(config["source_factorial"])
    convergence_path = Path(config["source_factorial_convergence"])
    factorial = read_json(source_path)
    convergence = read_json(convergence_path)
    validate_exclusion_provenance(config, convergence)
    landscapes = load_factorial_landscapes(factorial, config)
    events = build_events(landscapes, config)
    return {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "status": "retrospective aggregate-only discovery analysis",
        "claim_boundary": config["claim_boundary"],
        "provenance": {
            "config": str(config_path),
            "config_sha256": sha256_file(config_path),
            "source_factorial": str(source_path),
            "source_factorial_sha256": sha256_file(source_path),
            "source_factorial_convergence": str(convergence_path),
            "source_factorial_convergence_sha256": sha256_file(convergence_path),
        },
        "coverage": {
            "landscape_count": len(landscapes),
            "event_count": len(events),
            "models": sorted({str(row["model_id"]) for row in landscapes}),
            "candidate_counts": sorted({len(row["candidates"]) for row in landscapes}),
        },
        "discovery_gate": evaluate_gate(events, config),
        "summary": summarize_events(events),
        "cross_fold_overlap": cross_fold_overlap(events),
        "events": events,
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "--"
    return f"{float(value):.{digits}f}"


def write_markdown(result: Mapping[str, Any], path: Path) -> None:
    gate = result["discovery_gate"]
    lines = [
        "# Phase 43 FEVER Probe-Multiplicity Discovery Pilot",
        "",
        "Status: **retrospective aggregate-only discovery analysis**. Fixed-tolerance sets are",
        "descriptive near-optimal sets, not post-selection confidence sets or pointwise",
        "certificates. Held-out environments below were not used to construct each set, but all",
        "four environments were available before this analysis and are not prospective tests.",
        "",
        "## Discovery gate",
        "",
        f"- Status: **{gate['status']}**",
        f"- Primary model-fold cells: {gate['primary_cell_count']}",
        f"- Non-singleton cells: {gate['non_singleton_cell_count']}",
        f"- Cells with held-out diameter >= {_fmt(gate['heldout_accuracy_diameter'])}: "
        f"{gate['large_heldout_diameter_cell_count']}",
        f"- Required cells for each condition: {gate['required_model_fold_cells']}",
        f"- Next step: {gate['next_step']}",
        "",
        "## Aggregate landscape",
        "",
        "| model | scope | observed shifts | epsilon | non-singleton | median set | "
        "max set | median held-out diameter | max diameter | median winner regret |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["summary"]:
        lines.append(
            f"| {row['model_id']} | {row['scope']} | {row['identification_shift_count']} | "
            f"{_fmt(row['epsilon'])} | {_fmt(row['non_singleton_rate'])} | "
            f"{_fmt(row['median_set_size'], 1)} | {row['maximum_set_size']} | "
            f"{_fmt(row['median_heldout_accuracy_diameter'])} | "
            f"{_fmt(row['maximum_heldout_accuracy_diameter'])} | "
            f"{_fmt(row['median_winner_regret'])} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "A passing gate only justifies recovering the frozen activations and exporting",
            "all-candidate predictions. It does not establish prediction-distinct probes,",
            "configuration-invariance, selective risk improvement, or disagreement-guided",
            "environment-selection benefit.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    config = read_json(args.config)
    if config.get("protocol") != PROTOCOL:
        raise ValueError(f"Expected config protocol {PROTOCOL}, got {config.get('protocol')!r}")
    result = build_audit(config, args.config)
    write_json(result, args.output)
    write_markdown(result, args.report)
    print(json.dumps(result["discovery_gate"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
