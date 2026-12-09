"""Retrospective, read-only FEVER probe-selection transport pilot."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from probe_hygiene.validated_config_audit import classifier_priority

PROTOCOL = "phase42_fever_selection_transport_v1"
SCHEMA_VERSION = 1
SELECTORS = ("id_only", "mean_available", "worst_available", "lcb_available")


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def write_json(value: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_identity(candidate: Mapping[str, Any]) -> Dict[str, Any]:
    identity = {
        "layer": int(candidate["layer"]),
        "config": dict(candidate["config"]),
    }
    if "representation" in candidate:
        identity["representation"] = str(candidate["representation"])
    return identity


def _candidate_key(candidate: Mapping[str, Any]) -> str:
    return json.dumps(
        _candidate_identity(candidate),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _matches_exclusion(
    candidate: Mapping[str, Any], model_id: str, exclusion: Mapping[str, Any]
) -> bool:
    if str(exclusion.get("model_id")) != model_id:
        return False
    for field in ("representation", "layer"):
        if field in exclusion and candidate.get(field) != exclusion[field]:
            return False
    return dict(candidate.get("config", {})) == dict(exclusion.get("config", {}))


def _finite_float(value: Any, context: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{context} is not finite: {value!r}")
    return number


def _average_ranks(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("Ranks require a one-dimensional array")
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=np.float64)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and array[order[stop]] == array[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    return ranks


def spearman_correlation(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Spearman correlation requires equal arrays with at least two values")
    x_rank = _average_ranks(x)
    y_rank = _average_ranks(y)
    x_centered = x_rank - x_rank.mean()
    y_centered = y_rank - y_rank.mean()
    denominator = float(np.linalg.norm(x_centered) * np.linalg.norm(y_centered))
    if denominator == 0.0:
        return None
    return float(np.dot(x_centered, y_centered) / denominator)


def _representation_order(candidates: Sequence[Mapping[str, Any]]) -> List[str]:
    output: List[str] = []
    for candidate in candidates:
        representation = str(candidate.get("representation", "last_prompt_token"))
        if representation not in output:
            output.append(representation)
    return output


def _deterministic_key(
    candidate: Mapping[str, Any], representation_order: Sequence[str]
) -> Tuple[Any, ...]:
    priority = {name: index for index, name in enumerate(representation_order)}
    representation = str(candidate.get("representation", "last_prompt_token"))
    family, regularization = classifier_priority(candidate["config"])
    return (
        -int(priority[representation]),
        -int(family),
        float(regularization),
        int(candidate["layer"]),
        json.dumps(candidate["config"], sort_keys=True),
    )


def _objective_values(
    candidate: Mapping[str, Any],
    selector: str,
    available_environments: Sequence[str],
    id_environment: str,
    lcb_gamma: float,
) -> Tuple[float, float, float]:
    accuracies = candidate["validation_accuracy"]
    values = np.asarray(
        [float(accuracies[environment]) for environment in available_environments],
        dtype=np.float64,
    )
    mean = float(values.mean())
    id_score = float(accuracies[id_environment])
    if selector == "id_only":
        objective = id_score
    elif selector == "mean_available":
        objective = mean
    elif selector == "worst_available":
        objective = float(values.min())
    elif selector == "lcb_available":
        objective = mean - float(lcb_gamma) * float(values.std(ddof=0))
    else:
        raise ValueError(f"Unknown selector: {selector}")
    return objective, mean, id_score


def select_candidate(
    candidates: Sequence[Mapping[str, Any]],
    *,
    selector: str,
    available_environments: Sequence[str],
    id_environment: str,
    lcb_gamma: float,
) -> Tuple[Mapping[str, Any], float]:
    if not candidates:
        raise ValueError("Cannot select from an empty candidate grid")
    representation_order = _representation_order(candidates)

    def key(candidate: Mapping[str, Any]) -> Tuple[Any, ...]:
        objective, mean, id_score = _objective_values(
            candidate,
            selector,
            available_environments,
            id_environment,
            lcb_gamma,
        )
        if selector == "id_only":
            return (objective, *_deterministic_key(candidate, representation_order))
        return (
            objective,
            mean,
            id_score,
            *_deterministic_key(candidate, representation_order),
        )

    selected = max(candidates, key=key)
    return selected, float(key(selected)[0])


def _ranked_candidate_keys(
    candidates: Sequence[Mapping[str, Any]], environment: str
) -> List[str]:
    representation_order = _representation_order(candidates)
    ranked = sorted(
        candidates,
        key=lambda candidate: (
            float(candidate["validation_accuracy"][environment]),
            *_deterministic_key(candidate, representation_order),
        ),
        reverse=True,
    )
    return [_candidate_key(candidate) for candidate in ranked]


def _bootstrap_cluster_interval(
    values: Sequence[float],
    clusters: Sequence[str],
    *,
    samples: int,
    seed: int,
) -> List[float]:
    if len(values) != len(clusters) or not values:
        raise ValueError("Cluster bootstrap requires nonempty aligned values and clusters")
    grouped: Dict[str, List[float]] = {}
    for value, cluster in zip(values, clusters):
        grouped.setdefault(str(cluster), []).append(float(value))
    keys = sorted(grouped)
    rng = np.random.default_rng(seed)
    estimates = np.empty(int(samples), dtype=np.float64)
    for index in range(int(samples)):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        draw = [value for key in sampled for value in grouped[str(key)]]
        estimates[index] = float(np.mean(draw))
    return [float(value) for value in np.quantile(estimates, [0.025, 0.975])]


def load_factorial_landscapes(
    factorial_result: Mapping[str, Any], config: Mapping[str, Any]
) -> List[Dict[str, Any]]:
    expected_models = [str(value) for value in config["models"]]
    expected_folds = [int(value) for value in config["outer_folds"]]
    environments = [str(value) for value in config["environments"]]
    expected_count_config = config["candidate_count_per_model_fold"]
    exclusions = list(config.get("excluded_candidates", []))
    expected_protocol = str(config["expected_factorial_protocol"])
    if str(factorial_result.get("protocol")) != expected_protocol:
        raise ValueError(
            f"Factorial protocol mismatch: expected {expected_protocol!r}, "
            f"got {factorial_result.get('protocol')!r}"
        )
    if str(factorial_result.get("id_template")) != str(config["id_environment"]):
        raise ValueError("Factorial ID environment does not match the frozen config")
    expected_shifts = set(environments) - {str(config["id_environment"])}
    if set(factorial_result.get("shift_validation_templates", [])) != expected_shifts:
        raise ValueError("Factorial shift-validation environments do not match the frozen config")
    exclusion_hits: Dict[int, Set[Tuple[str, int]]] = {
        index: set() for index in range(len(exclusions))
    }
    models = factorial_result.get("models")
    if not isinstance(models, list):
        raise ValueError("Factorial result has no models list")
    by_model = {str(model.get("model_id")): model for model in models}
    if sorted(by_model) != sorted(expected_models):
        raise ValueError(
            "Factorial model coverage mismatch: "
            f"expected {expected_models}, got {sorted(by_model)}"
        )
    landscapes: List[Dict[str, Any]] = []
    for model_id in expected_models:
        expected_count = (
            int(expected_count_config[model_id])
            if isinstance(expected_count_config, Mapping)
            else int(expected_count_config)
        )
        summaries = by_model[model_id].get("candidate_summaries")
        if not isinstance(summaries, list):
            raise ValueError(f"Factorial model {model_id} has no candidate_summaries")
        by_fold = {int(row["outer_test_fold"]): row for row in summaries}
        if sorted(by_fold) != expected_folds:
            raise ValueError(f"Factorial fold coverage mismatch for {model_id}")
        identity_reference: Optional[Set[str]] = None
        for fold in expected_folds:
            summary = by_fold[fold]
            raw_candidates = summary.get("candidates")
            if not isinstance(raw_candidates, list) or len(raw_candidates) != expected_count:
                observed = len(raw_candidates) if isinstance(raw_candidates, list) else None
                raise ValueError(
                    f"Expected {expected_count} candidates for {model_id}/fold-{fold}, "
                    f"got {observed}"
                )
            candidates: List[Dict[str, Any]] = []
            for raw in raw_candidates:
                accuracies = raw.get("validation_accuracy")
                if not isinstance(accuracies, Mapping) or set(accuracies) != set(environments):
                    raise ValueError(
                        f"Environment coverage mismatch for {model_id}/fold-{fold} candidate"
                    )
                candidate = {
                    "representation": str(raw["representation"]),
                    "layer": int(raw["layer"]),
                    "config": dict(raw["config"]),
                    "validation_accuracy": {
                        environment: _finite_float(
                            accuracies[environment],
                            f"{model_id}/fold-{fold}/{environment}",
                        )
                        for environment in environments
                    },
                }
                matches = [
                    index
                    for index, exclusion in enumerate(exclusions)
                    if _matches_exclusion(candidate, model_id, exclusion)
                ]
                if len(matches) > 1:
                    raise ValueError(
                        f"Candidate matches multiple exclusions for {model_id}/fold-{fold}"
                    )
                if matches:
                    exclusion_hits[matches[0]].add((model_id, fold))
                    continue
                candidates.append(candidate)
            identities = {_candidate_key(candidate) for candidate in candidates}
            if len(identities) != len(candidates):
                raise ValueError(f"Duplicate candidate identity for {model_id}/fold-{fold}")
            if identity_reference is None:
                identity_reference = identities
            elif identities != identity_reference:
                raise ValueError(f"Candidate identity changed across folds for {model_id}")
            landscapes.append(
                {"model_id": model_id, "outer_test_fold": fold, "candidates": candidates}
            )
    for index, exclusion in enumerate(exclusions):
        model_id = str(exclusion["model_id"])
        expected_hits = {(model_id, fold) for fold in expected_folds}
        if exclusion_hits[index] != expected_hits:
            raise ValueError(
                f"Exclusion {index} coverage mismatch: expected {sorted(expected_hits)}, "
                f"got {sorted(exclusion_hits[index])}"
            )
    return landscapes


def validate_exclusion_provenance(
    config: Mapping[str, Any], convergence_result: Mapping[str, Any]
) -> None:
    if str(convergence_result.get("protocol")) != str(
        config["expected_convergence_protocol"]
    ):
        raise ValueError("Factorial convergence protocol mismatch")
    audits = convergence_result.get("audits")
    if not isinstance(audits, list):
        raise ValueError("Factorial convergence result has no audits list")
    for exclusion in config.get("excluded_candidates", []):
        matches = [
            row
            for row in audits
            if str(row.get("model_id")) == str(exclusion["model_id"])
            and str(row.get("representation")) == str(exclusion["representation"])
            and int(row.get("layer", -1)) == int(exclusion["layer"])
            and dict(row.get("config", {})) == dict(exclusion["config"])
        ]
        if len(matches) != 1 or matches[0].get("robust_sensitivity_stable") is not False:
            raise ValueError(
                "Excluded candidate is not backed by exactly one failed convergence audit"
            )


def pairwise_landscape_audit(
    landscapes: Sequence[Mapping[str, Any]],
    *,
    environments: Sequence[str],
    top_k: Sequence[int],
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for landscape in landscapes:
        candidates = landscape["candidates"]
        for left_index, left in enumerate(environments):
            for right in environments[left_index + 1 :]:
                left_values = [float(row["validation_accuracy"][left]) for row in candidates]
                right_values = [float(row["validation_accuracy"][right]) for row in candidates]
                left_ranked = _ranked_candidate_keys(candidates, left)
                right_ranked = _ranked_candidate_keys(candidates, right)
                overlaps = {}
                for value in top_k:
                    k = min(int(value), len(candidates))
                    overlap = len(set(left_ranked[:k]) & set(right_ranked[:k])) / k
                    overlaps[str(value)] = float(overlap)
                output.append(
                    {
                        "model_id": landscape["model_id"],
                        "outer_test_fold": int(landscape["outer_test_fold"]),
                        "left_environment": left,
                        "right_environment": right,
                        "candidate_count": len(candidates),
                        "spearman": spearman_correlation(left_values, right_values),
                        "top_k_overlap": overlaps,
                    }
                )
    return output


def _top2_gap(
    candidates: Sequence[Mapping[str, Any]],
    selector: str,
    available: Sequence[str],
    id_environment: str,
    gamma: float,
) -> float:
    scores = sorted(
        (
            _objective_values(candidate, selector, available, id_environment, gamma)[0]
            for candidate in candidates
        ),
        reverse=True,
    )
    return float(scores[0] - scores[1])


def _available_landscape_alignment(
    candidates: Sequence[Mapping[str, Any]], environments: Sequence[str]
) -> float:
    values: List[float] = []
    for left_index, left in enumerate(environments):
        for right in environments[left_index + 1 :]:
            correlation = spearman_correlation(
                [float(row["validation_accuracy"][left]) for row in candidates],
                [float(row["validation_accuracy"][right]) for row in candidates],
            )
            if correlation is not None:
                values.append(correlation)
    return float(np.mean(values)) if values else 0.0


def loeo_selection_audit(
    landscapes: Sequence[Mapping[str, Any]],
    *,
    environments: Sequence[str],
    id_environment: str,
    lcb_gamma: float,
) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    heldout_environments = [value for value in environments if value != id_environment]
    for landscape in landscapes:
        model_id = str(landscape["model_id"])
        fold = int(landscape["outer_test_fold"])
        candidates = landscape["candidates"]
        for heldout in heldout_environments:
            available = [value for value in environments if value != heldout]
            oracle, oracle_score = select_candidate(
                candidates,
                selector="id_only",
                available_environments=[heldout],
                id_environment=heldout,
                lcb_gamma=lcb_gamma,
            )
            oracle_score = float(oracle["validation_accuracy"][heldout])
            id_selected, _ = select_candidate(
                candidates,
                selector="id_only",
                available_environments=available,
                id_environment=id_environment,
                lcb_gamma=lcb_gamma,
            )
            id_heldout_score = float(id_selected["validation_accuracy"][heldout])
            available_alignment = _available_landscape_alignment(candidates, available)
            heldout_values = [
                float(candidate["validation_accuracy"][heldout]) for candidate in candidates
            ]
            for selector in SELECTORS:
                selected, objective = select_candidate(
                    candidates,
                    selector=selector,
                    available_environments=available,
                    id_environment=id_environment,
                    lcb_gamma=lcb_gamma,
                )
                heldout_score = float(selected["validation_accuracy"][heldout])
                baseline_objective = _objective_values(
                    id_selected, selector, available, id_environment, lcb_gamma
                )[0]
                candidate_objective_values = [
                    _objective_values(
                        candidate, selector, available, id_environment, lcb_gamma
                    )[0]
                    for candidate in candidates
                ]
                heldout_alignment = spearman_correlation(
                    candidate_objective_values, heldout_values
                )
                selected_key = _candidate_key(selected)
                heldout_regret = float(oracle_score - heldout_score)
                event = {
                    "model_id": model_id,
                    "outer_test_fold": fold,
                    "cluster_id": f"fold-{fold}",
                    "heldout_environment": heldout,
                    "available_environments": available,
                    "selector": selector,
                    "selected_candidate": _candidate_identity(selected),
                    "oracle_candidate": _candidate_identity(oracle),
                    "source_objective": float(objective),
                    "source_objective_minus_id": float(objective - baseline_objective),
                    "heldout_accuracy": heldout_score,
                    "heldout_minus_id": float(heldout_score - id_heldout_score),
                    "heldout_oracle_accuracy": oracle_score,
                    "heldout_regret": heldout_regret,
                    "oracle_hit": heldout_regret <= 1e-12,
                    "exact_oracle_identity_hit": selected_key == _candidate_key(oracle),
                    "selection_reversal_vs_id": bool(
                        objective > baseline_objective and heldout_score < id_heldout_score
                    ),
                    "available_landscape_spearman_mean": available_alignment,
                    "source_to_heldout_spearman": heldout_alignment,
                    "top2_objective_gap": _top2_gap(
                        candidates, selector, available, id_environment, lcb_gamma
                    ),
                }
                events.append(event)
    return events


def summarize_loeo(
    events: Sequence[Mapping[str, Any]], *, bootstrap_samples: int, seed: int
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    groups: Dict[Tuple[str, str], List[Mapping[str, Any]]] = {}
    for row in events:
        groups.setdefault((str(row["model_id"]), str(row["selector"])), []).append(row)
        groups.setdefault(("all", str(row["selector"])), []).append(row)
    for (model_id, selector), rows in sorted(groups.items()):
        regrets = [float(row["heldout_regret"]) for row in rows]
        deltas = [float(row["heldout_minus_id"]) for row in rows]
        clusters = [str(row["cluster_id"]) for row in rows]
        output.append(
            {
                "model_id": model_id,
                "selector": selector,
                "event_count": len(rows),
                "mean_heldout_accuracy": float(
                    np.mean([float(row["heldout_accuracy"]) for row in rows])
                ),
                "mean_heldout_regret": float(np.mean(regrets)),
                "median_heldout_regret": float(np.median(regrets)),
                "worst_heldout_regret": float(max(regrets)),
                "mean_regret_cluster_bootstrap_95ci": _bootstrap_cluster_interval(
                    regrets,
                    clusters,
                    samples=bootstrap_samples,
                    seed=seed + len(output),
                ),
                "mean_heldout_minus_id": float(np.mean(deltas)),
                "mean_heldout_minus_id_cluster_bootstrap_95ci": (
                    [0.0, 0.0]
                    if selector == "id_only"
                    else _bootstrap_cluster_interval(
                        deltas,
                        clusters,
                        samples=bootstrap_samples,
                        seed=seed + 100 + len(output),
                    )
                ),
                "oracle_hit_rate": float(
                    np.mean([bool(row["oracle_hit"]) for row in rows])
                ),
                "exact_oracle_identity_hit_rate": float(
                    np.mean([bool(row["exact_oracle_identity_hit"]) for row in rows])
                ),
                "interval_scope": (
                    "conditional on the fixed three held-out development environments; "
                    "outer folds clustered jointly across models"
                ),
                "selection_reversal_rate_vs_id": float(
                    np.mean([bool(row["selection_reversal_vs_id"]) for row in rows])
                ),
            }
        )
    return output


def environment_count_audit(
    landscapes: Sequence[Mapping[str, Any]],
    *,
    environments: Sequence[str],
    id_environment: str,
    lcb_gamma: float,
) -> List[Dict[str, Any]]:
    """Vary the number of observed shift environments while keeping one shift held out."""
    output: List[Dict[str, Any]] = []
    shifts = [environment for environment in environments if environment != id_environment]
    for landscape in landscapes:
        model_id = str(landscape["model_id"])
        fold = int(landscape["outer_test_fold"])
        candidates = landscape["candidates"]
        for heldout in shifts:
            remaining = [environment for environment in shifts if environment != heldout]
            oracle, _ = select_candidate(
                candidates,
                selector="id_only",
                available_environments=[heldout],
                id_environment=heldout,
                lcb_gamma=lcb_gamma,
            )
            oracle_score = float(oracle["validation_accuracy"][heldout])
            for shift_count in range(len(remaining) + 1):
                for subset in itertools.combinations(remaining, shift_count):
                    available = [id_environment, *subset]
                    for selector in SELECTORS:
                        selected, _ = select_candidate(
                            candidates,
                            selector=selector,
                            available_environments=available,
                            id_environment=id_environment,
                            lcb_gamma=lcb_gamma,
                        )
                        output.append(
                            {
                                "model_id": model_id,
                                "outer_test_fold": fold,
                                "cluster_id": f"fold-{fold}",
                                "heldout_environment": heldout,
                                "selector": selector,
                                "development_shift_count": shift_count,
                                "development_shift_subset": list(subset),
                                "heldout_accuracy": float(
                                    selected["validation_accuracy"][heldout]
                                ),
                                "heldout_regret": float(
                                    oracle_score
                                    - float(selected["validation_accuracy"][heldout])
                                ),
                            }
                        )
    return output


def summarize_environment_count(
    rows: Sequence[Mapping[str, Any]], *, bootstrap_samples: int, seed: int
) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, int], List[Mapping[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["model_id"]),
            str(row["selector"]),
            int(row["development_shift_count"]),
        )
        grouped.setdefault(key, []).append(row)
        grouped.setdefault(("all", key[1], key[2]), []).append(row)
    zero_regret: Dict[Tuple[str, str, str], float] = {}
    for row in rows:
        if int(row["development_shift_count"]) == 0:
            key = (
                str(row["model_id"]),
                str(row["outer_test_fold"]),
                str(row["heldout_environment"]),
            )
            zero_regret[key] = float(row["heldout_regret"])
    output: List[Dict[str, Any]] = []
    for (model_id, selector, shift_count), values in sorted(grouped.items()):
        regrets = [float(row["heldout_regret"]) for row in values]
        reductions = [
            zero_regret[
                (
                    str(row["model_id"]),
                    str(row["outer_test_fold"]),
                    str(row["heldout_environment"]),
                )
            ]
            - float(row["heldout_regret"])
            for row in values
        ]
        clusters = [str(row["cluster_id"]) for row in values]
        output.append(
            {
                "model_id": model_id,
                "selector": selector,
                "development_shift_count": shift_count,
                "event_count": len(values),
                "mean_heldout_regret": float(np.mean(regrets)),
                "median_heldout_regret": float(np.median(regrets)),
                "worst_heldout_regret": float(max(regrets)),
                "mean_regret_reduction_vs_zero_shifts": float(np.mean(reductions)),
                "regret_reduction_vs_zero_shifts_cluster_bootstrap_95ci": (
                    [0.0, 0.0]
                    if shift_count == 0
                    else _bootstrap_cluster_interval(
                        reductions,
                        clusters,
                        samples=bootstrap_samples,
                        seed=seed + 1000 + len(output),
                    )
                ),
                "mean_regret_cluster_bootstrap_95ci": _bootstrap_cluster_interval(
                    regrets,
                    clusters,
                    samples=bootstrap_samples,
                    seed=seed + len(output),
                ),
                "interval_scope": (
                    "conditional on the fixed held-out development environments; "
                    "outer folds clustered jointly across models"
                ),
            }
        )
    return output


def _one_hot(values: Sequence[str]) -> np.ndarray:
    levels = sorted(set(values))
    if len(levels) <= 1:
        return np.empty((len(values), 0), dtype=np.float64)
    return np.asarray(
        [[float(value == level) for level in levels[1:]] for value in values],
        dtype=np.float64,
    )


def _reference_one_hot(values: Sequence[str]) -> np.ndarray:
    return _one_hot(values)


def _interaction(values_a: Sequence[str], values_b: Sequence[str]) -> np.ndarray:
    left = _reference_one_hot(values_a)
    right = _reference_one_hot(values_b)
    if not left.shape[1] or not right.shape[1]:
        return np.empty((len(values_a), 0), dtype=np.float64)
    return np.column_stack(
        [left[:, left_index] * right[:, right_index]
         for left_index in range(left.shape[1])
         for right_index in range(right.shape[1])]
    )


def heterogeneity_decomposition(
    landscapes: Sequence[Mapping[str, Any]],
    *,
    environments: Sequence[str],
    id_environment: str,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for landscape in landscapes:
        model_id = str(landscape["model_id"])
        fold = int(landscape["outer_test_fold"])
        layer_max = max(int(candidate["layer"]) for candidate in landscape["candidates"])
        for candidate in landscape["candidates"]:
            id_score = float(candidate["validation_accuracy"][id_environment])
            family, regularization = classifier_priority(candidate["config"])
            for environment in environments:
                if environment == id_environment:
                    continue
                rows.append(
                    {
                        "delta": float(candidate["validation_accuracy"][environment])
                        - id_score,
                        "model": model_id,
                        "readout": str(candidate["representation"]),
                        "environment": environment,
                        "fold": str(fold),
                        "classifier": str(candidate["config"].get("classifier")),
                        "layer_fraction": float(int(candidate["layer"]) / max(layer_max, 1)),
                        "regularization": math.log10(max(float(regularization), 1e-12)),
                        "family": str(family),
                    }
                )
    y = np.asarray([float(row["delta"]) for row in rows], dtype=np.float64)
    model = [str(row["model"]) for row in rows]
    readout = [str(row["readout"]) for row in rows]
    environment = [str(row["environment"]) for row in rows]
    model_matrix = _reference_one_hot(model)
    layer_fraction = np.asarray(
        [[float(row["layer_fraction"])] for row in rows], dtype=np.float64
    )
    terms = {
        "model": model_matrix,
        "readout": _reference_one_hot(readout),
        "environment": _reference_one_hot(environment),
        "fold": _reference_one_hot([str(row["fold"]) for row in rows]),
        "classifier": _reference_one_hot([str(row["classifier"]) for row in rows]),
        "layer_fraction": layer_fraction,
        "regularization": np.asarray(
            [[float(row["regularization"])] for row in rows], dtype=np.float64
        ),
        "model_x_readout": _interaction(model, readout),
        "readout_x_environment": _interaction(readout, environment),
        "model_x_environment": _interaction(model, environment),
        "model_x_layer_fraction": (
            model_matrix * layer_fraction
            if model_matrix.shape[1]
            else np.empty((len(rows), 0), dtype=np.float64)
        ),
    }

    def fit_r2(active: Iterable[str]) -> float:
        matrices = [np.ones((len(rows), 1), dtype=np.float64)]
        matrices.extend(terms[name] for name in active if terms[name].shape[1])
        design = np.column_stack(matrices)
        coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        predictions = design @ coefficients
        denominator = float(np.sum((y - y.mean()) ** 2))
        return 1.0 - float(np.sum((y - predictions) ** 2)) / denominator

    names = list(terms)
    full_r2 = fit_r2(names)
    contributions = []
    for name in names:
        reduced = fit_r2(item for item in names if item != name)
        contributions.append(
            {
                "term": name,
                "drop_one_delta_r2": float(full_r2 - reduced),
                "reduced_r2": float(reduced),
            }
        )
    return {
        "row_count": len(rows),
        "outcome": "candidate shift-environment accuracy minus candidate ID accuracy",
        "full_model_r2": float(full_r2),
        "drop_one_terms": sorted(
            contributions, key=lambda row: float(row["drop_one_delta_r2"]), reverse=True
        ),
        "interpretation": (
            "in-sample descriptive fit; drop-one contributions are non-additive and are "
            "neither out-of-sample predictions nor causal variance proportions"
        ),
    }


def repeated_nested_alignment(
    repeated_results: Sequence[Tuple[str, Mapping[str, Any]]],
    *,
    expected_models: Sequence[str],
    expected_folds: Sequence[int],
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for source, result in repeated_results:
        seed = int(result.get("assignment_seed", result.get("seed", -1)))
        models = {str(row["model_id"]): row for row in result.get("models", [])}
        if sorted(models) != sorted(expected_models):
            raise ValueError(f"Repeated model coverage mismatch in {source}")
        for model_id in expected_models:
            summaries = {
                int(row["outer_test_fold"]): row
                for row in models[model_id].get("candidate_summaries", [])
            }
            if sorted(summaries) != list(expected_folds):
                raise ValueError(f"Repeated fold coverage mismatch in {source}/{model_id}")
            for fold in expected_folds:
                candidates = summaries[fold].get("candidates", [])
                id_values = [float(row["id_validation_accuracy"]) for row in candidates]
                cf_values = [float(row["cf_validation_accuracy"]) for row in candidates]
                output.append(
                    {
                        "source": source,
                        "assignment_seed": seed,
                        "model_id": model_id,
                        "outer_test_fold": int(fold),
                        "candidate_count": len(candidates),
                        "id_cf_spearman": spearman_correlation(id_values, cf_values),
                    }
                )
    return output


def _summarize_pairwise(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, str], List[Mapping[str, Any]]] = {}
    for row in rows:
        pair = (str(row["left_environment"]), str(row["right_environment"]))
        grouped.setdefault((str(row["model_id"]), *pair), []).append(row)
        grouped.setdefault(("all", *pair), []).append(row)
    output = []
    for (model_id, left, right), values in sorted(grouped.items()):
        correlations = [
            float(row["spearman"]) for row in values if row["spearman"] is not None
        ]
        top_k = sorted(values[0]["top_k_overlap"], key=int)
        output.append(
            {
                "model_id": model_id,
                "left_environment": left,
                "right_environment": right,
                "landscape_count": len(values),
                "mean_spearman": float(np.mean(correlations)) if correlations else None,
                "min_spearman": float(min(correlations)) if correlations else None,
                "mean_top_k_overlap": {
                    key: float(np.mean([row["top_k_overlap"][key] for row in values]))
                    for key in top_k
                },
            }
        )
    return output


def build_transport_audit(
    *,
    config: Mapping[str, Any],
    factorial_result: Mapping[str, Any],
    convergence_result: Mapping[str, Any],
    repeated_results: Sequence[Tuple[str, Mapping[str, Any]]],
    provenance: Mapping[str, Any],
) -> Dict[str, Any]:
    environments = [str(value) for value in config["environments"]]
    id_environment = str(config["id_environment"])
    top_k = [int(value) for value in config["top_k"]]
    gamma = float(config["selectors"]["lcb_available"]["gamma"])
    bootstrap_samples = int(config["bootstrap_samples"])
    seed = int(config["seed"])
    validate_exclusion_provenance(config, convergence_result)
    landscapes = load_factorial_landscapes(factorial_result, config)
    pairwise = pairwise_landscape_audit(
        landscapes, environments=environments, top_k=top_k
    )
    loeo_events = loeo_selection_audit(
        landscapes,
        environments=environments,
        id_environment=id_environment,
        lcb_gamma=gamma,
    )
    repeated = repeated_nested_alignment(
        repeated_results,
        expected_models=[str(value) for value in config["models"]],
        expected_folds=[int(value) for value in config["outer_folds"]],
    )
    count_rows = environment_count_audit(
        landscapes,
        environments=environments,
        id_environment=id_environment,
        lcb_gamma=gamma,
    )
    return {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "provenance": dict(provenance),
        "claim_boundary": str(config["claim_boundary"]),
        "coverage": {
            "model_count": len(config["models"]),
            "outer_fold_count": len(config["outer_folds"]),
            "environment_count": len(environments),
            "landscape_count": len(landscapes),
            "candidate_counts": sorted(
                {
                    len(landscape["candidates"])
                    for landscape in landscapes
                }
            ),
            "loeo_event_count": len(loeo_events),
            "environment_count_event_count": len(count_rows),
            "repeated_assignment_count": len(repeated_results),
        },
        "pairwise_landscape_rows": pairwise,
        "pairwise_landscape_summary": _summarize_pairwise(pairwise),
        "loeo_events": loeo_events,
        "loeo_summary": summarize_loeo(
            loeo_events, bootstrap_samples=bootstrap_samples, seed=seed
        ),
        "environment_count_rows": count_rows,
        "environment_count_summary": summarize_environment_count(
            count_rows, bootstrap_samples=bootstrap_samples, seed=seed + 500
        ),
        "regret_prediction": {
            "status": "not_reported",
            "reason": (
                "With four environments, the initial target-row holdout design allowed the "
                "nominal test environment to appear in other training-row features. It was "
                "invalidated before reporting; a complete environment-held-out predictor "
                "requires a separately nested design or new environments."
            ),
        },
        "heterogeneity_decomposition": heterogeneity_decomposition(
            landscapes,
            environments=environments,
            id_environment=id_environment,
        ),
        "repeated_nested_id_cf_alignment": repeated,
        "repeated_nested_summary": {
            model_id: {
                "count": len(rows),
                "mean_id_cf_spearman": float(
                    np.mean([float(row["id_cf_spearman"]) for row in rows])
                ),
                "min_id_cf_spearman": float(
                    min(float(row["id_cf_spearman"]) for row in rows)
                ),
                "max_id_cf_spearman": float(
                    max(float(row["id_cf_spearman"]) for row in rows)
                ),
            }
            for model_id in [*config["models"], "all"]
            for rows in [
                [
                    row
                    for row in repeated
                    if model_id == "all" or row["model_id"] == model_id
                ]
            ]
        },
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown(result: Mapping[str, Any], path: Path) -> None:
    lines = [
        "# Phase 42 FEVER Selection-Transport Pilot",
        "",
        "Status: **retrospective discovery analysis**. The primary regret is measured on a",
        "held-out development environment. It is not all-candidate outer-test oracle regret",
        "and is not prospective validation.",
        "",
        "## Coverage",
        "",
        f"- Landscapes: {result['coverage']['landscape_count']}",
        f"- Candidate counts after the frozen exclusion: {result['coverage']['candidate_counts']}",
        f"- LOEO selector events: {result['coverage']['loeo_event_count']}",
        f"- Repeated assignments: {result['coverage']['repeated_assignment_count']}",
        "",
        "## Pairwise candidate-landscape transport",
        "",
        "| model | environment A | environment B | mean rho | min rho | top-10 overlap |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in result["pairwise_landscape_summary"]:
        lines.append(
            f"| {row['model_id']} | {row['left_environment']} | "
            f"{row['right_environment']} | {_fmt(row['mean_spearman'])} | "
            f"{_fmt(row['min_spearman'])} | {_fmt(row['mean_top_k_overlap']['10'])} |"
        )
    lines.extend(
        [
            "",
            "## Leave-one-environment-out selectors",
            "",
            "Intervals condition on the three fixed environments and jointly cluster the two",
            "models by outer fold. They do not generalize to a population of prompt environments.",
            "",
            "| model | selector | mean regret | conditional 95% interval | worst regret | "
            "delta vs ID (conditional 95% interval) | score-oracle hit | reversal vs ID |",
            "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["loeo_summary"]:
        interval = row["mean_regret_cluster_bootstrap_95ci"]
        lines.append(
            f"| {row['model_id']} | {row['selector']} | "
            f"{_fmt(row['mean_heldout_regret'])} | "
            f"[{_fmt(interval[0])}, {_fmt(interval[1])}] | "
            f"{_fmt(row['worst_heldout_regret'])} | "
            f"{_fmt(row['mean_heldout_minus_id'])} "
            f"([{_fmt(row['mean_heldout_minus_id_cluster_bootstrap_95ci'][0])}, "
            f"{_fmt(row['mean_heldout_minus_id_cluster_bootstrap_95ci'][1])}]) | "
            f"{_fmt(row['oracle_hit_rate'])} | "
            f"{_fmt(row['selection_reversal_rate_vs_id'])} |"
        )
    lines.extend(
        [
            "",
            "## Development-shift count",
            "",
            "This is a sensitivity curve over the same three fixed shift environments, not an",
            "environment-population learning curve.",
            "",
            "| model | selector | observed shifts | mean regret | reduction vs 0 "
            "(conditional 95% interval) | worst regret |",
            "| --- | --- | ---: | ---: | --- | ---: |",
        ]
    )
    for row in result["environment_count_summary"]:
        interval = row["mean_regret_cluster_bootstrap_95ci"]
        reduction_interval = row[
            "regret_reduction_vs_zero_shifts_cluster_bootstrap_95ci"
        ]
        lines.append(
            f"| {row['model_id']} | {row['selector']} | "
            f"{row['development_shift_count']} | {_fmt(row['mean_heldout_regret'])} "
            f"([{_fmt(interval[0])}, {_fmt(interval[1])}]) | "
            f"{_fmt(row['mean_regret_reduction_vs_zero_shifts'])} "
            f"([{_fmt(reduction_interval[0])}, {_fmt(reduction_interval[1])}]) | "
            f"{_fmt(row['worst_heldout_regret'])} |"
        )
    lines.extend(
        [
            "",
            "## Regret prediction",
            "",
            f"Status: **{result['regret_prediction']['status']}**.",
            result["regret_prediction"]["reason"],
        ]
    )
    decomposition = result["heterogeneity_decomposition"]
    lines.extend(
        [
            "",
            "## Descriptive heterogeneity decomposition",
            "",
            f"Full-model R2: {_fmt(decomposition['full_model_r2'])}.",
            "This is an in-sample descriptive fit. Drop-one contributions are non-additive and",
            "must not be interpreted as out-of-sample prediction or causal variance shares.",
            "",
            "| term | drop-one delta R2 |",
            "| --- | ---: |",
        ]
    )
    for row in decomposition["drop_one_terms"]:
        lines.append(f"| {row['term']} | {_fmt(row['drop_one_delta_r2'])} |")
    lines.extend(
        [
            "",
            "## Repeated page-nested ID/CF landscape alignment",
            "",
            "| model | model-fold landscapes | mean rho | range |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for model_id, row in result["repeated_nested_summary"].items():
        lines.append(
            f"| {model_id} | {row['count']} | {_fmt(row['mean_id_cf_spearman'])} | "
            f"[{_fmt(row['min_id_cf_spearman'])}, {_fmt(row['max_id_cf_spearman'])}] |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    config_path = Path(args.config)
    config = read_json(config_path)
    if config.get("protocol") != PROTOCOL:
        raise ValueError(
            f"Expected config protocol {PROTOCOL}, got {config.get('protocol')!r}"
        )
    factorial_path = Path(str(config["source_factorial"]))
    convergence_path = Path(str(config["source_factorial_convergence"]))
    repeated_paths = [Path(str(value)) for value in config["source_repeated_nested"]]
    factorial = read_json(factorial_path)
    convergence = read_json(convergence_path)
    repeated = [(str(path), read_json(path)) for path in repeated_paths]
    provenance = {
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "factorial": str(factorial_path),
        "factorial_sha256": sha256_file(factorial_path),
        "factorial_convergence": str(convergence_path),
        "factorial_convergence_sha256": sha256_file(convergence_path),
        "repeated_nested": [
            {"path": str(path), "sha256": sha256_file(path)} for path in repeated_paths
        ],
    }
    result = build_transport_audit(
        config=config,
        factorial_result=factorial,
        convergence_result=convergence,
        repeated_results=repeated,
        provenance=provenance,
    )
    write_json(result, Path(args.output_json))
    write_markdown(result, Path(args.report_md))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
