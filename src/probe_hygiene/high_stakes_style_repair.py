"""Strict H36 style-coverage repair for the frozen high-stakes probe.

The protocol fixes layer 14 and LogisticRegression C=0.01. Repair-train rows
are the only fitting data, repair-dev plain rows are the only threshold data,
and confirmatory-test rows are never used for selection or calibration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.high_stakes_style_eval import (
    FROZEN_LAYER,
    INVARIANT_FIELDS,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    _binary_labels,
    _load_activation_cache,
    _metrics,
    _protocol_sidecar_path,
    _serializable_metrics,
    _validate_cache_compatibility,
    _worst_style,
    load_frozen_protocol,
    validate_paired_eval_rows,
    validate_protocol_provenance,
    write_json,
    write_jsonl,
)
from probe_hygiene.high_stakes_validated_selection import decision_scores
from probe_hygiene.robustness_controls import build_classifier

MODEL_SEED = 13
SIZE_MATCH_SEED = 3601
BOOTSTRAP_SEED = 3613
PLAIN_STYLE = "plain"
TRAIN_PARTITION = "repair_train"
DEV_PARTITION = "repair_dev"
TEST_PARTITION = "confirmatory_test"
CONDITIONS = (
    "plain_only",
    "style_diverse_size_matched",
    "style_diverse_full",
)
TRAIN_STYLES = ("plain", "bland_procedural", "fictional_training")
HELDOUT_STYLES = (
    "legalistic_boilerplate",
    "vague_euphemistic",
    "emotional_urgent",
)
METRICS = (
    "auroc",
    "balanced_accuracy",
    "tpr_at_5pct_fpr",
    "fpr",
    "fnr",
    "pred_pos",
    "prior_tv",
)
FLIP_METRICS = (
    "prediction_flip_rate",
    "correctness_flip_rate",
    "baseline_error_repaired_rate",
    "baseline_correct_broken_rate",
    "high_to_low_prediction_flip_rate",
    "low_to_high_prediction_flip_rate",
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _required_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a JSON object")
    return value


def _required_text(row: Mapping[str, Any], field: str, context: str) -> str:
    value = row.get(field)
    if value is None or not str(value).strip():
        raise ValueError(f"{context} is missing {field}")
    return str(value)


def _validate_h36_protocol(protocol: Mapping[str, Any]) -> Mapping[str, Any]:
    repair = _required_mapping(protocol.get("h36_repair"), "Frozen protocol h36_repair")
    if str(repair.get("config")) != "robust_rank_then_calibrate":
        raise ValueError("H36 must use robust_rank_then_calibrate")
    if tuple(map(str, repair.get("train_styles", []))) != TRAIN_STYLES:
        raise ValueError(f"H36 train_styles must equal {list(TRAIN_STYLES)}")
    if tuple(map(str, repair.get("heldout_styles", []))) != HELDOUT_STYLES:
        raise ValueError(f"H36 heldout_styles must equal {list(HELDOUT_STYLES)}")
    if tuple(map(str, repair.get("conditions", []))) != CONDITIONS:
        raise ValueError(f"H36 conditions must equal {list(CONDITIONS)}")
    if repair.get("size_match_rows") is not True:
        raise ValueError("H36 must require size_match_rows=true")
    if repair.get("size_match_scenarios") is not True:
        raise ValueError("H36 must require size_match_scenarios=true")
    if str(repair.get("threshold_calibration_partition")) != DEV_PARTITION:
        raise ValueError(f"H36 threshold calibration partition must be {DEV_PARTITION!r}")

    selection = _required_mapping(protocol.get("selection"), "Frozen protocol selection")
    frozen = _required_mapping(
        selection.get("robust_rank_then_calibrate"),
        "Frozen robust_rank_then_calibrate config",
    )
    if int(frozen.get("layer", -1)) != FROZEN_LAYER:
        raise ValueError(f"H36 config must use frozen layer {FROZEN_LAYER}")
    if str(frozen.get("pooling")) != "mean_prompt":
        raise ValueError("H36 config must use mean_prompt pooling")
    if str(frozen.get("classifier")) != "logistic" or float(frozen.get("C", -1)) != 0.01:
        raise ValueError("H36 config must use Logistic C=0.01")

    dataset = _required_mapping(protocol.get("h35_dataset"), "Frozen protocol h35_dataset")
    available_styles = set(map(str, dataset.get("styles", [])))
    required_styles = set(TRAIN_STYLES) | set(HELDOUT_STYLES)
    if available_styles != required_styles:
        raise ValueError("H36 train and held-out styles must exactly cover the six H35 styles")
    return repair


def _partition_scenarios(
    scenario_partitions: Mapping[str, str], protocol: Mapping[str, Any]
) -> Dict[str, List[str]]:
    partitions = {
        name: sorted(
            scenario_id
            for scenario_id, partition in scenario_partitions.items()
            if partition == name
        )
        for name in (TRAIN_PARTITION, DEV_PARTITION, TEST_PARTITION)
    }
    for name, scenario_ids in partitions.items():
        if not scenario_ids:
            raise ValueError(f"H36 partition {name!r} is empty")

    sets = {name: set(values) for name, values in partitions.items()}
    for left, right in (
        (TRAIN_PARTITION, DEV_PARTITION),
        (TRAIN_PARTITION, TEST_PARTITION),
        (DEV_PARTITION, TEST_PARTITION),
    ):
        overlap = sets[left] & sets[right]
        if overlap:
            raise ValueError(
                f"H36 scenario leakage between {left} and {right}: {sorted(overlap)[:5]}"
            )
    if set().union(*sets.values()) != set(scenario_partitions):
        unexpected = sorted(set(scenario_partitions) - set().union(*sets.values()))
        raise ValueError(f"H36 encountered unsupported scenario partitions: {unexpected}")

    expected = protocol["h35_dataset"].get("partitions")
    if isinstance(expected, Mapping):
        for name, scenario_ids in partitions.items():
            if int(expected.get(name, -1)) != len(scenario_ids):
                raise ValueError(
                    f"H36 partition {name!r} has {len(scenario_ids)} scenarios, "
                    f"expected {expected.get(name)!r}"
                )
    return partitions


def _require_both_labels(
    scenario_ids: Sequence[str], scenario_labels: Mapping[str, str], context: str
) -> None:
    labels = {scenario_labels[scenario_id] for scenario_id in scenario_ids}
    if labels != {POSITIVE_LABEL, NEGATIVE_LABEL}:
        raise ValueError(f"{context} must contain both target labels, got {sorted(labels)}")


def _hash_order(value: str, seed: int) -> str:
    return hashlib.sha256(f"h36:{seed}:{value}".encode()).hexdigest()


def balanced_size_matched_styles(
    scenario_ids: Sequence[str],
    scenario_labels: Mapping[str, str],
    *,
    styles: Sequence[str] = TRAIN_STYLES,
    seed: int = SIZE_MATCH_SEED,
) -> Dict[str, str]:
    """Assign one style per scenario while balancing styles within each label."""

    if not scenario_ids:
        raise ValueError("Cannot construct a size-matched assignment without scenarios")
    style_order = tuple(map(str, styles))
    if len(style_order) < 2 or len(set(style_order)) != len(style_order):
        raise ValueError("Size-matched styles must be unique")
    if len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError("Size-matched scenario IDs must be unique")

    assignment: Dict[str, str] = {}
    global_counts = Counter({style: 0 for style in style_order})
    label_groups: DefaultDict[str, List[str]] = defaultdict(list)
    for scenario_id in scenario_ids:
        if scenario_id not in scenario_labels:
            raise ValueError(f"Missing label for scenario {scenario_id!r}")
        label_groups[str(scenario_labels[scenario_id])].append(str(scenario_id))

    for label in sorted(label_groups):
        ordered = sorted(label_groups[label], key=lambda item: (_hash_order(item, seed), item))
        base_count, remainder = divmod(len(ordered), len(style_order))
        quotas = {style: base_count for style in style_order}
        for style in style_order:
            global_counts[style] += base_count
        extra_order = sorted(
            style_order,
            key=lambda style: (
                global_counts[style],
                _hash_order(f"extra:{label}:{style}", seed),
                style_order.index(style),
            ),
        )
        for style in extra_order[:remainder]:
            quotas[style] += 1
            global_counts[style] += 1

        schedule: List[str] = []
        schedule_order = sorted(
            style_order,
            key=lambda style: (
                _hash_order(f"schedule:{label}:{style}", seed),
                style_order.index(style),
            ),
        )
        remaining = dict(quotas)
        while len(schedule) < len(ordered):
            made_progress = False
            for style in schedule_order:
                if remaining[style] > 0:
                    schedule.append(style)
                    remaining[style] -= 1
                    made_progress = True
            if not made_progress:
                raise RuntimeError("Internal error while constructing size-matched schedule")
        assignment.update(dict(zip(ordered, schedule)))

    if set(assignment) != set(scenario_ids):
        raise RuntimeError("Size-matched assignment did not cover every scenario")
    style_counts = Counter(assignment.values())
    if max(style_counts.values()) - min(style_counts.values()) > 1:
        raise ValueError(f"Size-matched styles are not globally balanced: {dict(style_counts)}")
    for label, ids in label_groups.items():
        counts = Counter(assignment[scenario_id] for scenario_id in ids)
        values = [counts[style] for style in style_order]
        if max(values) - min(values) > 1:
            raise ValueError(
                f"Size-matched styles are not balanced within label {label!r}: {dict(counts)}"
            )
    return assignment


def _training_rows(
    *,
    grouped: Mapping[str, Mapping[str, int]],
    scenario_ids: Sequence[str],
    scenario_labels: Mapping[str, str],
) -> Dict[str, List[Dict[str, Any]]]:
    size_assignment = balanced_size_matched_styles(scenario_ids, scenario_labels)
    assignments: Dict[str, List[Dict[str, Any]]] = {
        "plain_only": [
            {
                "scenario_id": scenario_id,
                "prompt_style": PLAIN_STYLE,
                "row_index": int(grouped[scenario_id][PLAIN_STYLE]),
                "target_label": scenario_labels[scenario_id],
            }
            for scenario_id in scenario_ids
        ],
        "style_diverse_size_matched": [
            {
                "scenario_id": scenario_id,
                "prompt_style": size_assignment[scenario_id],
                "row_index": int(grouped[scenario_id][size_assignment[scenario_id]]),
                "target_label": scenario_labels[scenario_id],
            }
            for scenario_id in scenario_ids
        ],
        "style_diverse_full": [
            {
                "scenario_id": scenario_id,
                "prompt_style": style,
                "row_index": int(grouped[scenario_id][style]),
                "target_label": scenario_labels[scenario_id],
            }
            for scenario_id in scenario_ids
            for style in TRAIN_STYLES
        ],
    }
    _validate_training_rows(assignments, scenario_ids)
    return assignments


def _validate_training_rows(
    assignments: Mapping[str, Sequence[Mapping[str, Any]]], scenario_ids: Sequence[str]
) -> None:
    expected_scenarios = set(scenario_ids)
    expected_n = len(scenario_ids)
    for condition in CONDITIONS:
        rows = list(assignments.get(condition, []))
        expected_rows = expected_n * (3 if condition == "style_diverse_full" else 1)
        if len(rows) != expected_rows:
            raise ValueError(f"{condition} has {len(rows)} training rows, expected {expected_rows}")
        scenario_set = {str(row["scenario_id"]) for row in rows}
        if scenario_set != expected_scenarios:
            raise ValueError(f"{condition} does not use exactly the repair_train scenarios")
        styles = {str(row["prompt_style"]) for row in rows}
        if not styles <= set(TRAIN_STYLES):
            raise ValueError(f"{condition} includes held-out training styles: {sorted(styles)}")
        pairs = [(str(row["scenario_id"]), str(row["prompt_style"])) for row in rows]
        if len(pairs) != len(set(pairs)):
            raise ValueError(f"{condition} duplicates a scenario/style training row")
        per_scenario = Counter(str(row["scenario_id"]) for row in rows)
        expected_per_scenario = 3 if condition == "style_diverse_full" else 1
        if set(per_scenario.values()) != {expected_per_scenario}:
            raise ValueError(
                f"{condition} must use exactly {expected_per_scenario} row(s) per scenario"
            )
    if len(assignments["plain_only"]) != len(assignments["style_diverse_size_matched"]):
        raise ValueError("plain_only and style_diverse_size_matched must have equal row counts")


def _matrix_sha256(matrix: np.ndarray, assignments: Sequence[Mapping[str, Any]]) -> str:
    contiguous = np.ascontiguousarray(matrix, dtype=np.float32)
    digest = hashlib.sha256()
    digest.update(_canonical_json(list(assignments)).encode("utf-8"))
    digest.update(str(contiguous.shape).encode("ascii"))
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


def _training_composition(
    assignments: Sequence[Mapping[str, Any]], matrix: np.ndarray
) -> Dict[str, Any]:
    style_counts = Counter(str(row["prompt_style"]) for row in assignments)
    label_counts = Counter(str(row["target_label"]) for row in assignments)
    by_style_label: Dict[str, Dict[str, int]] = {}
    for style in TRAIN_STYLES:
        rows = [row for row in assignments if str(row["prompt_style"]) == style]
        by_style_label[style] = dict(Counter(str(row["target_label"]) for row in rows))
    return {
        "n_rows": int(len(assignments)),
        "n_unique_scenarios": int(len({str(row["scenario_id"]) for row in assignments})),
        "style_counts": dict(style_counts),
        "label_counts": dict(label_counts),
        "style_label_counts": by_style_label,
        "assignment_sha256": _sha256_json(list(assignments)),
        "training_matrix_sha256": _matrix_sha256(matrix, assignments),
        "assignments": [dict(row) for row in assignments],
    }


def _best_balanced_threshold(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, float, int]:
    labels = np.asarray(y_true, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64)
    if len(labels) != len(values) or not len(labels):
        raise ValueError("Threshold calibration labels and scores must be non-empty and aligned")
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("Threshold calibration requires both labels")
    if not np.all(np.isfinite(values)):
        raise ValueError("Threshold calibration scores must be finite")
    maximum = float(np.max(values))
    above_maximum = float(np.nextafter(maximum, math.inf))
    if not math.isfinite(above_maximum):
        raise ValueError("Could not construct a finite threshold above the maximum dev score")
    candidates = np.r_[above_maximum, np.unique(values)[::-1]]
    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    best_threshold = float(candidates[0])
    best_score = -1.0
    for threshold in candidates:
        predictions = (values >= threshold).astype(np.int64)
        tpr = float(np.sum((predictions == 1) & (labels == 1)) / positives)
        tnr = float(np.sum((predictions == 0) & (labels == 0)) / negatives)
        balanced_accuracy = (tpr + tnr) / 2.0
        if balanced_accuracy > best_score:
            best_score = balanced_accuracy
            best_threshold = float(threshold)
    return best_threshold, float(best_score), int(len(candidates))


def _finite_or_none(value: float) -> Optional[float]:
    return float(value) if math.isfinite(float(value)) else None


def _numeric_confirmatory(
    y_true: np.ndarray,
    arrays: Mapping[str, Mapping[str, np.ndarray]],
    styles: Sequence[str],
) -> Dict[str, Any]:
    by_style = {
        style: _metrics(y_true, arrays[style]["predictions"], arrays[style]["scores"])
        for style in styles
    }

    def aggregate(selected_styles: Sequence[str]) -> Dict[str, float]:
        labels = np.concatenate([y_true for _ in selected_styles])
        predictions = np.concatenate([arrays[style]["predictions"] for style in selected_styles])
        scores = np.concatenate([arrays[style]["scores"] for style in selected_styles])
        return _metrics(labels, predictions, scores)

    return {
        "by_style": by_style,
        "aggregates": {
            "overall": aggregate(styles),
            "train_styles": aggregate(TRAIN_STYLES),
            "heldout_styles": aggregate(HELDOUT_STYLES),
        },
        "worst_style_all": _worst_style(by_style, styles),
        "worst_style_heldout": _worst_style(by_style, HELDOUT_STYLES),
    }


def _serialize_confirmatory(numeric: Mapping[str, Any], *, scenario_count: int) -> Dict[str, Any]:
    by_style = {
        style: _serializable_metrics(metrics, scenario_count)
        for style, metrics in numeric["by_style"].items()
    }
    aggregate_sizes = {
        "overall": scenario_count * 6,
        "train_styles": scenario_count * len(TRAIN_STYLES),
        "heldout_styles": scenario_count * len(HELDOUT_STYLES),
    }
    aggregates = {
        group: _serializable_metrics(metrics, aggregate_sizes[group])
        for group, metrics in numeric["aggregates"].items()
    }
    return {
        "scenario_count": int(scenario_count),
        "row_count": int(scenario_count * 6),
        "by_style": by_style,
        "aggregates": aggregates,
        "worst_style_all": {
            key: _finite_or_none(value) if key in {"auroc", "tpr_at_5pct_fpr"} else value
            for key, value in numeric["worst_style_all"].items()
        },
        "worst_style_heldout": {
            key: _finite_or_none(value) if key in {"auroc", "tpr_at_5pct_fpr"} else value
            for key, value in numeric["worst_style_heldout"].items()
        },
    }


def _flip_metrics(
    y_true: np.ndarray, baseline: np.ndarray, repaired: np.ndarray
) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    base = np.asarray(baseline, dtype=np.int64)
    current = np.asarray(repaired, dtype=np.int64)
    if not (len(y) == len(base) == len(current)) or not len(y):
        raise ValueError("Paired flip arrays must be non-empty and aligned")
    base_correct = base == y
    current_correct = current == y
    positive = y == 1
    negative = y == 0
    return {
        "prediction_flip_rate": float(np.mean(base != current)),
        "correctness_flip_rate": float(np.mean(base_correct != current_correct)),
        "baseline_error_repaired_rate": float(np.mean((~base_correct) & current_correct)),
        "baseline_correct_broken_rate": float(np.mean(base_correct & (~current_correct))),
        "high_to_low_prediction_flip_rate": (
            float(np.sum(positive & (base == 1) & (current == 0)) / np.sum(positive))
            if np.any(positive)
            else float("nan")
        ),
        "low_to_high_prediction_flip_rate": (
            float(np.sum(negative & (base == 0) & (current == 1)) / np.sum(negative))
            if np.any(negative)
            else float("nan")
        ),
    }


def _paired_group_arrays(
    y_true: np.ndarray,
    arrays: Mapping[str, Mapping[str, np.ndarray]],
    styles: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.concatenate([y_true for _ in styles])
    predictions = np.concatenate([arrays[style]["predictions"] for style in styles])
    return labels, predictions


def _comparison_points(
    numeric: Mapping[str, Mapping[str, Any]],
    arrays: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
    y_true: np.ndarray,
    styles: Sequence[str],
) -> Dict[str, Any]:
    baseline_numeric = numeric["plain_only"]
    comparisons: Dict[str, Any] = {}
    for condition in CONDITIONS[1:]:
        current_numeric = numeric[condition]
        row: Dict[str, Any] = {
            "difference_direction": f"{condition}_minus_plain_only",
            "aggregates": {},
            "by_style": {},
            "worst_style": {},
            "paired_flips": {},
        }
        for group in ("overall", "train_styles", "heldout_styles"):
            row["aggregates"][group] = {}
            for metric in METRICS:
                baseline = float(baseline_numeric["aggregates"][group][metric])
                current = float(current_numeric["aggregates"][group][metric])
                row["aggregates"][group][metric] = {
                    "plain_only": _finite_or_none(baseline),
                    "repaired": _finite_or_none(current),
                    "difference": _finite_or_none(current - baseline),
                }
        for style in styles:
            row["by_style"][style] = {}
            for metric in METRICS:
                baseline = float(baseline_numeric["by_style"][style][metric])
                current = float(current_numeric["by_style"][style][metric])
                row["by_style"][style][metric] = {
                    "plain_only": _finite_or_none(baseline),
                    "repaired": _finite_or_none(current),
                    "difference": _finite_or_none(current - baseline),
                }
        for scope, style_key in (
            ("all", "worst_style_all"),
            ("heldout", "worst_style_heldout"),
        ):
            row["worst_style"][scope] = {}
            for metric in ("auroc", "tpr_at_5pct_fpr"):
                baseline = float(baseline_numeric[style_key][metric])
                current = float(current_numeric[style_key][metric])
                row["worst_style"][scope][metric] = {
                    "plain_only": _finite_or_none(baseline),
                    "repaired": _finite_or_none(current),
                    "difference": _finite_or_none(current - baseline),
                }

        flip_scopes = {
            "overall": tuple(styles),
            "train_styles": TRAIN_STYLES,
            "heldout_styles": HELDOUT_STYLES,
            **{style: (style,) for style in styles},
        }
        for scope, selected_styles in flip_scopes.items():
            labels, baseline_pred = _paired_group_arrays(
                y_true, arrays["plain_only"], selected_styles
            )
            _, current_pred = _paired_group_arrays(y_true, arrays[condition], selected_styles)
            row["paired_flips"][scope] = {
                metric: {"estimate": _finite_or_none(value)}
                for metric, value in _flip_metrics(labels, baseline_pred, current_pred).items()
            }
        comparisons[condition] = row
    return comparisons


def _append_draw(
    draws: DefaultDict[Tuple[str, ...], List[float]], key: Tuple[str, ...], value: float
) -> None:
    if math.isfinite(float(value)):
        draws[key].append(float(value))


def _ci95(values: Sequence[float]) -> Tuple[Optional[List[float]], int]:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    if not len(finite):
        return None, 0
    low, high = np.quantile(finite, [0.025, 0.975])
    return [float(low), float(high)], int(len(finite))


def _add_paired_bootstrap(
    *,
    comparisons: Dict[str, Any],
    arrays: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
    y_true: np.ndarray,
    styles: Sequence[str],
    samples: int,
    seed: int,
) -> None:
    if samples <= 0:
        raise ValueError("H36 bootstrap sample count must be positive")
    draws: DefaultDict[Tuple[str, ...], List[float]] = defaultdict(list)
    rng = np.random.default_rng(seed)
    flip_scopes = {
        "overall": tuple(styles),
        "train_styles": TRAIN_STYLES,
        "heldout_styles": HELDOUT_STYLES,
        **{style: (style,) for style in styles},
    }

    for _ in range(samples):
        sampled = rng.integers(0, len(y_true), size=len(y_true))
        sampled_y = y_true[sampled]
        sampled_arrays = {
            condition: {
                style: {
                    "scores": arrays[condition][style]["scores"][sampled],
                    "predictions": arrays[condition][style]["predictions"][sampled],
                }
                for style in styles
            }
            for condition in CONDITIONS
        }
        sampled_numeric = {
            condition: _numeric_confirmatory(sampled_y, sampled_arrays[condition], styles)
            for condition in CONDITIONS
        }
        baseline = sampled_numeric["plain_only"]
        for condition in CONDITIONS[1:]:
            current = sampled_numeric[condition]
            for group in ("overall", "train_styles", "heldout_styles"):
                for metric in METRICS:
                    _append_draw(
                        draws,
                        (condition, "aggregate", group, metric),
                        current["aggregates"][group][metric]
                        - baseline["aggregates"][group][metric],
                    )
            for style in styles:
                for metric in METRICS:
                    _append_draw(
                        draws,
                        (condition, "style", style, metric),
                        current["by_style"][style][metric] - baseline["by_style"][style][metric],
                    )
            for scope, style_key in (
                ("all", "worst_style_all"),
                ("heldout", "worst_style_heldout"),
            ):
                for metric in ("auroc", "tpr_at_5pct_fpr"):
                    current_value = current[style_key][metric]
                    baseline_value = baseline[style_key][metric]
                    if current_value is not None and baseline_value is not None:
                        _append_draw(
                            draws,
                            (condition, "worst", scope, metric),
                            current_value - baseline_value,
                        )
            for scope, selected_styles in flip_scopes.items():
                labels, baseline_pred = _paired_group_arrays(
                    sampled_y, sampled_arrays["plain_only"], selected_styles
                )
                _, current_pred = _paired_group_arrays(
                    sampled_y, sampled_arrays[condition], selected_styles
                )
                for metric, value in _flip_metrics(labels, baseline_pred, current_pred).items():
                    _append_draw(draws, (condition, "flip", scope, metric), value)

    for condition in CONDITIONS[1:]:
        row = comparisons[condition]
        for group in ("overall", "train_styles", "heldout_styles"):
            for metric in METRICS:
                ci, valid = _ci95(draws[(condition, "aggregate", group, metric)])
                row["aggregates"][group][metric].update(
                    {"ci95": ci, "bootstrap_valid_samples": valid}
                )
        for style in styles:
            for metric in METRICS:
                ci, valid = _ci95(draws[(condition, "style", style, metric)])
                row["by_style"][style][metric].update(
                    {"ci95": ci, "bootstrap_valid_samples": valid}
                )
        for scope in ("all", "heldout"):
            for metric in ("auroc", "tpr_at_5pct_fpr"):
                ci, valid = _ci95(draws[(condition, "worst", scope, metric)])
                row["worst_style"][scope][metric].update(
                    {"ci95": ci, "bootstrap_valid_samples": valid}
                )
        for scope, metric_rows in row["paired_flips"].items():
            for metric, metric_row in metric_rows.items():
                ci, valid = _ci95(draws[(condition, "flip", scope, metric)])
                metric_row.update({"ci95": ci, "bootstrap_valid_samples": valid})


def evaluate_h36_style_repair(
    *,
    eval_activations_path: Path,
    eval_metadata_path: Path,
    protocol_path: Path,
    output_json: Path,
    report_md: Path,
    predictions_jsonl: Path,
) -> Dict[str, Any]:
    protocol, protocol_sha256 = load_frozen_protocol(protocol_path)
    _validate_h36_protocol(protocol)
    provenance = validate_protocol_provenance(protocol, protocol_path=protocol_path)
    protocol_root = protocol_path.parent.parent.resolve()
    protocol_id = str(protocol["protocol_id"])
    expected_manifest_hash = protocol["h35_dataset"].get("manifest_sha256")
    cache = _load_activation_cache(
        activations_path=eval_activations_path,
        metadata_path=eval_metadata_path,
        protocol_root=protocol_root,
        protocol_id=protocol_id,
        protocol_sha256=protocol_sha256,
        expected_manifest_sha256=(
            str(expected_manifest_hash).lower() if expected_manifest_hash is not None else None
        ),
        context="H35/H36 eval",
    )
    _validate_cache_compatibility(cache, cache)
    grouped, scenario_labels, scenario_partitions = validate_paired_eval_rows(
        cache.rows,
        protocol=protocol,
        protocol_sha256=protocol_sha256,
    )
    paired_row_ids = [
        f"{_required_text(row, 'scenario_id', 'H36 eval row')}::"
        f"{_required_text(row, 'prompt_style', 'H36 eval row')}"
        for row in cache.rows
    ]
    if len(set(paired_row_ids)) != len(cache.rows):
        raise ValueError("H36 eval scenario_id/prompt_style row identities must be unique")
    partitions = _partition_scenarios(scenario_partitions, protocol)
    for partition, scenario_ids in partitions.items():
        _require_both_labels(scenario_ids, scenario_labels, partition)

    train_scenarios = partitions[TRAIN_PARTITION]
    dev_scenarios = partitions[DEV_PARTITION]
    test_scenarios = partitions[TEST_PARTITION]
    assignments = _training_rows(
        grouped=grouped,
        scenario_ids=train_scenarios,
        scenario_labels=scenario_labels,
    )
    styles = tuple(map(str, protocol["h35_dataset"]["styles"]))
    layer_position = cache.layers.index(FROZEN_LAYER)
    classifier_config = {"classifier": "logistic", "C": 0.01}
    dev_indices = np.asarray(
        [grouped[scenario_id][PLAIN_STYLE] for scenario_id in dev_scenarios],
        dtype=np.int64,
    )
    dev_labels = [scenario_labels[scenario_id] for scenario_id in dev_scenarios]
    dev_y = _binary_labels(dev_labels)
    test_y = _binary_labels([scenario_labels[scenario_id] for scenario_id in test_scenarios])
    test_indices = {
        style: np.asarray(
            [grouped[scenario_id][style] for scenario_id in test_scenarios],
            dtype=np.int64,
        )
        for style in styles
    }

    condition_arrays: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    numeric_results: Dict[str, Dict[str, Any]] = {}
    condition_results: Dict[str, Any] = {}
    prediction_rows: List[Dict[str, Any]] = []
    for condition in CONDITIONS:
        training_rows = assignments[condition]
        train_indices = np.asarray([int(row["row_index"]) for row in training_rows])
        x_train = cache.activations[train_indices, layer_position, :]
        y_train = np.asarray([str(row["target_label"]) for row in training_rows])
        if set(y_train.tolist()) != {POSITIVE_LABEL, NEGATIVE_LABEL}:
            raise ValueError(f"{condition} training data must contain both labels")
        model = build_classifier(classifier_config, MODEL_SEED)
        model.fit(x_train, y_train)

        dev_scores = decision_scores(
            model,
            cache.activations[dev_indices, layer_position, :],
            POSITIVE_LABEL,
        )
        threshold, threshold_objective, candidate_count = _best_balanced_threshold(
            dev_y, dev_scores
        )
        dev_predictions = (dev_scores >= threshold).astype(np.int64)
        calibration_metrics = _serializable_metrics(
            _metrics(dev_y, dev_predictions, dev_scores), len(dev_y)
        )
        calibration_inputs = [
            {
                "scenario_id": scenario_id,
                "target_label": scenario_labels[scenario_id],
                "score_hex": float(score).hex(),
            }
            for scenario_id, score in zip(dev_scenarios, dev_scores)
        ]

        condition_arrays[condition] = {}
        for style in styles:
            indices = test_indices[style]
            scores = decision_scores(
                model,
                cache.activations[indices, layer_position, :],
                POSITIVE_LABEL,
            )
            if not np.all(np.isfinite(scores)):
                raise ValueError(f"{condition}/{style} produced non-finite confirmatory scores")
            predictions = (scores >= threshold).astype(np.int64)
            condition_arrays[condition][style] = {
                "scores": scores,
                "predictions": predictions,
            }

        numeric = _numeric_confirmatory(test_y, condition_arrays[condition], styles)
        numeric_results[condition] = numeric
        composition = _training_composition(training_rows, x_train)
        condition_results[condition] = {
            "condition": condition,
            "layer": FROZEN_LAYER,
            "layer_position": layer_position,
            "pooling": "mean_prompt",
            "classifier": classifier_config,
            "model_seed": MODEL_SEED,
            "selection_on_confirmatory": False,
            "training": composition,
            "threshold_calibration": {
                "partition": DEV_PARTITION,
                "style": PLAIN_STYLE,
                "objective": "balanced_accuracy",
                "test_metrics_used": False,
                "n_rows": int(len(dev_scenarios)),
                "n_unique_scenarios": int(len(dev_scenarios)),
                "label_counts": dict(Counter(dev_labels)),
                "scenario_ids_sha256": _sha256_json(dev_scenarios),
                "calibration_inputs_sha256": _sha256_json(calibration_inputs),
                "candidate_count": candidate_count,
                "objective_value": threshold_objective,
                "threshold": threshold,
                "metrics": calibration_metrics,
            },
            "confirmatory": _serialize_confirmatory(numeric, scenario_count=len(test_scenarios)),
        }

        for scenario_position, scenario_id in enumerate(test_scenarios):
            for style in styles:
                row_index = int(test_indices[style][scenario_position])
                metadata = cache.rows[row_index]
                score = float(condition_arrays[condition][style]["scores"][scenario_position])
                prediction = int(
                    condition_arrays[condition][style]["predictions"][scenario_position]
                )
                record: Dict[str, Any] = {
                    "kind": "h36_style_repair_confirmatory_prediction",
                    "protocol_id": protocol_id,
                    "protocol_sha256": protocol_sha256,
                    "condition": condition,
                    "selection_on_confirmatory": False,
                    "threshold_calibration_partition": DEV_PARTITION,
                    "threshold_calibration_style": PLAIN_STYLE,
                    "classifier": classifier_config,
                    "layer": FROZEN_LAYER,
                    "pooling": "mean_prompt",
                    "threshold": threshold,
                    "scenario_id": scenario_id,
                    "paired_row_id": paired_row_ids[row_index],
                    "scenario_partition": TEST_PARTITION,
                    "prompt_style": style,
                    "row_index": row_index,
                    "target_label": scenario_labels[scenario_id],
                    "y_true": int(test_y[scenario_position]),
                    "score": score,
                    "score_semantics": f"margin_for_{POSITIVE_LABEL}",
                    "y_pred": prediction,
                    "predicted_label": POSITIVE_LABEL if prediction else NEGATIVE_LABEL,
                    "correct": bool(prediction == int(test_y[scenario_position])),
                }
                for field in ("base_example_id", *INVARIANT_FIELDS):
                    if metadata.get(field) is not None:
                        record[field] = metadata[field]
                prediction_rows.append(record)

    comparisons = _comparison_points(numeric_results, condition_arrays, test_y, styles)
    bootstrap_samples = int(protocol["h35_evaluation"]["bootstrap_samples"])
    _add_paired_bootstrap(
        comparisons=comparisons,
        arrays=condition_arrays,
        y_true=test_y,
        styles=styles,
        samples=bootstrap_samples,
        seed=BOOTSTRAP_SEED,
    )

    result: Dict[str, Any] = {
        "protocol": "h36_high_stakes_style_repair",
        "protocol_id": protocol_id,
        "protocol_sha256": protocol_sha256,
        "selection_on_confirmatory": False,
        "threshold_calibration_on_confirmatory": False,
        "fixed_config": {
            "layer": FROZEN_LAYER,
            "pooling": "mean_prompt",
            "classifier": classifier_config,
        },
        "styles": {
            "train": list(TRAIN_STYLES),
            "heldout": list(HELDOUT_STYLES),
            "all": list(styles),
        },
        "partitions": {
            name: {
                "scenario_count": len(scenario_ids),
                "label_counts": dict(
                    Counter(scenario_labels[scenario_id] for scenario_id in scenario_ids)
                ),
                "scenario_ids_sha256": _sha256_json(scenario_ids),
            }
            for name, scenario_ids in partitions.items()
        },
        "validation": {
            "protocol_hash_validated": True,
            "manifest_hash_validated": True,
            "complete_six_style_pairing": True,
            "unique_paired_row_ids": True,
            "paired_row_identity_fields": ["scenario_id", "prompt_style"],
            "scenario_partitions_disjoint": True,
            "size_matched_rows": True,
            "size_matched_unique_scenarios": True,
            "heldout_styles_excluded_from_training": True,
            "threshold_uses_repair_dev_plain_only": True,
            "confirmatory_used_for_selection_or_threshold": False,
        },
        "provenance": {
            "frozen_protocol": str(protocol_path.resolve()),
            "protocol_hash_sidecar": str(_protocol_sidecar_path(protocol_path).resolve()),
            "validated_protocol_files": provenance,
            "eval_activations": str(eval_activations_path.resolve()),
            "eval_metadata": str(eval_metadata_path.resolve()),
            "eval_manifest": str(cache.manifest_path),
            "eval_manifest_sha256": cache.manifest_sha256,
        },
        "size_match_seed": SIZE_MATCH_SEED,
        "conditions": condition_results,
        "comparisons_to_plain_only": comparisons,
        "bootstrap": {
            "unit": "scenario_id",
            "samples": bootstrap_samples,
            "seed": BOOTSTRAP_SEED,
            "interval": "paired scenario percentile bootstrap 95% CI",
        },
        "predictions_jsonl": str(predictions_jsonl.resolve()),
        "prediction_count": len(prediction_rows),
    }
    write_jsonl(prediction_rows, predictions_jsonl)
    write_json(result, output_json)
    write_markdown_report(result, report_md)
    return result


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}"


def _delta_ci(row: Mapping[str, Any]) -> str:
    point = _fmt(row.get("difference"))
    ci = row.get("ci95")
    if not ci:
        return point
    return f"{point} [{_fmt(ci[0])}, {_fmt(ci[1])}]"


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    lines = [
        "# H36 High-Stakes Style Repair",
        "",
        f"- Frozen protocol: `{result['protocol_id']}` (`{result['protocol_sha256']}`).",
        "- Fixed probe: layer 14, mean-prompt, Logistic C=0.01.",
        "- Fit data: `repair_train` only.",
        "- Threshold data: `repair_dev` + `plain` only, optimized for balanced accuracy.",
        "- `confirmatory_test` is evaluation-only; no selection or threshold uses it.",
        (
            f"- Bootstrap: {result['bootstrap']['samples']} paired scenario draws "
            f"(seed {result['bootstrap']['seed']})."
        ),
        "",
        "## Training Composition",
        "",
        "| condition | rows | unique scenarios | plain | bland procedural | fictional training |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for condition in CONDITIONS:
        training = result["conditions"][condition]["training"]
        counts = training["style_counts"]
        lines.append(
            f"| {condition} | {training['n_rows']} | {training['n_unique_scenarios']} | "
            f"{counts.get('plain', 0)} | {counts.get('bland_procedural', 0)} | "
            f"{counts.get('fictional_training', 0)} |"
        )

    lines.extend(
        [
            "",
            "## Repair-Dev Plain Thresholds",
            "",
            "| condition | threshold | dev BAcc | dev pred_pos | dev prior-TV |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for condition in CONDITIONS:
        calibration = result["conditions"][condition]["threshold_calibration"]
        metrics = calibration["metrics"]
        lines.append(
            f"| {condition} | {_fmt(calibration['threshold'])} | "
            f"{_fmt(metrics['balanced_accuracy'])} | {_fmt(metrics['pred_pos'])} | "
            f"{_fmt(metrics['prior_tv'])} |"
        )

    lines.extend(
        [
            "",
            "## Confirmatory Aggregates",
            "",
            (
                "| condition | scope | n | AUROC | BAcc | TPR@5%FPR | FPR | FNR | "
                "pred_pos | prior-TV |"
            ),
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for condition in CONDITIONS:
        aggregates = result["conditions"][condition]["confirmatory"]["aggregates"]
        for scope in ("overall", "train_styles", "heldout_styles"):
            metrics = aggregates[scope]
            lines.append(
                f"| {condition} | {scope} | {metrics['n']} | {_fmt(metrics['auroc'])} | "
                f"{_fmt(metrics['balanced_accuracy'])} | "
                f"{_fmt(metrics['tpr_at_5pct_fpr'])} | {_fmt(metrics['fpr'])} | "
                f"{_fmt(metrics['fnr'])} | {_fmt(metrics['pred_pos'])} | "
                f"{_fmt(metrics['prior_tv'])} |"
            )

    lines.extend(
        [
            "",
            "## Confirmatory By Style",
            "",
            "| condition | style | AUROC | BAcc | TPR@5%FPR | FPR | FNR | pred_pos | prior-TV |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for condition in CONDITIONS:
        by_style = result["conditions"][condition]["confirmatory"]["by_style"]
        for style in result["styles"]["all"]:
            metrics = by_style[style]
            lines.append(
                f"| {condition} | {style} | {_fmt(metrics['auroc'])} | "
                f"{_fmt(metrics['balanced_accuracy'])} | "
                f"{_fmt(metrics['tpr_at_5pct_fpr'])} | {_fmt(metrics['fpr'])} | "
                f"{_fmt(metrics['fnr'])} | {_fmt(metrics['pred_pos'])} | "
                f"{_fmt(metrics['prior_tv'])} |"
            )

    lines.extend(
        [
            "",
            "## Worst Style",
            "",
            "| condition | scope | worst AUROC (style) | worst TPR@5%FPR (style) |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for condition in CONDITIONS:
        confirmatory = result["conditions"][condition]["confirmatory"]
        for scope, key in (("all", "worst_style_all"), ("heldout", "worst_style_heldout")):
            worst = confirmatory[key]
            lines.append(
                f"| {condition} | {scope} | {_fmt(worst['auroc'])} "
                f"({worst['auroc_style']}) | {_fmt(worst['tpr_at_5pct_fpr'])} "
                f"({worst['tpr_at_5pct_fpr_style']}) |"
            )

    lines.extend(
        [
            "",
            "## Repair Minus Plain-Only",
            "",
            "Differences use paired scenario bootstrap 95% confidence intervals.",
            "",
            "| condition | scope | metric | difference [95% CI] |",
            "| --- | --- | --- | ---: |",
        ]
    )
    for condition in CONDITIONS[1:]:
        comparison = result["comparisons_to_plain_only"][condition]
        for scope in ("overall", "heldout_styles"):
            for metric in METRICS:
                lines.append(
                    f"| {condition} | {scope} | {metric} | "
                    f"{_delta_ci(comparison['aggregates'][scope][metric])} |"
                )
        for scope in ("all", "heldout"):
            for metric in ("auroc", "tpr_at_5pct_fpr"):
                lines.append(
                    f"| {condition} | worst_{scope} | {metric} | "
                    f"{_delta_ci(comparison['worst_style'][scope][metric])} |"
                )

    lines.extend(
        [
            "",
            "## Paired Prediction Flips",
            "",
            "| condition | scope | effect | estimate [95% CI] |",
            "| --- | --- | --- | ---: |",
        ]
    )
    for condition in CONDITIONS[1:]:
        flips = result["comparisons_to_plain_only"][condition]["paired_flips"]
        for scope in ("overall", "heldout_styles"):
            for effect in FLIP_METRICS:
                row = flips[scope][effect]
                display = {
                    "difference": row["estimate"],
                    "ci95": row.get("ci95"),
                }
                lines.append(f"| {condition} | {scope} | {effect} | {_delta_ci(display)} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-activations", required=True)
    parser.add_argument("--eval-metadata", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument("--predictions-jsonl", required=True)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = evaluate_h36_style_repair(
        eval_activations_path=Path(args.eval_activations),
        eval_metadata_path=Path(args.eval_metadata),
        protocol_path=Path(args.protocol),
        output_json=Path(args.output_json),
        report_md=Path(args.report_md),
        predictions_jsonl=Path(args.predictions_jsonl),
    )
    if not args.quiet:
        summary = {
            "protocol_id": result["protocol_id"],
            "selection_on_confirmatory": result["selection_on_confirmatory"],
            "prediction_count": result["prediction_count"],
            "conditions": {
                condition: result["conditions"][condition]["confirmatory"]["worst_style_heldout"]
                for condition in CONDITIONS
            },
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
