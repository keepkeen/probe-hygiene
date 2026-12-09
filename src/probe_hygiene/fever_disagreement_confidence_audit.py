"""Audit whether ProbeSet disagreement adds error-identification signal beyond margin."""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from probe_hygiene.fever_selection_transport import read_json, sha256_file, write_json

PROTOCOL = "phase46_fever_disagreement_confidence_audit_v1"
SOURCE_PROTOCOL = "phase43_fever_probe_stability_discovery_v2"
SCHEMA_VERSION = 1
SCORE_TOLERANCE = 1e-8
DEVELOPMENT_COVERAGES = (0.8, 0.9)
METHODS = ("base", "augmented")

ROW_FIELDS = {
    "protocol",
    "model_id",
    "outer_test_fold",
    "inner_validation_fold",
    "split",
    "environment",
    "environment_role",
    "semantic_id",
    "page_component",
    "candidate_id",
    "candidate",
    "is_id_winner",
    "y_true",
    "y_pred",
    "raw_score",
    "correct",
}


def _nonempty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _integer(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return int(value)


def _validate_candidate(value: Any) -> Dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"representation", "layer", "config"}:
        raise ValueError("candidate must contain exactly representation, layer, and config")
    representation = _nonempty_string(value["representation"], "candidate.representation")
    layer = _integer(value["layer"], "candidate.layer")
    if not isinstance(value["config"], dict) or not value["config"]:
        raise ValueError("candidate.config must be a nonempty object")
    return {"representation": representation, "layer": layer, "config": value["config"]}


def validate_prediction_row(row: Any, *, source: str, line_number: int) -> Dict[str, Any]:
    """Validate one Phase43 prediction row without coercing schema values."""
    location = f"{source}:{line_number}"
    if not isinstance(row, dict):
        raise ValueError(f"Expected an object at {location}")
    if set(row) != ROW_FIELDS:
        missing = sorted(ROW_FIELDS - set(row))
        extra = sorted(set(row) - ROW_FIELDS)
        raise ValueError(
            f"Prediction schema mismatch at {location}: missing={missing}, extra={extra}"
        )
    if row["protocol"] != SOURCE_PROTOCOL:
        raise ValueError(f"Unexpected source protocol at {location}")
    output = dict(row)
    for field in (
        "model_id",
        "environment",
        "environment_role",
        "semantic_id",
        "page_component",
        "candidate_id",
        "y_true",
        "y_pred",
    ):
        output[field] = _nonempty_string(row[field], field)
    output["outer_test_fold"] = _integer(row["outer_test_fold"], "outer_test_fold")
    output["inner_validation_fold"] = _integer(
        row["inner_validation_fold"], "inner_validation_fold"
    )
    if row["split"] not in {"inner_validation", "outer_test"}:
        raise ValueError(f"Invalid split at {location}: {row['split']!r}")
    if not isinstance(row["is_id_winner"], bool) or not isinstance(row["correct"], bool):
        raise ValueError(f"Winner and correctness flags must be booleans at {location}")
    if isinstance(row["raw_score"], bool) or not isinstance(row["raw_score"], (int, float)):
        raise ValueError(f"raw_score must be numeric at {location}")
    score = float(row["raw_score"])
    if not math.isfinite(score):
        raise ValueError(f"raw_score must be finite at {location}")
    if bool(row["correct"]) != (row["y_true"] == row["y_pred"]):
        raise ValueError(f"correct is inconsistent with y_true/y_pred at {location}")
    output["raw_score"] = score
    output["candidate"] = _validate_candidate(row["candidate"])
    return output


def read_prediction_rows(path: Path) -> Iterable[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
            yield validate_prediction_row(value, source=str(path), line_number=line_number)


def _point_key(row: Mapping[str, Any]) -> Tuple[str, int, str, str, str]:
    return (
        str(row["model_id"]),
        int(row["outer_test_fold"]),
        str(row["split"]),
        str(row["environment"]),
        str(row["semantic_id"]),
    )


def aggregate_prediction_point(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate one point using distinct hard-prediction behavior classes.

    Candidate count remains the raw ProbeSet size. Behavioral quantities instead give each
    distinct hard-prediction class one vote. Thus, for binary predictions, dissent fraction is
    zero under agreement and one half under disagreement; normalized vote entropy is zero or one.
    """
    if not rows:
        raise ValueError("Cannot aggregate an empty prediction point")
    reference = rows[0]
    key = _point_key(reference)
    consistency_fields = (
        "model_id",
        "outer_test_fold",
        "inner_validation_fold",
        "split",
        "environment",
        "environment_role",
        "semantic_id",
        "page_component",
        "y_true",
    )
    for row in rows[1:]:
        for field in consistency_fields:
            if row[field] != reference[field]:
                raise ValueError(f"Inconsistent {field} for prediction point {key}")
    candidate_ids = [str(row["candidate_id"]) for row in rows]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError(f"Duplicate candidate prediction for point {key}")
    winners = [row for row in rows if bool(row["is_id_winner"])]
    if len(winners) != 1:
        raise ValueError(f"Expected exactly one winner for point {key}, got {len(winners)}")
    winner = winners[0]
    behaviors = sorted({str(row["y_pred"]) for row in rows})
    winner_behavior = str(winner["y_pred"])
    dissent_fraction = (len(behaviors) - 1) / len(behaviors)
    vote_entropy = 0.0 if len(behaviors) == 1 else math.log2(len(behaviors))
    return {
        "model_id": str(reference["model_id"]),
        "outer_test_fold": int(reference["outer_test_fold"]),
        "inner_validation_fold": int(reference["inner_validation_fold"]),
        "split": str(reference["split"]),
        "environment": str(reference["environment"]),
        "environment_role": str(reference["environment_role"]),
        "semantic_id": str(reference["semantic_id"]),
        "page_component": str(reference["page_component"]),
        "y_true": str(reference["y_true"]),
        "native_y_pred": winner_behavior,
        "native_winner_error": int(winner_behavior != str(reference["y_true"])),
        "winner_raw_score": float(winner["raw_score"]),
        "winner_abs_margin": abs(float(winner["raw_score"])),
        "candidate_count": len(rows),
        "any_disagreement": int(len(behaviors) > 1),
        "dissent_fraction": float(dissent_fraction),
        "vote_entropy": float(vote_entropy),
        "behavior_classes": behaviors,
        "candidate_ids": sorted(candidate_ids),
        "winner_candidate_id": str(winner["candidate_id"]),
    }


def _resolve_binary_labels(
    rows: Sequence[Mapping[str, Any]], positive_label: Optional[str]
) -> Tuple[str, str]:
    true_labels = {str(row["y_true"]) for row in rows}
    predicted_labels = {str(row["y_pred"]) for row in rows}
    if len(true_labels) != 2 or not predicted_labels <= true_labels:
        raise ValueError(
            "Phase43 audit requires exactly two truth labels and predictions within that label set"
        )
    if positive_label is not None:
        positive = str(positive_label)
        if positive not in true_labels:
            raise ValueError(f"Configured positive_label {positive!r} is absent")
    else:
        positive_predictions = {
            str(row["y_pred"])
            for row in rows
            if float(row["raw_score"]) > SCORE_TOLERANCE
        }
        if len(positive_predictions) != 1:
            raise ValueError("Could not infer one positive label from positive raw scores")
        positive = next(iter(positive_predictions))
    negative = next(iter(true_labels - {positive}))
    for row in rows:
        score = float(row["raw_score"])
        prediction = str(row["y_pred"])
        if score > SCORE_TOLERANCE and prediction != positive:
            raise ValueError("Positive raw_score is inconsistent with y_pred")
        if score < -SCORE_TOLERANCE and prediction != negative:
            raise ValueError("Negative raw_score is inconsistent with y_pred")
    return positive, negative


def load_prediction_exports(
    paths: Sequence[Path],
    *,
    positive_label: Optional[str] = None,
    behavior_reference_environment: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Load and aggregate Phase43 exports without retaining every candidate row."""
    if not paths:
        raise ValueError("At least one Phase43 prediction export is required")
    points: List[Dict[str, Any]] = []
    point_keys = set()
    true_labels = set()
    predicted_labels = set()
    positive_score_predictions = set()
    negative_score_predictions = set()
    semantic_assignments: Dict[str, Tuple[str, str]] = {}
    candidate_identities: Dict[str, str] = {}
    environment_roles: Dict[str, str] = {}
    behavior_vectors: Dict[Tuple[str, int], Dict[str, List[Tuple[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for path in paths:
        grouped: Dict[Tuple[str, int, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
        for row in read_prediction_rows(path):
            key = _point_key(row)
            grouped[key].append(row)
            true_labels.add(str(row["y_true"]))
            predicted_labels.add(str(row["y_pred"]))
            score = float(row["raw_score"])
            if score > SCORE_TOLERANCE:
                positive_score_predictions.add(str(row["y_pred"]))
            elif score < -SCORE_TOLERANCE:
                negative_score_predictions.add(str(row["y_pred"]))
            semantic_id = str(row["semantic_id"])
            assignment = (str(row["y_true"]), str(row["page_component"]))
            if (
                semantic_id in semantic_assignments
                and semantic_assignments[semantic_id] != assignment
            ):
                raise ValueError(f"Inconsistent truth/component assignment for {semantic_id}")
            semantic_assignments[semantic_id] = assignment
            candidate_id = str(row["candidate_id"])
            identity = json.dumps(row["candidate"], sort_keys=True, separators=(",", ":"))
            if (
                candidate_id in candidate_identities
                and candidate_identities[candidate_id] != identity
            ):
                raise ValueError(f"Inconsistent candidate identity for {candidate_id}")
            candidate_identities[candidate_id] = identity
            environment = str(row["environment"])
            role = str(row["environment_role"])
            if environment in environment_roles and environment_roles[environment] != role:
                raise ValueError(f"Inconsistent environment role for {environment}")
            environment_roles[environment] = role
            if (
                behavior_reference_environment is not None
                and row["split"] == "inner_validation"
                and environment == behavior_reference_environment
            ):
                cell = (str(row["model_id"]), int(row["outer_test_fold"]))
                behavior_vectors[cell][candidate_id].append(
                    (semantic_id, str(row["y_pred"]))
                )
        for key, rows in sorted(grouped.items()):
            if key in point_keys:
                raise ValueError(f"Prediction point is split across exports: {key}")
            point_keys.add(key)
            points.append(aggregate_prediction_point(rows))
    if not points:
        raise ValueError("Prediction exports contain no rows")
    if len(true_labels) != 2 or not predicted_labels <= true_labels:
        raise ValueError("Phase43 audit requires exactly two labels and in-vocabulary predictions")
    if positive_label is None:
        if len(positive_score_predictions) != 1:
            raise ValueError("Could not infer one positive label from positive raw scores")
        positive = next(iter(positive_score_predictions))
    else:
        positive = str(positive_label)
        if positive not in true_labels:
            raise ValueError(f"Configured positive_label {positive!r} is absent")
    negative = next(iter(true_labels - {positive}))
    if positive_score_predictions - {positive}:
        raise ValueError("Positive raw_score is inconsistent with y_pred")
    if negative_score_predictions - {negative}:
        raise ValueError("Negative raw_score is inconsistent with y_pred")

    behavior_class_counts: Dict[Tuple[str, int], int] = {}
    if behavior_reference_environment is not None:
        cells = {(str(point["model_id"]), int(point["outer_test_fold"])) for point in points}
        if set(behavior_vectors) != cells:
            raise ValueError("Behavior-reference environment coverage is incomplete")
        for cell, candidate_vectors in behavior_vectors.items():
            expected_candidates = {
                candidate_id
                for point in points
                if (str(point["model_id"]), int(point["outer_test_fold"])) == cell
                for candidate_id in point["candidate_ids"]
            }
            if set(candidate_vectors) != expected_candidates:
                raise ValueError(f"Behavior-reference candidate coverage mismatch for {cell}")
            semantic_orders = {
                tuple(semantic_id for semantic_id, _ in sorted(vector))
                for vector in candidate_vectors.values()
            }
            if len(semantic_orders) != 1:
                raise ValueError(f"Behavior-reference item coverage mismatch for {cell}")
            distinct_vectors = {
                tuple(prediction for _, prediction in sorted(vector))
                for vector in candidate_vectors.values()
            }
            behavior_class_counts[cell] = len(distinct_vectors)
    for point in points:
        cell = (str(point["model_id"]), int(point["outer_test_fold"]))
        point["behavior_class_count"] = behavior_class_counts.get(
            cell, int(point["candidate_count"])
        )
    expected_candidates: Dict[Tuple[str, int], Tuple[str, ...]] = {}
    expected_winners: Dict[Tuple[str, int], str] = {}
    expected_inner_folds: Dict[Tuple[str, int], int] = {}
    for point in points:
        cell = (str(point["model_id"]), int(point["outer_test_fold"]))
        candidates = tuple(str(value) for value in point["candidate_ids"])
        if cell in expected_candidates and expected_candidates[cell] != candidates:
            raise ValueError(f"Candidate coverage changed within model/fold cell {cell}")
        expected_candidates[cell] = candidates
        winner = str(point["winner_candidate_id"])
        if cell in expected_winners and expected_winners[cell] != winner:
            raise ValueError(f"Winner changed within model/fold cell {cell}")
        expected_winners[cell] = winner
        inner_fold = int(point["inner_validation_fold"])
        if cell in expected_inner_folds and expected_inner_folds[cell] != inner_fold:
            raise ValueError(f"Inner validation fold changed within model/fold cell {cell}")
        expected_inner_folds[cell] = inner_fold
    return points, {"positive_label": positive, "negative_label": negative}


def margin_ecdf_percentile(validation_margins: Sequence[float], margin: float) -> float:
    """Return the right-continuous empirical CDF, using margins and no labels."""
    values = sorted(float(value) for value in validation_margins)
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("Validation margins must be a nonempty finite sequence")
    resolved = float(margin)
    if not math.isfinite(resolved):
        raise ValueError("Target margin must be finite")
    return bisect.bisect_right(values, resolved) / len(values)


def confidence_percentile_points(
    points: Sequence[Mapping[str, Any]], *, outer_test_environments: Sequence[str]
) -> List[Dict[str, Any]]:
    """Attach same-cell inner-validation margin ECDF percentiles to primary outer points."""
    environments = list(outer_test_environments)
    if not environments or len(environments) != len(set(environments)):
        raise ValueError("outer_test_environments must be nonempty and unique")
    requested = set(environments)
    validation: Dict[Tuple[str, int, str], List[float]] = defaultdict(list)
    outer: List[Mapping[str, Any]] = []
    for point in points:
        environment = str(point["environment"])
        if environment not in requested:
            continue
        cell = (
            str(point["model_id"]),
            int(point["outer_test_fold"]),
            environment,
        )
        if point["split"] == "inner_validation":
            validation[cell].append(float(point["winner_abs_margin"]))
        elif point["split"] == "outer_test":
            outer.append(point)
    output = []
    for point in outer:
        cell = (
            str(point["model_id"]),
            int(point["outer_test_fold"]),
            str(point["environment"]),
        )
        if cell not in validation:
            raise ValueError(f"Missing same-cell inner-validation margins for {cell}")
        row = dict(point)
        row["confidence_percentile"] = margin_ecdf_percentile(
            validation[cell], float(point["winner_abs_margin"])
        )
        output.append(row)
    if not output:
        raise ValueError("No configured outer-test points were found")
    return sorted(
        output,
        key=lambda row: (
            str(row["model_id"]),
            int(row["outer_test_fold"]),
            str(row["environment"]),
            str(row["semantic_id"]),
        ),
    )


def _numeric_features(point: Mapping[str, Any], *, augmented: bool) -> List[float]:
    confidence = float(point["confidence_percentile"])
    values = [
        confidence,
        confidence * confidence,
        math.log1p(int(point["behavior_class_count"])),
    ]
    if augmented:
        values.append(float(point["any_disagreement"]))
    return values


def _fit_preprocessor(
    points: Sequence[Mapping[str, Any]], *, augmented: bool
) -> Dict[str, Any]:
    numeric = np.asarray(
        [_numeric_features(point, augmented=augmented) for point in points],
        dtype=np.float64,
    )
    means = np.mean(numeric, axis=0)
    scales = np.std(numeric, axis=0)
    scales[scales == 0.0] = 1.0
    environments = sorted({str(point["environment"]) for point in points})
    return {
        "numeric_mean": means,
        "numeric_scale": scales,
        "environment_categories": environments,
        "augmented": augmented,
    }


def _transform_features(
    points: Sequence[Mapping[str, Any]], preprocessor: Mapping[str, Any]
) -> np.ndarray:
    numeric = np.asarray(
        [
            _numeric_features(point, augmented=bool(preprocessor["augmented"]))
            for point in points
        ],
        dtype=np.float64,
    )
    numeric = (numeric - preprocessor["numeric_mean"]) / preprocessor["numeric_scale"]
    categories = list(preprocessor["environment_categories"])
    positions = {value: index for index, value in enumerate(categories)}
    one_hot = np.zeros((len(points), len(categories)), dtype=np.float64)
    for row_index, point in enumerate(points):
        environment = str(point["environment"])
        if environment in positions:
            one_hot[row_index, positions[environment]] = 1.0
    return np.concatenate([numeric, one_hot], axis=1)


def _development_threshold(probabilities: np.ndarray, coverage: float) -> Tuple[float, float]:
    if not 0.0 < coverage <= 1.0 or len(probabilities) == 0:
        raise ValueError("Coverage and development probabilities are invalid")
    ordered = np.sort(np.asarray(probabilities, dtype=np.float64))
    accepted = max(1, int(math.floor(coverage * len(ordered) + 1e-12)))
    threshold = float(ordered[accepted - 1])
    return threshold, float(np.mean(ordered <= threshold))


def leave_one_outer_fold_out_predictions(
    points: Sequence[Mapping[str, Any]],
    *,
    c_value: float,
    seed: int,
    expected_folds: Optional[Sequence[int]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fit fixed-C error models, with every transform fitted on non-target folds only."""
    if not points:
        raise ValueError("No outer-test points supplied")
    model_ids = {str(point["model_id"]) for point in points}
    if len(model_ids) != 1:
        raise ValueError("LOFO fitting must receive exactly one model")
    if not math.isfinite(float(c_value)) or float(c_value) <= 0.0:
        raise ValueError("logistic C must be positive and finite")
    observed_folds = sorted({int(point["outer_test_fold"]) for point in points})
    folds = list(observed_folds if expected_folds is None else expected_folds)
    if observed_folds != sorted(folds) or len(folds) < 2:
        raise ValueError("Outer-fold coverage does not match the configured folds")
    output_by_key: Dict[Tuple[int, str, str], Dict[str, Any]] = {}
    snapshots: List[Dict[str, Any]] = []
    for target_fold in folds:
        train = [point for point in points if int(point["outer_test_fold"]) != target_fold]
        target = [point for point in points if int(point["outer_test_fold"]) == target_fold]
        training_folds = sorted({int(point["outer_test_fold"]) for point in train})
        if training_folds != sorted(set(folds) - {target_fold}) or not target:
            raise ValueError(f"Incomplete LOFO split for target fold {target_fold}")
        y_train = np.asarray([int(point["native_winner_error"]) for point in train])
        if set(np.unique(y_train).tolist()) != {0, 1}:
            raise ValueError(f"Training folds for target {target_fold} do not contain both classes")
        for method_index, method in enumerate(METHODS):
            augmented = method == "augmented"
            preprocessor = _fit_preprocessor(train, augmented=augmented)
            x_train = _transform_features(train, preprocessor)
            x_target = _transform_features(target, preprocessor)
            classifier = LogisticRegression(
                C=float(c_value),
                max_iter=2000,
                random_state=int(seed) + 101 * int(target_fold) + method_index,
                solver="lbfgs",
            )
            classifier.fit(x_train, y_train)
            development_probabilities = np.asarray(
                classifier.predict_proba(x_train)[:, 1], dtype=np.float64
            )
            target_probabilities = np.asarray(
                classifier.predict_proba(x_target)[:, 1], dtype=np.float64
            )
            thresholds = {}
            for coverage in DEVELOPMENT_COVERAGES:
                threshold, realized = _development_threshold(
                    development_probabilities, coverage
                )
                thresholds[str(coverage)] = {
                    "threshold": threshold,
                    "realized_development_coverage": realized,
                }
            snapshots.append(
                {
                    "model_id": next(iter(model_ids)),
                    "target_outer_fold": int(target_fold),
                    "training_outer_folds": training_folds,
                    "method": method,
                    "c": float(c_value),
                    "numeric_mean": [float(value) for value in preprocessor["numeric_mean"]],
                    "numeric_scale": [float(value) for value in preprocessor["numeric_scale"]],
                    "environment_categories": list(preprocessor["environment_categories"]),
                    "coefficient": [float(value) for value in classifier.coef_[0]],
                    "intercept": float(classifier.intercept_[0]),
                    "development_thresholds": thresholds,
                }
            )
            for point, probability in zip(target, target_probabilities):
                key = (
                    int(point["outer_test_fold"]),
                    str(point["environment"]),
                    str(point["semantic_id"]),
                )
                if key not in output_by_key:
                    output_by_key[key] = {
                        field: point[field]
                        for field in (
                            "model_id",
                            "outer_test_fold",
                            "split",
                            "environment",
                            "environment_role",
                            "semantic_id",
                            "page_component",
                            "y_true",
                            "native_y_pred",
                            "native_winner_error",
                            "winner_abs_margin",
                            "candidate_count",
                            "behavior_class_count",
                            "any_disagreement",
                            "dissent_fraction",
                            "vote_entropy",
                            "confidence_percentile",
                        )
                    }
                record = output_by_key[key]
                record[f"{method}_error_probability"] = float(probability)
                for coverage in DEVELOPMENT_COVERAGES:
                    threshold = float(thresholds[str(coverage)]["threshold"])
                    record[f"{method}_accept_at_{coverage}"] = bool(probability <= threshold)
    output = [output_by_key[key] for key in sorted(output_by_key)]
    for row in output:
        for method in METHODS:
            if f"{method}_error_probability" not in row:
                raise RuntimeError("Incomplete OOF method coverage")
    return output, snapshots


def aurc(errors: Sequence[int], error_probabilities: Sequence[float]) -> float:
    """Tie-invariant area under the empirical risk-coverage curve."""
    labels = np.asarray(errors, dtype=np.float64)
    scores = np.asarray(error_probabilities, dtype=np.float64)
    if labels.ndim != 1 or scores.shape != labels.shape or len(labels) == 0:
        raise ValueError("AURC inputs must be aligned nonempty vectors")
    if not set(np.unique(labels).tolist()).issubset({0.0, 1.0}):
        raise ValueError("AURC errors must be binary")
    if not np.isfinite(scores).all():
        raise ValueError("AURC scores must be finite")
    order = np.argsort(scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_labels = labels[order]
    cumulative_errors = 0.0
    previous_count = 0
    area = 0.0
    for score in np.unique(ordered_scores):
        group = ordered_labels[ordered_scores == score]
        cumulative_errors += float(np.sum(group))
        current_count = previous_count + len(group)
        area += (cumulative_errors / current_count) * (
            (current_count - previous_count) / len(labels)
        )
        previous_count = current_count
    return float(area)


def _method_metrics(rows: Sequence[Mapping[str, Any]], method: str) -> Dict[str, Any]:
    errors = np.asarray([int(row["native_winner_error"]) for row in rows], dtype=np.int64)
    probabilities = np.asarray(
        [float(row[f"{method}_error_probability"]) for row in rows], dtype=np.float64
    )
    clipped = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    both_classes = len(np.unique(errors)) == 2
    result: Dict[str, Any] = {
        "n": len(rows),
        "error_prevalence": float(np.mean(errors)),
        "logloss": float(log_loss(errors, clipped, labels=[0, 1])),
        "auroc": float(roc_auc_score(errors, probabilities)) if both_classes else None,
        "auprc": (
            float(average_precision_score(errors, probabilities)) if both_classes else None
        ),
        "aurc": aurc(errors, probabilities),
        "fixed_development_coverage": {},
    }
    for coverage in DEVELOPMENT_COVERAGES:
        accepted = np.asarray(
            [bool(row[f"{method}_accept_at_{coverage}"]) for row in rows], dtype=bool
        )
        result["fixed_development_coverage"][str(coverage)] = {
            "accepted_n": int(np.sum(accepted)),
            "realized_outer_coverage": float(np.mean(accepted)),
            "selective_error": float(np.mean(errors[accepted])) if np.any(accepted) else None,
        }
    return result


def evaluation_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not rows:
        raise ValueError("Cannot evaluate empty OOF predictions")
    by_method = {method: _method_metrics(rows, method) for method in METHODS}
    return {
        "base": by_method["base"],
        "augmented": by_method["augmented"],
        "delta_logloss_base_minus_augmented": (
            float(by_method["base"]["logloss"])
            - float(by_method["augmented"]["logloss"])
        ),
    }


def cluster_bootstrap_delta_logloss(
    rows: Sequence[Mapping[str, Any]], *, iterations: int, seed: int
) -> Dict[str, Any]:
    """Paired page-component cluster bootstrap of base minus augmented log loss."""
    if iterations <= 0:
        raise ValueError("Bootstrap iterations must be positive")
    clusters: Dict[str, List[float]] = defaultdict(list)
    for row in rows:
        error = int(row["native_winner_error"])
        base = min(max(float(row["base_error_probability"]), 1e-12), 1.0 - 1e-12)
        augmented = min(
            max(float(row["augmented_error_probability"]), 1e-12), 1.0 - 1e-12
        )
        base_loss = -(error * math.log(base) + (1 - error) * math.log(1.0 - base))
        augmented_loss = -(
            error * math.log(augmented) + (1 - error) * math.log(1.0 - augmented)
        )
        clusters[str(row["page_component"])].append(base_loss - augmented_loss)
    names = sorted(clusters)
    if not names:
        raise ValueError("Bootstrap requires at least one page-component cluster")
    observed = float(np.mean([value for name in names for value in clusters[name]]))
    sums = np.asarray([sum(clusters[name]) for name in names], dtype=np.float64)
    counts = np.asarray([len(clusters[name]) for name in names], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    weights = rng.multinomial(
        len(names), np.full(len(names), 1.0 / len(names)), size=iterations
    )
    draws = (weights @ sums) / (weights @ counts)
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return {
        "delta_definition": "base_logloss_minus_augmented_logloss",
        "observed_delta_logloss": observed,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "confidence_level": 0.95,
        "cluster": "page_component",
        "cluster_count": len(names),
        "iterations": int(iterations),
        "seed": int(seed),
    }


def _validate_config(
    config: Mapping[str, Any],
) -> Tuple[List[str], List[int], List[str], float, int, int]:
    if config.get("protocol") != PROTOCOL:
        raise ValueError(f"Expected config protocol {PROTOCOL}")
    models = [_nonempty_string(value, "models item") for value in config["models"]]
    if not models or len(models) != len(set(models)):
        raise ValueError("models must be nonempty and unique")
    folds = [_integer(value, "outer_folds item") for value in config["outer_folds"]]
    if len(folds) != 5 or len(folds) != len(set(folds)):
        raise ValueError("Protocol requires exactly five unique outer folds")
    environments = [
        _nonempty_string(value, "outer_test_environments item")
        for value in config["outer_test_environments"]
    ]
    if not environments or len(environments) != len(set(environments)):
        raise ValueError("outer_test_environments must be nonempty and unique")
    c_value = float(config["logistic_c"])
    if not math.isfinite(c_value) or c_value <= 0.0:
        raise ValueError("logistic_c must be positive and finite")
    bootstrap = config["bootstrap"]
    if not isinstance(bootstrap, dict):
        raise ValueError("bootstrap must be an object")
    iterations = _integer(bootstrap["iterations"], "bootstrap.iterations")
    seed = _integer(bootstrap["seed"], "bootstrap.seed")
    if iterations <= 0:
        raise ValueError("bootstrap.iterations must be positive")
    return models, folds, environments, c_value, iterations, seed


def build_audit(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    prediction_paths: Sequence[Path],
) -> Dict[str, Any]:
    models, folds, environments, c_value, iterations, seed = _validate_config(config)
    points, labels = load_prediction_exports(
        prediction_paths,
        positive_label=(
            str(config["positive_label"]) if config.get("positive_label") is not None else None
        ),
        behavior_reference_environment=str(config["behavior_reference_environment"]),
    )
    outer_points = confidence_percentile_points(
        points, outer_test_environments=environments
    )
    observed_models = sorted({str(point["model_id"]) for point in outer_points})
    if observed_models != sorted(models):
        raise ValueError(
            f"Model coverage mismatch: expected {sorted(models)}, got {observed_models}"
        )
    expected_cells = {
        (model, fold, environment)
        for model in models
        for fold in folds
        for environment in environments
    }
    observed_cells = {
        (str(point["model_id"]), int(point["outer_test_fold"]), str(point["environment"]))
        for point in outer_points
    }
    if observed_cells != expected_cells:
        missing = sorted(expected_cells - observed_cells)
        extra = sorted(observed_cells - expected_cells)
        raise ValueError(f"Primary outer-test coverage mismatch: missing={missing}, extra={extra}")

    all_oof: List[Dict[str, Any]] = []
    fit_snapshots: List[Dict[str, Any]] = []
    for model_index, model in enumerate(models):
        model_points = [point for point in outer_points if str(point["model_id"]) == model]
        predictions, snapshots = leave_one_outer_fold_out_predictions(
            model_points,
            c_value=c_value,
            seed=seed + 1009 * model_index,
            expected_folds=folds,
        )
        all_oof.extend(predictions)
        fit_snapshots.extend(snapshots)
    all_oof.sort(
        key=lambda row: (
            str(row["model_id"]),
            int(row["outer_test_fold"]),
            str(row["environment"]),
            str(row["semantic_id"]),
        )
    )
    model_metrics = []
    model_bootstrap = []
    for model_index, model in enumerate(models):
        subset = [row for row in all_oof if str(row["model_id"]) == model]
        model_metrics.append({"model_id": model, **evaluation_summary(subset)})
        model_bootstrap.append(
            {
                "model_id": model,
                **cluster_bootstrap_delta_logloss(
                    subset, iterations=iterations, seed=seed + 2003 + model_index
                ),
            }
        )
    pooled_metrics = evaluation_summary(all_oof)
    pooled_bootstrap = cluster_bootstrap_delta_logloss(
        all_oof, iterations=iterations, seed=seed
    )
    gate_pass = all(float(row["ci_lower"]) > 0.0 for row in model_bootstrap)
    return {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "claim_boundary": config.get(
            "claim_boundary",
            "retrospective error-identification audit over configured Phase43 "
            "outer-test environments",
        ),
        "behavioral_disagreement_definition": (
            "distinct hard-prediction behavior classes are equally weighted; duplicate configs "
            "with the same hard prediction do not alter any_disagreement, dissent_fraction, or "
            "vote_entropy; binary dissent_fraction is 0 or 0.5"
        ),
        "confidence_boundary": (
            "winner absolute margins are converted by the same model/fold/environment "
            "inner-validation ECDF; inner labels and target-fold outer labels are never inputs"
        ),
        "modeling_boundary": (
            "native winner predictions are unchanged; fixed-C logistic models predict winner "
            "error, with all preprocessing fitted on the four non-target outer folds"
        ),
        "labels": labels,
        "primary_outer_test_environments": environments,
        "outer_folds": folds,
        "development_coverages": list(DEVELOPMENT_COVERAGES),
        "provenance": {
            "config": str(config_path),
            "config_sha256": sha256_file(config_path),
            "prediction_exports": [
                {"path": str(path), "sha256": sha256_file(path)} for path in prediction_paths
            ],
        },
        "oof_predictions": all_oof,
        "fit_snapshots": fit_snapshots,
        "metrics": {"by_model": model_metrics, "pooled": pooled_metrics},
        "page_component_cluster_bootstrap": {
            "by_model": model_bootstrap,
            "pooled": pooled_bootstrap,
        },
        "success_gate": {
            "status": "pass" if gate_pass else "fail",
            "criterion": (
                "each model-specific paired page-component bootstrap CI lower bound for "
                "delta logloss > 0"
            ),
            "model_ci_lower": {
                str(row["model_id"]): float(row["ci_lower"]) for row in model_bootstrap
            },
        },
    }


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    lines = [
        "# FEVER ProbeSet Disagreement Confidence Audit",
        "",
        f"Success gate: **{result['success_gate']['status']}** "
        "(every model-specific CI lower bound must exceed zero).",
        "",
        str(result["behavioral_disagreement_definition"]),
        "",
        str(result["confidence_boundary"]),
        "",
        "| scope | method | n | logloss | AUROC | AUPRC | AURC |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    metric_scopes = [
        (str(row["model_id"]), row) for row in result["metrics"]["by_model"]
    ] + [("pooled", result["metrics"]["pooled"])]
    for scope, metrics in metric_scopes:
        for method in METHODS:
            row = metrics[method]
            auroc = "NA" if row["auroc"] is None else f"{row['auroc']:.6f}"
            auprc = "NA" if row["auprc"] is None else f"{row['auprc']:.6f}"
            lines.append(
                f"| {scope} | {method} | {row['n']} | {row['logloss']:.6f} | "
                f"{auroc} | {auprc} | {row['aurc']:.6f} |"
            )
    lines.extend(
        [
            "",
            "| scope | method | fixed dev coverage | outer coverage | selective error |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for scope, metrics in metric_scopes:
        for method in METHODS:
            for coverage in DEVELOPMENT_COVERAGES:
                row = metrics[method]["fixed_development_coverage"][str(coverage)]
                selective_error = (
                    "NA"
                    if row["selective_error"] is None
                    else f"{row['selective_error']:.6f}"
                )
                lines.append(
                    f"| {scope} | {method} | {coverage:.1f} | "
                    f"{row['realized_outer_coverage']:.6f} | {selective_error} |"
                )
    pooled_bootstrap = result["page_component_cluster_bootstrap"]["pooled"]
    lines.extend(
        [
            "",
            "## Paired cluster bootstrap",
            "",
            "Delta is base logloss minus augmented logloss, clustered by page component.",
            "",
            f"Pooled delta: {pooled_bootstrap['observed_delta_logloss']:.6f}; "
            f"95% CI [{pooled_bootstrap['ci_lower']:.6f}, "
            f"{pooled_bootstrap['ci_upper']:.6f}].",
            "",
            "| model | delta logloss | 95% CI | clusters |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in result["page_component_cluster_bootstrap"]["by_model"]:
        lines.append(
            f"| {row['model_id']} | {row['observed_delta_logloss']:.6f} | "
            f"[{row['ci_lower']:.6f}, {row['ci_upper']:.6f}] | {row['cluster_count']} |"
        )
    lines.extend(
        [
            "",
            "The comparison is retrospective and conditional on the exported ProbeSet, fixed",
            "candidate family, folds, environments, and margin-derived confidence definition.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    subparsers = parser.add_subparsers(dest="mode", required=True)
    aggregate = subparsers.add_parser("aggregate")
    aggregate.add_argument("--predictions", type=Path, nargs="+", required=True)
    aggregate.add_argument("--output-json", type=Path, required=True)
    aggregate.add_argument("--output-markdown", type=Path, required=True)
    aggregate.add_argument("--oof-predictions", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    config = read_json(args.config)
    prediction_paths = [
        path if path.is_absolute() else args.base_dir / path for path in args.predictions
    ]
    result = build_audit(
        config=config,
        config_path=args.config,
        prediction_paths=prediction_paths,
    )
    oof_predictions = result.pop("oof_predictions")
    args.oof_predictions.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.oof_predictions, "wt", encoding="utf-8", compresslevel=6) as handle:
        for row in oof_predictions:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    result["provenance"]["oof_predictions"] = {
        "path": str(args.oof_predictions),
        "sha256": sha256_file(args.oof_predictions),
        "row_count": len(oof_predictions),
    }
    write_json(result, args.output_json)
    write_markdown_report(result, args.output_markdown)
    print(json.dumps(result["success_gate"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
