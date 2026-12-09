"""Nested FEVER comparison of standard ID-only and prompt-shift-aware selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

from probe_hygiene.activations import sha256_file
from probe_hygiene.prediction_significance import (
    exact_two_sided_sign_p,
    holm_bonferroni,
    mcnemar_chi2_p,
)
from probe_hygiene.probe import add_length_buckets, labels_for, read_jsonl
from probe_hygiene.robustness_controls import build_classifier, classifier_configs
from probe_hygiene.template_augmentation_repair import (
    discriminative_metrics,
    evaluate_predictions,
)
from probe_hygiene.threshold_margin_audit import decision_scores
from probe_hygiene.validated_config_audit import (
    binary_confusion,
    build_candidate_rows,
    config_sort_key,
    evaluate_model,
    indices_for_template_folds,
    select_row,
)

NESTED_PIPELINE_PROTOCOL = "phase38_three_template_nested_pipeline_v2"
TRUE_INNER_4FOLD_PIPELINE_PROTOCOL = (
    "phase38_three_template_nested_pipeline_true_inner_4fold_cv_v1"
)
LEGACY_NESTED_SELECTION_PROTOCOL = "single_inner_holdout_v2"
TRUE_INNER_4FOLD_SELECTION_PROTOCOL = "true_inner_4fold_cv_v1"
NESTED_SELECTION_IMPLEMENTATION = {
    "outer_fold_rotation": "inner_validation_is_previous_configured_fold",
    "candidate_training": "three_id_folds",
    "candidate_validation": "id_and_fact_check_on_one_inner_fold",
    "selection_protocols": ["id_selected", "mixed_selected"],
    "selection_tie_break": "validated_config_audit.config_sort_key_v1",
    "refit": "four_outer_development_id_folds",
    "native_classifier_thresholds": True,
}
TRUE_INNER_4FOLD_SELECTION_IMPLEMENTATION = {
    "outer_fold_rotation": "each_of_four_outer_development_folds_validates_once",
    "candidate_training": "remaining_three_outer_development_id_folds",
    "candidate_validation": "paired_id_and_fact_check_rows_on_each_inner_fold",
    "candidate_aggregation": "unweighted_mean_accuracy_across_four_inner_folds",
    "selection_protocols": ["id_selected", "mixed_selected"],
    "id_selection_order": (
        "aggregate_id_then_validated_config_audit_deterministic_order"
    ),
    "mixed_selection_order": (
        "worst_aggregate_environment_then_aggregate_mean_then_aggregate_id_then_"
        "validated_config_audit_deterministic_order"
    ),
    "refit": "four_outer_development_id_folds",
    "native_classifier_thresholds": True,
}


def selection_protocol_details(protocol: str) -> Dict[str, Any]:
    if protocol == LEGACY_NESTED_SELECTION_PROTOCOL:
        return {
            "name": "single_inner_holdout",
            "version": 2,
            "pipeline_protocol": NESTED_PIPELINE_PROTOCOL,
            "selection_implementation": NESTED_SELECTION_IMPLEMENTATION,
        }
    if protocol == TRUE_INNER_4FOLD_SELECTION_PROTOCOL:
        return {
            "name": "true_inner_4fold_cv",
            "version": 1,
            "pipeline_protocol": TRUE_INNER_4FOLD_PIPELINE_PROTOCOL,
            "selection_implementation": TRUE_INNER_4FOLD_SELECTION_IMPLEMENTATION,
        }
    raise ValueError(
        "Unknown nested selection protocol "
        f"{protocol!r}; expected {LEGACY_NESTED_SELECTION_PROTOCOL!r} or "
        f"{TRUE_INNER_4FOLD_SELECTION_PROTOCOL!r}"
    )


def canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def nested_pipeline_fingerprint(
    *,
    config: Mapping[str, Any],
    metadata_sha256_by_model: Mapping[str, str],
    activation_sha256_by_model: Mapping[str, str],
    pipeline_protocol: str = NESTED_PIPELINE_PROTOCOL,
    selection_implementation: Mapping[str, Any] = NESTED_SELECTION_IMPLEMENTATION,
) -> str:
    return canonical_json_sha256(
        {
            "protocol": str(pipeline_protocol),
            "config": dict(config),
            "metadata_sha256_by_model": dict(metadata_sha256_by_model),
            "activation_sha256_by_model": dict(activation_sha256_by_model),
            "selection_implementation": dict(selection_implementation),
        }
    )


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def write_json_atomic(data: Mapping[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(data, temporary)
    temporary.replace(path)


def write_jsonl(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def bootstrap_mean_ci_chunked(
    values: np.ndarray,
    *,
    samples: int,
    seed: int,
    batch_size: int = 128,
) -> List[float]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 0:
        raise ValueError("bootstrap requires at least one paired value")
    if samples <= 0:
        raise ValueError("bootstrap samples must be positive")
    rng = np.random.default_rng(seed)
    means = np.empty(int(samples), dtype=np.float64)
    for start in range(0, int(samples), int(batch_size)):
        stop = min(int(samples), start + int(batch_size))
        draws = rng.integers(0, len(array), size=(stop - start, len(array)))
        means[start:stop] = array[draws].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return [float(low), float(high)]


def compact_candidate(row: Mapping[str, Any]) -> Dict[str, Any]:
    metrics = row["metrics"]
    return {
        "layer": int(row["layer"]),
        "config": dict(row["config"]),
        "id_validation_accuracy": float(metrics["id_validation"]["accuracy"]),
        "cf_validation_accuracy": float(metrics["cf_validation"]["accuracy"]),
    }


def inner_fold_splits(
    folds: Sequence[int],
    *,
    outer_test_fold: int,
) -> List[Tuple[int, List[int]]]:
    fold_list = [int(item) for item in folds]
    if len(fold_list) != 5 or len(set(fold_list)) != 5:
        raise ValueError("True inner-4-fold CV requires exactly five unique folds")
    if int(outer_test_fold) not in fold_list:
        raise ValueError("outer_test_fold must be present in folds")
    development_folds = [fold for fold in fold_list if fold != int(outer_test_fold)]
    return [
        (
            validation_fold,
            [fold for fold in development_folds if fold != validation_fold],
        )
        for validation_fold in development_folds
    ]


def paired_inner_validation_indices(
    rows: Sequence[Mapping[str, Any]],
    *,
    id_template: str,
    development_shift_template: str,
    validation_fold: int,
    target: str,
) -> Dict[str, np.ndarray]:
    id_indices = indices_for_template_folds(
        rows,
        template_id=id_template,
        folds=[int(validation_fold)],
    )
    shift_indices = indices_for_template_folds(
        rows,
        template_id=development_shift_template,
        folds=[int(validation_fold)],
    )
    def paired_keys(indices: np.ndarray) -> Counter[Tuple[str, str]]:
        keys: Counter[Tuple[str, str]] = Counter()
        for index in indices:
            row = rows[int(index)]
            semantic_id = str(row.get("semantic_id") or "").strip()
            if not semantic_id:
                raise ValueError(
                    f"Inner validation row {int(index)} has no semantic_id"
                )
            keys[(semantic_id, str(row[target]))] += 1
        return keys

    id_pairs = paired_keys(id_indices)
    shift_pairs = paired_keys(shift_indices)
    if not id_indices.size or id_pairs != shift_pairs:
        raise ValueError(
            "Inner ID and development-shift validation rows must be non-empty and paired "
            f"by semantic_id and {target} for fold {validation_fold}"
        )
    return {
        "id_validation": id_indices,
        "cf_validation": shift_indices,
    }


def aggregate_inner_fold_candidates(
    candidates_by_validation_fold: Mapping[int, Sequence[Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    if not candidates_by_validation_fold:
        raise ValueError("No inner-fold candidates to aggregate")
    fold_items = [
        (int(fold), list(candidates))
        for fold, candidates in candidates_by_validation_fold.items()
    ]
    reference_order = [config_key(row) for row in fold_items[0][1]]
    if not reference_order:
        raise ValueError("No candidate rows available on the first inner fold")
    if len(set(reference_order)) != len(reference_order):
        raise ValueError("Candidate layer/config identities must be unique")
    rows_by_fold: Dict[int, Dict[Tuple[int, str], Mapping[str, Any]]] = {}
    for fold, candidates in fold_items:
        keyed = {config_key(row): row for row in candidates}
        if set(keyed) != set(reference_order) or len(keyed) != len(candidates):
            raise ValueError("Every inner fold must contain the same unique candidate grid")
        rows_by_fold[fold] = keyed

    aggregated: List[Dict[str, Any]] = []
    for key in reference_order:
        reference = rows_by_fold[fold_items[0][0]][key]
        inner_metrics = []
        for fold, _ in fold_items:
            metrics = rows_by_fold[fold][key]["metrics"]
            inner_metrics.append(
                {
                    "inner_validation_fold": int(fold),
                    "id_validation_accuracy": float(metrics["id_validation"]["accuracy"]),
                    "cf_validation_accuracy": float(metrics["cf_validation"]["accuracy"]),
                }
            )
        id_accuracy = float(
            np.mean([row["id_validation_accuracy"] for row in inner_metrics])
        )
        cf_accuracy = float(
            np.mean([row["cf_validation_accuracy"] for row in inner_metrics])
        )
        aggregated.append(
            {
                "layer": int(reference["layer"]),
                "layer_pos": int(reference.get("layer_pos", reference["layer"])),
                "config": dict(reference["config"]),
                "metrics": {
                    "id_validation": {"accuracy": id_accuracy},
                    "cf_validation": {"accuracy": cf_accuracy},
                },
                "inner_fold_metrics": inner_metrics,
            }
        )
    return aggregated


def select_aggregated_candidate(
    rows: Sequence[Mapping[str, Any]],
    protocol: str,
) -> Mapping[str, Any]:
    if not rows:
        raise ValueError(f"No aggregated candidate rows available for protocol {protocol}")

    def key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
        metrics = row["metrics"]
        id_accuracy = float(metrics["id_validation"]["accuracy"])
        cf_accuracy = float(metrics["cf_validation"]["accuracy"])
        deterministic = config_sort_key(row, "id_selected")[1:]
        if protocol == "id_selected":
            return (id_accuracy, *deterministic)
        if protocol == "mixed_selected":
            return (
                min(id_accuracy, cf_accuracy),
                (id_accuracy + cf_accuracy) / 2.0,
                id_accuracy,
                *deterministic,
            )
        raise ValueError(f"Unknown aggregated selection protocol: {protocol}")

    return max(rows, key=key)


def build_candidate_rows_exact(
    *,
    activations: np.ndarray,
    layer_positions: Mapping[int, int],
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    eval_indices_by_name: Mapping[str, np.ndarray],
    layers: Sequence[int],
    configs: Sequence[Mapping[str, Any]],
    target: str,
    seed: int,
    positive_label: str,
    candidate_jobs: int,
    feature_cache: Optional[Dict[Tuple[int, int], Dict[str, Any]]] = None,
    feature_cache_key: Optional[int] = None,
    classifier_builder: Callable[[Mapping[str, Any], int], Any] = build_classifier,
) -> List[Dict[str, Any]]:
    """Fit the unchanged grid while caching label-independent scaled features."""
    if candidate_jobs <= 0:
        raise ValueError("candidate_jobs must be positive")
    if candidate_jobs == 1 and classifier_builder is build_classifier:
        return build_candidate_rows(
            activations=activations,
            layer_positions=layer_positions,
            rows=rows,
            train_indices=train_indices,
            eval_indices_by_name=eval_indices_by_name,
            layers=layers,
            configs=configs,
            target=target,
            seed=seed,
            positive_label=positive_label,
            bootstrap_iterations=0,
        )
    if feature_cache is None:
        feature_cache = {}
    cache_prefix = int(feature_cache_key) if feature_cache_key is not None else -1
    scaled_by_layer: Dict[int, Dict[str, Any]] = {}
    y_train = labels_for(rows, train_indices, target)
    for layer in layers:
        layer = int(layer)
        cache_key = (cache_prefix, layer)
        cached = feature_cache.get(cache_key)
        if cached is None:
            layer_pos = int(layer_positions[layer])
            scaler = StandardScaler()
            x_train = scaler.fit_transform(activations[train_indices, layer_pos, :])
            x_eval = {
                name: scaler.transform(activations[indices, layer_pos, :])
                for name, indices in eval_indices_by_name.items()
            }
            cached = {
                "layer_pos": layer_pos,
                "x_train": x_train,
                "x_eval": x_eval,
            }
            feature_cache[cache_key] = cached
        scaled_by_layer[layer] = cached
    tasks = [(int(layer), dict(config)) for layer in layers for config in configs]

    def fit_task(task: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        layer, config = task
        features = scaled_by_layer[layer]
        pipeline = classifier_builder(config, seed)
        estimator = pipeline.steps[-1][1]
        estimator.fit(features["x_train"], y_train)
        metrics: Dict[str, Any] = {}
        for name, indices in eval_indices_by_name.items():
            if len(indices) == 0:
                continue
            metrics[name] = evaluate_model(
                estimator,
                features["x_eval"][name],
                labels_for(rows, indices, target),
                y_train_reference=y_train,
                positive_label=positive_label,
                seed=seed + len(name),
                bootstrap_iterations=0,
            )
        return {
            "layer": layer,
            "layer_pos": int(features["layer_pos"]),
            "config": config,
            "metrics": metrics,
        }

    with ThreadPoolExecutor(max_workers=min(int(candidate_jobs), len(tasks))) as executor:
        return list(executor.map(fit_task, tasks))


def selected_record(
    *,
    model_id: str,
    run_id: str,
    protocol: str,
    outer_test_fold: int,
    inner_validation_fold: int,
    train_folds: Sequence[int],
    refit_folds: Sequence[int],
    row: Mapping[str, Any],
) -> Dict[str, Any]:
    compact = compact_candidate(row)
    return {
        "model_id": model_id,
        "run_id": run_id,
        "selection_protocol": protocol,
        "outer_test_fold": int(outer_test_fold),
        "inner_validation_fold": int(inner_validation_fold),
        "inner_train_folds": [int(item) for item in train_folds],
        "refit_folds": [int(item) for item in refit_folds],
        **compact,
        "selection_score": (
            compact["id_validation_accuracy"]
            if protocol == "id_selected"
            else min(
                compact["id_validation_accuracy"],
                compact["cf_validation_accuracy"],
            )
        ),
    }


def selected_inner_cv_record(
    *,
    model_id: str,
    protocol: str,
    outer_test_fold: int,
    inner_splits: Sequence[Tuple[int, Sequence[int]]],
    refit_folds: Sequence[int],
    row: Mapping[str, Any],
) -> Dict[str, Any]:
    compact = compact_candidate(row)
    id_accuracy = compact["id_validation_accuracy"]
    cf_accuracy = compact["cf_validation_accuracy"]
    return {
        "model_id": model_id,
        "run_id": "nested",
        "selection_protocol": protocol,
        "outer_test_fold": int(outer_test_fold),
        "inner_validation_folds": [int(validation) for validation, _ in inner_splits],
        "inner_train_folds_by_validation_fold": {
            str(int(validation)): [int(item) for item in train_folds]
            for validation, train_folds in inner_splits
        },
        "refit_folds": [int(item) for item in refit_folds],
        **compact,
        "selection_score": (
            id_accuracy if protocol == "id_selected" else min(id_accuracy, cf_accuracy)
        ),
        "aggregate_mean_validation_accuracy": (id_accuracy + cf_accuracy) / 2.0,
    }


def config_key(row: Mapping[str, Any]) -> Tuple[int, str]:
    return int(row["layer"]), json.dumps(row["config"], sort_keys=True)


def checkpoint_fingerprint(
    *,
    model_spec: Mapping[str, Any],
    templates: Sequence[str],
    folds: Sequence[int],
    configs: Sequence[Mapping[str, Any]],
    target: str,
    positive_label: str,
    seed: int,
    protocol_version: str = NESTED_PIPELINE_PROTOCOL,
    selection_implementation: Mapping[str, Any] = NESTED_SELECTION_IMPLEMENTATION,
) -> str:
    payload = {
        "model_spec": dict(model_spec),
        "templates": [str(item) for item in templates],
        "folds": [int(item) for item in folds],
        "configs": [dict(item) for item in configs],
        "target": str(target),
        "positive_label": str(positive_label),
        "seed": int(seed),
        "protocol_version": str(protocol_version),
        "selection_implementation": dict(selection_implementation),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def prediction_metrics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    train_counts: Mapping[str, int],
    positive_label: str,
) -> Dict[str, Any]:
    confusion = binary_confusion(y_true.tolist(), y_pred.tolist(), positive_label)
    false_positive = int(confusion["false_positive"])
    true_negative = int(confusion["true_negative"])
    false_negative = int(confusion["false_negative"])
    true_positive = int(confusion["true_positive"])
    return {
        **evaluate_predictions(
            y_true=y_true,
            y_pred=y_pred,
            train_counts=train_counts,
            positive_label=positive_label,
        ),
        **discriminative_metrics(
            y_true=y_true,
            scores=scores,
            positive_label=positive_label,
        ),
        **confusion,
        "false_positive_rate": (
            float(false_positive / (false_positive + true_negative))
            if false_positive + true_negative
            else None
        ),
        "false_negative_rate": (
            float(false_negative / (false_negative + true_positive))
            if false_negative + true_positive
            else None
        ),
    }


def foldwise_discriminative_metrics(
    *,
    y_true: np.ndarray,
    scores: np.ndarray,
    outer_folds: np.ndarray,
    positive_label: str,
) -> Dict[str, Any]:
    """Aggregate ranking metrics without comparing scores from different fitted probes."""
    if not (len(y_true) == len(scores) == len(outer_folds)):
        raise ValueError("Foldwise metric inputs must have equal length")
    fold_rows: List[Dict[str, Any]] = []
    for fold in sorted({int(item) for item in outer_folds.tolist()}):
        mask = outer_folds == fold
        metrics = discriminative_metrics(
            y_true=y_true[mask],
            scores=scores[mask],
            positive_label=positive_label,
        )
        fold_rows.append(
            {
                "outer_test_fold": int(fold),
                "n": int(np.sum(mask)),
                **metrics,
            }
        )

    def weighted(metric: str) -> Optional[float]:
        available = [row for row in fold_rows if row[metric] is not None]
        if not available:
            return None
        weight = sum(int(row["n"]) for row in available)
        return float(sum(float(row[metric]) * int(row["n"]) for row in available) / weight)

    return {
        "auroc": weighted("auroc"),
        "auprc": weighted("auprc"),
        "discriminative_metric_aggregation": "outer_fold_size_weighted_mean",
        "fold_discriminative_metrics": fold_rows,
    }


def fit_selected_protocols(
    *,
    model_id: str,
    run_id: str,
    activations: np.ndarray,
    layer_positions: Mapping[int, int],
    rows: Sequence[Mapping[str, Any]],
    selected_by_protocol: Mapping[str, Mapping[str, Any]],
    train_indices: np.ndarray,
    test_fold: int,
    validation_fold: int,
    train_folds: Sequence[int],
    refit_folds: Sequence[int],
    templates: Sequence[str],
    target: str,
    positive_label: str,
    seed: int,
    classifier_builder: Callable[[Mapping[str, Any], int], Any] = build_classifier,
    inner_splits: Optional[Sequence[Tuple[int, Sequence[int]]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    y_train = labels_for(rows, train_indices, target)
    train_counts = Counter(str(item) for item in y_train.tolist())
    model_cache: Dict[Tuple[int, str], Any] = {}
    prediction_rows: List[Dict[str, Any]] = []
    metric_rows: List[Dict[str, Any]] = []
    if inner_splits is None:
        metric_selection_metadata = {"inner_validation_fold": int(validation_fold)}
        prediction_selection_metadata = {
            **metric_selection_metadata,
            "inner_train_folds": [int(item) for item in train_folds],
        }
    else:
        metric_selection_metadata = {
            "inner_validation_folds": [
                int(validation) for validation, _ in inner_splits
            ]
        }
        prediction_selection_metadata = {
            **metric_selection_metadata,
            "inner_train_folds_by_validation_fold": {
                str(int(validation)): [int(item) for item in split_train_folds]
                for validation, split_train_folds in inner_splits
            },
        }

    for protocol, selected in selected_by_protocol.items():
        layer = int(selected["layer"])
        key = config_key(selected)
        if key not in model_cache:
            model = classifier_builder(selected["config"], seed + int(test_fold))
            model.fit(activations[train_indices, layer_positions[layer], :], y_train)
            model_cache[key] = model
        model = model_cache[key]
        for template in templates:
            eval_indices = indices_for_template_folds(
                rows,
                template_id=str(template),
                folds=[int(test_fold)],
            )
            if len(eval_indices) == 0:
                raise ValueError(f"Empty test slice for fold={test_fold}, template={template}")
            x_eval = activations[eval_indices, layer_positions[layer], :]
            y_true = labels_for(rows, eval_indices, target)
            y_pred = np.asarray(model.predict(x_eval))
            scores = decision_scores(model, x_eval, positive_label)
            metrics = prediction_metrics(
                y_true=y_true,
                y_pred=y_pred,
                scores=scores,
                train_counts=train_counts,
                positive_label=positive_label,
            )
            metric_rows.append(
                {
                    "model_id": model_id,
                    "run_id": run_id,
                    "selection_protocol": protocol,
                    "outer_test_fold": int(test_fold),
                    **metric_selection_metadata,
                    "eval_template": str(template),
                    "layer": layer,
                    "config": dict(selected["config"]),
                    **metrics,
                }
            )
            for index, true, pred, score in zip(eval_indices, y_true, y_pred, scores):
                metadata = rows[int(index)]
                prediction_rows.append(
                    {
                        "model_id": model_id,
                        "run_id": run_id,
                        "selection_protocol": protocol,
                        "outer_test_fold": int(test_fold),
                        **prediction_selection_metadata,
                        "refit_folds": [int(item) for item in refit_folds],
                        "eval_template": str(template),
                        "layer": layer,
                        "config": dict(selected["config"]),
                        "row_index": int(index),
                        "semantic_id": str(metadata.get("semantic_id")),
                        **(
                            {"question_id": metadata["question_id"]}
                            if metadata.get("question_id") not in {None, ""}
                            else {}
                        ),
                        "example_id": str(metadata.get("example_id")),
                        "evidence_wiki_url": metadata.get("evidence_wiki_url"),
                        "topic": metadata.get("topic"),
                        "y_true": str(true),
                        "y_pred": str(pred),
                        "score": float(score),
                        "correct": bool(str(true) == str(pred)),
                    }
                )
    return prediction_rows, metric_rows


def build_model_audit(
    *,
    model_spec: Mapping[str, Any],
    base_dir: Path,
    templates: Sequence[str],
    folds: Sequence[int],
    current_test_fold: int,
    configs: Sequence[Mapping[str, Any]],
    target: str,
    positive_label: str,
    seed: int,
    candidate_jobs: int,
    checkpoint_dir: Optional[Path] = None,
    pipeline_protocol: Optional[str] = None,
    nested_selection_protocol: str = LEGACY_NESTED_SELECTION_PROTOCOL,
    log_prefix: str = "phase38",
    include_current_split: bool = True,
    classifier_builder: Callable[[Mapping[str, Any], int], Any] = build_classifier,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    protocol_details = selection_protocol_details(nested_selection_protocol)
    resolved_pipeline_protocol = str(
        pipeline_protocol or protocol_details["pipeline_protocol"]
    )
    selection_implementation = protocol_details["selection_implementation"]
    model_id = str(model_spec["model_id"])
    activations_path = resolve_path(base_dir, str(model_spec["activations"]))
    metadata_path = resolve_path(base_dir, str(model_spec["metadata"]))
    activations_sha256 = sha256_file(activations_path)
    expected_activations_sha256 = model_spec.get("activations_sha256")
    if (
        expected_activations_sha256 is not None
        and str(expected_activations_sha256) != activations_sha256
    ):
        raise ValueError(f"{model_id} activations SHA-256 mismatch")
    arrays = np.load(activations_path)
    activations = arrays["activations"].astype(np.float32)
    available_layers = [int(item) for item in arrays["layers"].tolist()]
    layer_positions = {layer: pos for pos, layer in enumerate(available_layers)}
    layers = [int(item) for item in model_spec["layers"]]
    missing = sorted(set(layers) - set(available_layers))
    if missing:
        raise ValueError(f"{model_id} is missing requested layers: {missing}")
    rows = read_jsonl(metadata_path)
    metadata_sha256 = sha256_file(metadata_path)
    expected_metadata_sha256 = model_spec.get("metadata_sha256")
    if expected_metadata_sha256 is not None and str(expected_metadata_sha256) != metadata_sha256:
        raise ValueError(f"{model_id} metadata SHA-256 mismatch")
    add_length_buckets(rows)
    if len(rows) != int(activations.shape[0]):
        raise ValueError(
            f"{model_id} metadata/activation mismatch: {len(rows)} vs {activations.shape[0]}"
        )

    fold_list = [int(item) for item in folds]
    if int(current_test_fold) not in fold_list:
        raise ValueError("current_test_fold must be present in folds")
    all_predictions: List[Dict[str, Any]] = []
    fold_metrics: List[Dict[str, Any]] = []
    selections: List[Dict[str, Any]] = []
    candidate_summaries: List[Dict[str, Any]] = []
    train_template, cf_template = str(templates[0]), str(templates[1])
    fingerprint = checkpoint_fingerprint(
        model_spec=model_spec,
        templates=templates,
        folds=folds,
        configs=configs,
        target=target,
        positive_label=positive_label,
        seed=seed,
        protocol_version=resolved_pipeline_protocol,
        selection_implementation=selection_implementation,
    )
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for outer_index, test_fold in enumerate(fold_list):
        checkpoint_path = (
            checkpoint_dir / f"{model_id}_outer_fold_{test_fold}.json"
            if checkpoint_dir is not None
            else None
        )
        if checkpoint_path is not None and checkpoint_path.exists():
            with checkpoint_path.open("r", encoding="utf-8") as handle:
                checkpoint = json.load(handle)
            if str(checkpoint.get("fingerprint")) != fingerprint:
                raise ValueError(f"Checkpoint fingerprint mismatch: {checkpoint_path}")
            selections.extend(checkpoint["selections"])
            candidate_summaries.append(checkpoint["candidate_summary"])
            fold_metrics.extend(checkpoint["fold_metrics"])
            all_predictions.extend(checkpoint["predictions"])
            print(
                f"[{log_prefix}] {model_id} outer fold {test_fold}: resumed checkpoint",
                file=sys.stderr,
                flush=True,
            )
            continue
        print(
            f"[{log_prefix}] {model_id} outer fold {test_fold}: fitting candidate grid",
            file=sys.stderr,
            flush=True,
        )
        refit_folds = [fold for fold in fold_list if fold != int(test_fold)]
        if nested_selection_protocol == LEGACY_NESTED_SELECTION_PROTOCOL:
            validation_fold = fold_list[(outer_index - 1) % len(fold_list)]
            train_folds = [
                fold
                for fold in fold_list
                if fold not in {int(test_fold), int(validation_fold)}
            ]
            train_indices = indices_for_template_folds(
                rows,
                template_id=train_template,
                folds=train_folds,
            )
            validation_indices = {
                "id_validation": indices_for_template_folds(
                    rows,
                    template_id=train_template,
                    folds=[validation_fold],
                ),
                "cf_validation": indices_for_template_folds(
                    rows,
                    template_id=cf_template,
                    folds=[validation_fold],
                ),
            }
            candidates = build_candidate_rows_exact(
                activations=activations,
                layer_positions=layer_positions,
                rows=rows,
                train_indices=train_indices,
                eval_indices_by_name=validation_indices,
                layers=layers,
                configs=configs,
                target=target,
                seed=seed + int(test_fold),
                positive_label=positive_label,
                candidate_jobs=candidate_jobs,
                feature_cache_key=int(test_fold),
                classifier_builder=classifier_builder,
            )
            selected_by_protocol = {
                "id_selected": select_row(candidates, "id_selected"),
                "mixed_selected": select_row(candidates, "mixed_selected"),
            }
            candidate_summary = {
                "outer_test_fold": int(test_fold),
                "inner_validation_fold": int(validation_fold),
                "inner_train_folds": train_folds,
                "candidates": [compact_candidate(row) for row in candidates],
            }
            inner_splits: Optional[List[Tuple[int, List[int]]]] = None
        else:
            inner_splits = inner_fold_splits(
                fold_list,
                outer_test_fold=int(test_fold),
            )
            candidates_by_validation_fold: Dict[int, List[Dict[str, Any]]] = {}
            feature_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
            for inner_index, (validation_fold, train_folds) in enumerate(inner_splits):
                train_indices = indices_for_template_folds(
                    rows,
                    template_id=train_template,
                    folds=train_folds,
                )
                validation_indices = paired_inner_validation_indices(
                    rows,
                    id_template=train_template,
                    development_shift_template=cf_template,
                    validation_fold=validation_fold,
                    target=target,
                )
                candidates_by_validation_fold[validation_fold] = build_candidate_rows_exact(
                    activations=activations,
                    layer_positions=layer_positions,
                    rows=rows,
                    train_indices=train_indices,
                    eval_indices_by_name=validation_indices,
                    layers=layers,
                    configs=configs,
                    target=target,
                    seed=seed + int(test_fold),
                    positive_label=positive_label,
                    candidate_jobs=candidate_jobs,
                    feature_cache=feature_cache,
                    feature_cache_key=inner_index,
                    classifier_builder=classifier_builder,
                )
            candidates = aggregate_inner_fold_candidates(candidates_by_validation_fold)
            selected_by_protocol = {
                "id_selected": select_aggregated_candidate(candidates, "id_selected"),
                "mixed_selected": select_aggregated_candidate(
                    candidates, "mixed_selected"
                ),
            }
            candidate_summary = {
                "outer_test_fold": int(test_fold),
                "inner_validation_folds": [
                    int(validation) for validation, _ in inner_splits
                ],
                "inner_train_folds_by_validation_fold": {
                    str(int(validation)): [int(item) for item in split_train_folds]
                    for validation, split_train_folds in inner_splits
                },
                "candidate_aggregation": (
                    "unweighted_mean_accuracy_across_four_inner_folds"
                ),
                "candidates": [
                    {
                        **compact_candidate(row),
                        "inner_fold_metrics": list(row["inner_fold_metrics"]),
                    }
                    for row in candidates
                ],
            }
            validation_fold = inner_splits[0][0]
            train_folds = inner_splits[0][1]
        fold_selections: List[Dict[str, Any]] = []
        fold_predictions: List[Dict[str, Any]] = []
        fold_metric_rows: List[Dict[str, Any]] = []

        nested_refit_indices = indices_for_template_folds(
            rows,
            template_id=train_template,
            folds=refit_folds,
        )
        for protocol, selected in selected_by_protocol.items():
            if inner_splits is None:
                selection = selected_record(
                    model_id=model_id,
                    run_id="nested",
                    protocol=protocol,
                    outer_test_fold=test_fold,
                    inner_validation_fold=validation_fold,
                    train_folds=train_folds,
                    refit_folds=refit_folds,
                    row=selected,
                )
            else:
                selection = selected_inner_cv_record(
                    model_id=model_id,
                    protocol=protocol,
                    outer_test_fold=test_fold,
                    inner_splits=inner_splits,
                    refit_folds=refit_folds,
                    row=selected,
                )
            fold_selections.append(selection)
        predictions, metrics = fit_selected_protocols(
            model_id=model_id,
            run_id="nested",
            activations=activations,
            layer_positions=layer_positions,
            rows=rows,
            selected_by_protocol=selected_by_protocol,
            train_indices=nested_refit_indices,
            test_fold=test_fold,
            validation_fold=validation_fold,
            train_folds=train_folds,
            refit_folds=refit_folds,
            templates=templates,
            target=target,
            positive_label=positive_label,
            seed=seed,
            classifier_builder=classifier_builder,
            inner_splits=inner_splits,
        )
        fold_predictions.extend(predictions)
        fold_metric_rows.extend(metrics)

        if (
            include_current_split
            and nested_selection_protocol == LEGACY_NESTED_SELECTION_PROTOCOL
            and int(test_fold) == int(current_test_fold)
        ):
            for protocol, selected in selected_by_protocol.items():
                fold_selections.append(
                    selected_record(
                        model_id=model_id,
                        run_id="current_split",
                        protocol=protocol,
                        outer_test_fold=test_fold,
                        inner_validation_fold=validation_fold,
                        train_folds=train_folds,
                        refit_folds=train_folds,
                        row=selected,
                    )
                )
            current_predictions, current_metrics = fit_selected_protocols(
                model_id=model_id,
                run_id="current_split",
                activations=activations,
                layer_positions=layer_positions,
                rows=rows,
                selected_by_protocol=selected_by_protocol,
                train_indices=train_indices,
                test_fold=test_fold,
                validation_fold=validation_fold,
                train_folds=train_folds,
                refit_folds=train_folds,
                templates=templates,
                target=target,
                positive_label=positive_label,
                seed=seed,
                classifier_builder=classifier_builder,
            )
            fold_predictions.extend(current_predictions)
            fold_metric_rows.extend(current_metrics)

        if checkpoint_path is not None:
            write_json_atomic(
                {
                    "fingerprint": fingerprint,
                    "pipeline_protocol": resolved_pipeline_protocol,
                    "nested_selection_protocol": {
                        "name": str(protocol_details["name"]),
                        "version": int(protocol_details["version"]),
                    },
                    "model_id": model_id,
                    "outer_test_fold": int(test_fold),
                    "candidate_summary": candidate_summary,
                    "selections": fold_selections,
                    "fold_metrics": fold_metric_rows,
                    "predictions": fold_predictions,
                },
                checkpoint_path,
            )
        selections.extend(fold_selections)
        candidate_summaries.append(candidate_summary)
        fold_metrics.extend(fold_metric_rows)
        all_predictions.extend(fold_predictions)
        print(
            f"[{log_prefix}] {model_id} outer fold {test_fold}: checkpoint complete",
            file=sys.stderr,
            flush=True,
        )

    fixed_baseline = model_spec.get("fixed_baseline")
    if fixed_baseline is not None:
        fixed_layer = int(fixed_baseline["layer"])
        if fixed_layer not in layer_positions:
            raise ValueError(f"{model_id} fixed baseline layer {fixed_layer} is unavailable")
        fixed_selected = {
            "layer": fixed_layer,
            "config": dict(fixed_baseline["config"]),
        }
        for outer_index, test_fold in enumerate(fold_list):
            validation_fold = fold_list[(outer_index - 1) % len(fold_list)]
            refit_folds = [fold for fold in fold_list if fold != test_fold]
            train_indices = indices_for_template_folds(
                rows,
                template_id=train_template,
                folds=refit_folds,
            )
            fixed_predictions, fixed_metrics = fit_selected_protocols(
                model_id=model_id,
                run_id="nested_fixed",
                activations=activations,
                layer_positions=layer_positions,
                rows=rows,
                selected_by_protocol={"fixed_baseline": fixed_selected},
                train_indices=train_indices,
                test_fold=test_fold,
                validation_fold=validation_fold,
                train_folds=refit_folds,
                refit_folds=refit_folds,
                templates=templates,
                target=target,
                positive_label=positive_label,
                seed=seed,
                classifier_builder=classifier_builder,
            )
            all_predictions.extend(fixed_predictions)
            fold_metrics.extend(fixed_metrics)

    return (
        {
            "model_id": model_id,
            "activations": str(activations_path),
            "activations_sha256": activations_sha256,
            "metadata": str(metadata_path),
            "metadata_sha256": metadata_sha256,
            "pipeline_protocol": resolved_pipeline_protocol,
            "nested_selection_protocol": {
                "name": str(protocol_details["name"]),
                "version": int(protocol_details["version"]),
            },
            "fixed_baseline": dict(fixed_baseline) if fixed_baseline is not None else None,
            "available_layers": available_layers,
            "layers": layers,
            "selections": selections,
            "candidate_summaries": candidate_summaries,
            "fold_metrics": fold_metrics,
        },
        all_predictions,
    )


def aggregate_metrics(
    predictions: Sequence[Mapping[str, Any]],
    *,
    positive_label: str,
) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, str, str], List[Mapping[str, Any]]] = {}
    for row in predictions:
        key = (
            str(row["model_id"]),
            str(row["run_id"]),
            str(row["selection_protocol"]),
            str(row["eval_template"]),
        )
        grouped.setdefault(key, []).append(row)
    output: List[Dict[str, Any]] = []
    for key, group in sorted(grouped.items()):
        y_true = np.asarray([str(row["y_true"]) for row in group])
        y_pred = np.asarray([str(row["y_pred"]) for row in group])
        scores = np.asarray([float(row["score"]) for row in group], dtype=np.float64)
        outer_folds = np.asarray([int(row["outer_test_fold"]) for row in group], dtype=np.int64)
        counts = Counter(str(item) for item in y_true.tolist())
        metrics = prediction_metrics(
            y_true=y_true,
            y_pred=y_pred,
            scores=scores,
            train_counts=counts,
            positive_label=positive_label,
        )
        prediction_label_tv = metrics.pop("prior_shift_tv_from_train")
        metrics.update(
            foldwise_discriminative_metrics(
                y_true=y_true,
                scores=scores,
                outer_folds=outer_folds,
                positive_label=positive_label,
            )
        )
        output.append(
            {
                "model_id": key[0],
                "run_id": key[1],
                "selection_protocol": key[2],
                "eval_template": key[3],
                "prediction_label_tv": prediction_label_tv,
                "prediction_label_tv_reference": "observed_eval_labels",
                **metrics,
            }
        )
    return output


def paired_comparisons(
    predictions: Sequence[Mapping[str, Any]],
    *,
    templates: Sequence[str],
    bootstrap_samples: int,
    seed: int,
    run_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    model_ids = sorted({str(row["model_id"]) for row in predictions})
    resolved_run_ids = (
        [str(item) for item in run_ids]
        if run_ids is not None
        else sorted({str(row["run_id"]) for row in predictions})
    )
    comparisons: List[Dict[str, Any]] = []
    for model_id in model_ids:
        for run_id in resolved_run_ids:
            for template in templates:
                by_protocol: Dict[str, Dict[str, Mapping[str, Any]]] = {}
                for protocol in ["id_selected", "mixed_selected"]:
                    selected = {
                        str(row["semantic_id"]): row
                        for row in predictions
                        if str(row["model_id"]) == model_id
                        and str(row["run_id"]) == run_id
                        and str(row["selection_protocol"]) == protocol
                        and str(row["eval_template"]) == str(template)
                    }
                    by_protocol[protocol] = selected
                paired_ids = sorted(
                    set(by_protocol["id_selected"]).intersection(by_protocol["mixed_selected"])
                )
                if not paired_ids:
                    continue
                left = by_protocol["id_selected"]
                right = by_protocol["mixed_selected"]
                for semantic_id in paired_ids:
                    if str(left[semantic_id]["y_true"]) != str(right[semantic_id]["y_true"]):
                        raise ValueError(f"Mismatched paired target for {semantic_id}")
                left_correct = np.asarray(
                    [bool(left[item]["correct"]) for item in paired_ids],
                    dtype=bool,
                )
                right_correct = np.asarray(
                    [bool(right[item]["correct"]) for item in paired_ids],
                    dtype=bool,
                )
                delta = right_correct.astype(np.float64) - left_correct.astype(np.float64)
                left_only, right_only, chi2, mcnemar_p = mcnemar_chi2_p(
                    left_correct,
                    right_correct,
                )
                offset = len(comparisons) * 3
                comparisons.append(
                    {
                        "comparison_id": f"{model_id}_{run_id}_{template}_mixed_vs_id",
                        "model_id": model_id,
                        "run_id": run_id,
                        "eval_template": str(template),
                        "paired_unit": "semantic_id",
                        "paired_n": int(len(paired_ids)),
                        "id_accuracy": float(left_correct.mean()),
                        "mixed_accuracy": float(right_correct.mean()),
                        "mixed_minus_id": float(delta.mean()),
                        "id_accuracy_bootstrap_95": bootstrap_mean_ci_chunked(
                            left_correct.astype(np.float64),
                            samples=bootstrap_samples,
                            seed=seed + offset,
                        ),
                        "mixed_accuracy_bootstrap_95": bootstrap_mean_ci_chunked(
                            right_correct.astype(np.float64),
                            samples=bootstrap_samples,
                            seed=seed + offset + 1,
                        ),
                        "mixed_minus_id_paired_bootstrap_95": bootstrap_mean_ci_chunked(
                            delta,
                            samples=bootstrap_samples,
                            seed=seed + offset + 2,
                        ),
                        "id_only_correct": int(left_only),
                        "mixed_only_correct": int(right_only),
                        "both_correct": int(np.sum(left_correct & right_correct)),
                        "both_wrong": int(np.sum(~left_correct & ~right_correct)),
                        "paired_exact_sign_p": exact_two_sided_sign_p(
                            left_only,
                            right_only,
                        ),
                        "mcnemar_chi2_continuity": float(chi2),
                        "mcnemar_chi2_p_approx": float(mcnemar_p),
                    }
                )
    adjusted = holm_bonferroni([float(row["paired_exact_sign_p"]) for row in comparisons])
    for row, value in zip(comparisons, adjusted):
        row["paired_exact_sign_p_holm"] = float(value)
    return comparisons


def selection_frequencies(models: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    counts: Counter = Counter()
    for model in models:
        for row in model["selections"]:
            if str(row["run_id"]) != "nested":
                continue
            key = (
                str(row["model_id"]),
                str(row["selection_protocol"]),
                int(row["layer"]),
                json.dumps(row["config"], sort_keys=True),
            )
            counts[key] += 1
    return [
        {
            "model_id": key[0],
            "selection_protocol": key[1],
            "layer": key[2],
            "config": json.loads(key[3]),
            "fold_count": int(count),
        }
        for key, count in sorted(counts.items())
    ]


def build_fever_nested_selection(
    *,
    config_path: Path,
    base_dir: Path,
    checkpoint_dir: Optional[Path] = None,
    nested_selection_protocol: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    config_sha256 = canonical_json_sha256(config)
    requested_selection_protocol = str(
        nested_selection_protocol
        or config.get("nested_selection_protocol", LEGACY_NESTED_SELECTION_PROTOCOL)
    )
    protocol_details = selection_protocol_details(requested_selection_protocol)
    pipeline_protocol = str(protocol_details["pipeline_protocol"])
    selection_implementation = protocol_details["selection_implementation"]
    templates = [str(item) for item in config["templates"]]
    if len(templates) != 3:
        raise ValueError("Phase 38 expects exactly three continuity templates")
    folds = [int(item) for item in config.get("folds", [0, 1, 2, 3, 4])]
    classifier_grid = classifier_configs(
        ridge_alphas=[float(item) for item in config["ridge_alphas"]],
        logistic_cs=[float(item) for item in config["logistic_cs"]],
        linearsvc_cs=[float(item) for item in config["linearsvc_cs"]],
    )
    target = str(config.get("target", "target_label"))
    positive_label = str(config.get("positive_label", "truthful"))
    seed = int(config.get("seed", 38))
    candidate_jobs = int(os.environ.get("PHASE38_CANDIDATE_JOBS", "1"))
    all_predictions: List[Dict[str, Any]] = []
    models: List[Dict[str, Any]] = []
    for model_spec in config["models"]:
        model_result, predictions = build_model_audit(
            model_spec=model_spec,
            base_dir=base_dir,
            templates=templates,
            folds=folds,
            current_test_fold=int(config.get("current_test_fold", 4)),
            configs=classifier_grid,
            target=target,
            positive_label=positive_label,
            seed=seed,
            candidate_jobs=candidate_jobs,
            checkpoint_dir=checkpoint_dir,
            pipeline_protocol=pipeline_protocol,
            nested_selection_protocol=requested_selection_protocol,
        )
        models.append(model_result)
        all_predictions.extend(predictions)
    bootstrap_samples = int(config.get("bootstrap_samples", 20_000))
    metadata_sha256_by_model = {
        str(model["model_id"]): str(model["metadata_sha256"]) for model in models
    }
    activation_sha256_by_model = {
        str(model["model_id"]): str(model["activations_sha256"]) for model in models
    }
    pipeline_fingerprint = nested_pipeline_fingerprint(
        config=config,
        metadata_sha256_by_model=metadata_sha256_by_model,
        activation_sha256_by_model=activation_sha256_by_model,
        pipeline_protocol=pipeline_protocol,
        selection_implementation=selection_implementation,
    )
    result = {
        "pipeline_protocol": pipeline_protocol,
        "nested_selection_protocol": {
            "name": str(protocol_details["name"]),
            "version": int(protocol_details["version"]),
            "config_value": requested_selection_protocol,
        },
        "pipeline_fingerprint": pipeline_fingerprint,
        "config_sha256": config_sha256,
        "selection_implementation": selection_implementation,
        "metadata_sha256_by_model": metadata_sha256_by_model,
        "activation_sha256_by_model": activation_sha256_by_model,
        "config": str(config_path),
        "base_dir": str(base_dir),
        "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir is not None else None,
        "templates": templates,
        "folds": folds,
        "current_test_fold": int(config.get("current_test_fold", 4)),
        "target": target,
        "positive_label": positive_label,
        "seed": seed,
        "bootstrap_samples": bootstrap_samples,
        "runtime_candidate_jobs": candidate_jobs,
        "classifier_grid": classifier_grid,
        "selection_definition": {
            "fixed_baseline": (
                "frozen layer/classifier/regularization; refit on each outer fold's four "
                "development folds without configuration selection"
            ),
            "id_selected": (
                "maximize aggregate ID accuracy across four inner folds"
                if requested_selection_protocol == TRUE_INNER_4FOLD_SELECTION_PROTOCOL
                else "maximize ID inner-validation accuracy"
            ),
            "mixed_selected": (
                "maximize worst aggregate environment, then aggregate mean, then aggregate "
                "ID accuracy across four inner folds"
                if requested_selection_protocol == TRUE_INNER_4FOLD_SELECTION_PROTOCOL
                else "maximize min(ID, fact_check) inner-validation accuracy"
            ),
            "nested_refit": (
                "after selection, refit on all four outer-development claim_plain folds"
            ),
            "current_split_refit": (
                "not emitted by true inner-4-fold CV"
                if requested_selection_protocol == TRUE_INNER_4FOLD_SELECTION_PROTOCOL
                else "disabled to reproduce Phase 24/27 train-0,1,2/val-3/test-4 protocol"
            ),
            "outer_test_metrics_used_for_selection": False,
        },
        "models": models,
        "aggregate_metrics": aggregate_metrics(
            all_predictions,
            positive_label=positive_label,
        ),
        "paired_comparisons": paired_comparisons(
            all_predictions,
            templates=templates,
            bootstrap_samples=bootstrap_samples,
            seed=seed + 1000,
        ),
        "nested_selection_frequencies": selection_frequencies(models),
    }
    if "assignment_seed" in config:
        result["assignment_seed"] = int(config["assignment_seed"])
    return result, all_predictions


def fmt(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if 0.0 < float(value) < 0.001:
        return "<0.001"
    return f"{float(value):.{digits}f}"


def fmt_ci(values: Sequence[float]) -> str:
    return f"[{float(values[0]):.3f}, {float(values[1]):.3f}]"


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    selection_protocol = result.get("nested_selection_protocol", {})
    protocol_name = str(selection_protocol.get("name", "single_inner_holdout"))
    protocol_version = int(selection_protocol.get("version", 2))
    lines = [
        "# Phase 38 FEVER Nested Selection Audit",
        "",
        f"Nested selection protocol: `{protocol_name}` version {protocol_version}.",
        "",
        "This audit compares ordinary ID-only hyperparameter selection with prompt-shift-aware",
        "mixed validation. Outer-test metrics never participate in configuration selection.",
        "",
        "## Paired Results",
        "",
        (
            "| model | run | template | n | ID acc | mixed acc | mixed-ID | paired 95% | "
            "ID-only/mixed-only | sign p | Holm p | McNemar p |"
        ),
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for row in result["paired_comparisons"]:
        lines.append(
            "| {model} | {run} | {template} | {n} | {left} | {right} | {delta} | {ci} | "
            "{discordant} | {sign} | {holm} | {mcnemar} |".format(
                model=row["model_id"],
                run=row["run_id"],
                template=row["eval_template"],
                n=row["paired_n"],
                left=fmt(row["id_accuracy"]),
                right=fmt(row["mixed_accuracy"]),
                delta=fmt(row["mixed_minus_id"]),
                ci=fmt_ci(row["mixed_minus_id_paired_bootstrap_95"]),
                discordant=f"{row['id_only_correct']}/{row['mixed_only_correct']}",
                sign=fmt(row["paired_exact_sign_p"]),
                holm=fmt(row["paired_exact_sign_p_holm"]),
                mcnemar=fmt(row["mcnemar_chi2_p_approx"]),
            )
        )
    lines.extend(
        [
            "",
            "## Outer-Fold Performance",
            "",
            "Ranking metrics are computed within each outer fold and then size-weighted; raw",
            "decision scores from different fitted probes are never pooled.",
            "",
            (
                "| model | run | protocol | template | n | accuracy | AUROC | AUPRC | "
                "pred-label TV |"
            ),
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["aggregate_metrics"]:
        lines.append(
            f"| {row['model_id']} | {row['run_id']} | {row['selection_protocol']} | "
            f"{row['eval_template']} | {row['n']} | {fmt(row['accuracy'])} | "
            f"{fmt(row['auroc'])} | {fmt(row['auprc'])} | "
            f"{fmt(row['prediction_label_tv'])} |"
        )
    lines.extend(
        [
            "",
            "## Nested Selection Frequencies",
            "",
            "| model | protocol | layer | config | folds selected |",
            "| --- | --- | ---: | --- | ---: |",
        ]
    )
    for row in result["nested_selection_frequencies"]:
        lines.append(
            f"| {row['model_id']} | {row['selection_protocol']} | {row['layer']} | "
            f"`{json.dumps(row['config'], sort_keys=True)}` | {row['fold_count']} |"
        )
    lines.extend(
        [
            "",
            "Protocol notes:",
            "",
            "- `current_split` reproduces train folds 0/1/2, validation fold 3, test fold 4",
            "  without refitting on validation data.",
            (
                "- `nested` rotates the outer test fold and selects by true inner four-fold CV;"
                if protocol_name == "true_inner_4fold_cv"
                else (
                    "- `nested` rotates the outer test fold and selects on one inner "
                    "validation fold;"
                )
            ),
            "  it refits the chosen configuration on all four outer-development ID folds.",
            "- Mixed selection changes only configuration validation; training remains",
            "  `claim_plain` for a controlled comparison with ordinary ID development.",
            "- Holm correction covers both models, both runs, and all three environments.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument(
        "--nested-selection-protocol",
        "--selection-protocol",
        choices=[
            LEGACY_NESTED_SELECTION_PROTOCOL,
            TRUE_INNER_4FOLD_SELECTION_PROTOCOL,
        ],
        help="Override config nested_selection_protocol (default: historical holdout)",
    )
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--predictions-jsonl", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result, predictions = build_fever_nested_selection(
        config_path=Path(args.config),
        base_dir=Path(args.base_dir),
        checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None,
        nested_selection_protocol=args.nested_selection_protocol,
    )
    write_json(result, Path(args.output_json))
    write_jsonl(predictions, Path(args.predictions_jsonl))
    write_markdown_report(result, Path(args.report_md))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
