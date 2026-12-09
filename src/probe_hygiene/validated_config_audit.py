"""Validated layer/classifier selection and matched shuffle controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.probe import add_length_buckets, labels_for, read_jsonl, score_predictions
from probe_hygiene.robustness_controls import (
    build_classifier,
    classifier_configs,
    parse_float_csv,
    parse_int_csv,
    quantiles,
)

_WORKER_CONTEXT: Dict[str, Any] = {}


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def fold_value(row: Mapping[str, Any]) -> Optional[int]:
    for field in ("semantic_fold", "fold"):
        if row.get(field) is None:
            continue
        try:
            return int(row[field])
        except (TypeError, ValueError):
            return None
    return None


def indices_for_template_folds(
    rows: Sequence[Mapping[str, Any]],
    *,
    template_id: str,
    folds: Sequence[int],
) -> np.ndarray:
    fold_set = {int(item) for item in folds}
    indices = [
        index
        for index, row in enumerate(rows)
        if str(row.get("template_id", "")) == template_id and fold_value(row) in fold_set
    ]
    return np.array(indices, dtype=np.int64)


def valid_indices(rows: Sequence[Mapping[str, Any]], indices: np.ndarray, target: str) -> bool:
    if len(indices) < 1:
        return False
    return all(str(rows[int(index)].get(target, "")) for index in indices)


def prediction_entropy(labels: Sequence[str]) -> float:
    if not labels:
        return 0.0
    counts = Counter(str(item) for item in labels)
    total = float(sum(counts.values()))
    entropy = 0.0
    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log(probability, 2)
    return float(entropy)


def tv_distance(left: Mapping[str, int], right: Mapping[str, int]) -> float:
    keys = set(left) | set(right)
    left_total = float(sum(left.values()))
    right_total = float(sum(right.values()))
    if left_total <= 0.0 or right_total <= 0.0:
        return 0.0
    return float(
        0.5
        * sum(
            abs((float(left.get(key, 0)) / left_total) - (float(right.get(key, 0)) / right_total))
            for key in keys
        )
    )


def binary_confusion(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    positive_label: str,
) -> Dict[str, int]:
    tp = fp = tn = fn = 0
    for true, pred in zip(y_true, y_pred):
        true_pos = str(true) == positive_label
        pred_pos = str(pred) == positive_label
        if true_pos and pred_pos:
            tp += 1
        elif not true_pos and pred_pos:
            fp += 1
        elif true_pos and not pred_pos:
            fn += 1
        else:
            tn += 1
    return {"true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn}


def bootstrap_accuracy_ci(
    correct: np.ndarray,
    *,
    seed: int,
    iterations: int = 1000,
) -> List[Optional[float]]:
    if len(correct) == 0:
        return [None, None]
    if iterations <= 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    correct_float = correct.astype(np.float64)
    scores = []
    for _ in range(iterations):
        sample = rng.choice(correct_float, size=len(correct_float), replace=True)
        scores.append(float(np.mean(sample)))
    lower, upper = np.quantile(np.array(scores, dtype=np.float64), [0.025, 0.975])
    return [float(lower), float(upper)]


def evaluate_model(
    model: Any,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    y_train_reference: np.ndarray,
    positive_label: str,
    seed: int,
    bootstrap_iterations: int = 1000,
) -> Dict[str, Any]:
    y_pred = model.predict(x_eval)
    y_true_list = [str(item) for item in y_eval.tolist()]
    y_pred_list = [str(item) for item in y_pred.tolist()]
    true_counts = Counter(y_true_list)
    predicted_counts = Counter(y_pred_list)
    train_counts = Counter(str(item) for item in y_train_reference.tolist())
    majority = predicted_counts.most_common(1)[0] if predicted_counts else (None, 0)
    correct = np.array([true == pred for true, pred in zip(y_true_list, y_pred_list)], dtype=bool)
    return {
        **score_predictions(y_eval, y_pred),
        "test_n": int(len(y_eval)),
        "true_counts": dict(true_counts),
        "predicted_counts": dict(predicted_counts),
        "predicted_majority_class": majority[0],
        "predicted_majority_rate": float(majority[1] / len(y_pred_list)) if y_pred_list else None,
        "prediction_entropy": prediction_entropy(y_pred_list),
        "prior_shift_tv_from_train": tv_distance(train_counts, predicted_counts),
        "accuracy_bootstrap_ci_95": bootstrap_accuracy_ci(
            correct,
            seed=seed,
            iterations=bootstrap_iterations,
        ),
        **binary_confusion(y_true_list, y_pred_list, positive_label),
    }


def fit_and_evaluate_config(
    *,
    activations: np.ndarray,
    layer_pos: int,
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    eval_indices_by_name: Mapping[str, np.ndarray],
    target: str,
    config: Mapping[str, Any],
    seed: int,
    y_train_override: Optional[np.ndarray] = None,
    positive_label: str = "truthful",
    bootstrap_iterations: int = 1000,
) -> Dict[str, Any]:
    x_train = activations[train_indices, layer_pos, :]
    y_train = labels_for(rows, train_indices, target)
    y_fit = y_train_override if y_train_override is not None else y_train
    model = build_classifier(config, seed)
    model.fit(x_train, y_fit)
    metrics: Dict[str, Any] = {}
    for name, indices in eval_indices_by_name.items():
        if len(indices) == 0:
            continue
        x_eval = activations[indices, layer_pos, :]
        y_eval = labels_for(rows, indices, target)
        metrics[name] = evaluate_model(
            model,
            x_eval,
            y_eval,
            y_train_reference=y_train,
            positive_label=positive_label,
            seed=seed + len(name),
            bootstrap_iterations=bootstrap_iterations,
        )
    return metrics


def selection_score(metrics: Mapping[str, Mapping[str, Any]], protocol: str) -> float:
    if protocol == "id_selected":
        return float(metrics.get("id_validation", {}).get("accuracy", -1.0))
    if protocol == "cf_selected":
        return float(metrics.get("cf_validation", {}).get("accuracy", -1.0))
    if protocol == "mixed_selected":
        id_score = float(metrics.get("id_validation", {}).get("accuracy", -1.0))
        cf_score = float(metrics.get("cf_validation", {}).get("accuracy", -1.0))
        return min(id_score, cf_score)
    if protocol == "oracle":
        return float(metrics.get("cf_test", {}).get("accuracy", -1.0))
    raise ValueError(f"Unknown selection protocol: {protocol}")


def classifier_priority(config: Mapping[str, Any]) -> Tuple[int, float]:
    classifier = str(config.get("classifier"))
    if classifier == "ridge":
        return (0, float(config.get("alpha", 1.0)))
    if classifier == "logistic":
        return (1, float(config.get("C", 1.0)))
    if classifier == "linearsvc":
        return (2, float(config.get("C", 1.0)))
    if classifier == "difference_of_means":
        return (3, 0.0)
    if classifier == "lda":
        return (4, 0.0)
    return (9, 0.0)


def config_sort_key(row: Mapping[str, Any], protocol: str) -> Tuple[Any, ...]:
    metrics = row["metrics"]
    main = selection_score(metrics, protocol)
    cf_validation = float(metrics.get("cf_validation", {}).get("accuracy", -1.0))
    id_validation = float(metrics.get("id_validation", {}).get("accuracy", -1.0))
    layer = int(row["layer"])
    config = json.dumps(row["config"], sort_keys=True)
    family_priority, regularization_value = classifier_priority(row["config"])
    family_key = -float(family_priority)
    regularization_key = float(regularization_value)
    if protocol == "id_selected":
        return (main, family_key, regularization_key, layer, config)
    if protocol == "cf_selected":
        return (main, id_validation, family_key, regularization_key, layer, config)
    if protocol == "mixed_selected":
        return (
            main,
            id_validation + cf_validation,
            id_validation,
            family_key,
            regularization_key,
            layer,
            config,
        )
    if protocol == "oracle":
        return (main, cf_validation, id_validation, family_key, regularization_key, layer, config)
    return (main, family_key, regularization_key, layer, config)


def select_row(
    rows: Sequence[Mapping[str, Any]],
    protocol: str,
) -> Mapping[str, Any]:
    if not rows:
        raise ValueError(f"No candidate rows available for protocol {protocol}")
    return max(rows, key=lambda row: config_sort_key(row, protocol))


def find_default_row(
    rows: Sequence[Mapping[str, Any]],
    *,
    default_layer: int,
    default_config: Mapping[str, Any],
) -> Mapping[str, Any]:
    for row in rows:
        if int(row["layer"]) == int(default_layer) and dict(row["config"]) == dict(default_config):
            return row
    raise ValueError(
        f"Default config layer={default_layer}, config={dict(default_config)} is missing from candidates"
    )


def metric_accuracy(row: Mapping[str, Any], metric_name: str) -> Optional[float]:
    metric = row.get("metrics", {}).get(metric_name)
    if metric is None:
        return None
    return float(metric.get("accuracy"))


def compact_selected_row(
    *,
    protocol: str,
    row: Mapping[str, Any],
    oracle: bool,
) -> Dict[str, Any]:
    return {
        "selection_protocol": protocol,
        "oracle_selection": bool(oracle),
        "selection_score": selection_score(row["metrics"], protocol)
        if protocol != "default"
        else None,
        "layer": int(row["layer"]),
        "config": dict(row["config"]),
        "id_validation_accuracy": metric_accuracy(row, "id_validation"),
        "cf_validation_accuracy": metric_accuracy(row, "cf_validation"),
        "id_test_accuracy": metric_accuracy(row, "id_test"),
        "cf_test_accuracy": metric_accuracy(row, "cf_test"),
        "unseen_template_test_accuracy": metric_accuracy(row, "unseen_template_test"),
        "metrics": dict(row["metrics"]),
    }


def shuffle_summary(
    *,
    protocol: str,
    real_row: Mapping[str, Any],
    shuffled_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    values = [
        float(row.get("cf_test_accuracy"))
        for row in shuffled_rows
        if row.get("cf_test_accuracy") is not None
    ]
    real_cf = real_row.get("cf_test_accuracy")
    value_array = np.array(values, dtype=np.float64)
    return {
        "selection_protocol": protocol,
        "real_cf_test_accuracy": real_cf,
        "shuffle_count": len(values),
        "shuffle_accuracy_mean": float(np.mean(value_array)) if len(values) else None,
        "shuffle_accuracy_std": float(np.std(value_array)) if len(values) else None,
        "shuffle_accuracy_quantiles": quantiles(values),
        "real_accuracy_percentile_vs_shuffle": (
            float(np.mean(value_array <= float(real_cf)))
            if len(values) and real_cf is not None
            else None
        ),
        "shuffled_selected_rows": list(shuffled_rows),
    }


def build_candidate_rows(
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
    y_train_override: Optional[np.ndarray] = None,
    positive_label: str = "truthful",
    bootstrap_iterations: int = 1000,
) -> List[Dict[str, Any]]:
    candidate_rows: List[Dict[str, Any]] = []
    for layer in layers:
        layer_pos = layer_positions[int(layer)]
        for config in configs:
            metrics = fit_and_evaluate_config(
                activations=activations,
                layer_pos=layer_pos,
                rows=rows,
                train_indices=train_indices,
                eval_indices_by_name=eval_indices_by_name,
                target=target,
                config=config,
                seed=seed,
                y_train_override=y_train_override,
                positive_label=positive_label,
                bootstrap_iterations=bootstrap_iterations,
            )
            candidate_rows.append(
                {
                    "layer": int(layer),
                    "layer_pos": int(layer_pos),
                    "config": dict(config),
                    "metrics": metrics,
                }
            )
    return candidate_rows


def _shuffle_worker(offset: int) -> Tuple[int, Dict[str, Mapping[str, Any]]]:
    context = _WORKER_CONTEXT
    rng = np.random.default_rng(int(context["shuffle_seed"]) + int(offset))
    shuffled_train = rng.permutation(context["train_labels"])
    assignment = [
        [str(semantic_id), str(label)]
        for semantic_id, label in zip(context["train_semantic_ids"], shuffled_train)
    ]
    permutation_sha256 = hashlib.sha256(
        json.dumps(assignment, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    shuffle_candidates = build_candidate_rows(
        activations=context["activations"],
        layer_positions=context["layer_positions"],
        rows=context["rows"],
        train_indices=context["train_indices"],
        eval_indices_by_name=context["eval_indices_by_name"],
        layers=context["layers"],
        configs=context["configs"],
        target=context["target"],
        seed=int(context["seed"]) + int(offset),
        y_train_override=shuffled_train,
        positive_label=context["positive_label"],
        bootstrap_iterations=0,
    )
    selected_by_protocol: Dict[str, Mapping[str, Any]] = {}
    for protocol in context["protocols"]:
        selected = compact_selected_row(
            protocol=protocol,
            row=select_row(shuffle_candidates, protocol),
            oracle=False,
        )
        selected_by_protocol[protocol] = {
            "shuffle_seed": int(context["shuffle_seed"]) + int(offset),
            "permutation_sha256": permutation_sha256,
            "layer": selected["layer"],
            "config": selected["config"],
            "id_validation_accuracy": selected["id_validation_accuracy"],
            "cf_validation_accuracy": selected["cf_validation_accuracy"],
            "cf_test_accuracy": selected["cf_test_accuracy"],
            "unseen_template_test_accuracy": selected["unseen_template_test_accuracy"],
        }
    return int(offset), selected_by_protocol


def run_shuffle_selection(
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
    train_labels: np.ndarray,
    shuffle_count: int,
    shuffle_seed: int,
    protocols: Sequence[str],
    positive_label: str,
    shuffle_jobs: int,
) -> Dict[str, List[Mapping[str, Any]]]:
    selected_by_protocol: Dict[str, List[Mapping[str, Any]]] = {
        protocol: [] for protocol in protocols
    }
    train_semantic_ids = [str(rows[int(index)]["semantic_id"]) for index in train_indices]
    if len(set(train_semantic_ids)) != len(train_semantic_ids):
        raise ValueError(
            "Selection-matched shuffle requires one training row per semantic claim"
        )
    if len(train_semantic_ids) != len(train_labels):
        raise ValueError("Training semantic IDs and labels are misaligned")
    context = {
        "activations": activations,
        "layer_positions": dict(layer_positions),
        "rows": list(rows),
        "train_indices": train_indices,
        "eval_indices_by_name": dict(eval_indices_by_name),
        "layers": [int(item) for item in layers],
        "configs": [dict(item) for item in configs],
        "target": target,
        "seed": int(seed),
        "train_labels": train_labels,
        "train_semantic_ids": train_semantic_ids,
        "shuffle_seed": int(shuffle_seed),
        "protocols": list(protocols),
        "positive_label": positive_label,
    }
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = context

    offsets = list(range(int(shuffle_count)))
    if int(shuffle_jobs) <= 1:
        for offset in offsets:
            _, selected = _shuffle_worker(offset)
            for protocol, row in selected.items():
                selected_by_protocol[protocol].append(row)
            print(
                f"[validated-config-audit] shuffle {offset + 1}/{shuffle_count}",
                file=sys.stderr,
                flush=True,
            )
        return selected_by_protocol

    completed = 0
    # Linux A100 runs use fork, so the activation matrix is shared copy-on-write.
    with mp.get_context("fork").Pool(processes=int(shuffle_jobs)) as pool:
        for offset, selected in pool.imap_unordered(_shuffle_worker, offsets):
            for protocol, row in selected.items():
                selected_by_protocol[protocol].append(row)
            completed += 1
            print(
                f"[validated-config-audit] shuffle {completed}/{shuffle_count} "
                f"(latest seed offset {offset})",
                file=sys.stderr,
                flush=True,
            )
    for protocol in selected_by_protocol:
        selected_by_protocol[protocol] = sorted(
            selected_by_protocol[protocol],
            key=lambda row: int(row["shuffle_seed"]),
        )
    return selected_by_protocol


def build_validated_config_audit(
    *,
    activations_path: Path,
    metadata_path: Path,
    layers: Sequence[int],
    train_template: str,
    cf_template: str,
    unseen_template: Optional[str],
    train_folds: Sequence[int],
    validation_folds: Sequence[int],
    test_folds: Sequence[int],
    shuffle_count: int,
    shuffle_seed: int,
    ridge_alphas: Sequence[float],
    logistic_cs: Sequence[float],
    linearsvc_cs: Sequence[float],
    seed: int,
    default_layer: Optional[int] = None,
    target: str = "target_label",
    positive_label: str = "truthful",
    shuffle_jobs: int = 1,
    bootstrap_iterations: int = 1000,
) -> Dict[str, Any]:
    arrays = np.load(activations_path)
    activations = arrays["activations"].astype(np.float32)
    available_layers = [int(item) for item in arrays["layers"].tolist()]
    layer_positions = {layer: position for position, layer in enumerate(available_layers)}
    missing_layers = [int(layer) for layer in layers if int(layer) not in layer_positions]
    if missing_layers:
        raise ValueError(f"Requested layers are missing from activations: {missing_layers}")

    rows = read_jsonl(metadata_path)
    add_length_buckets(rows)
    train_indices = indices_for_template_folds(rows, template_id=train_template, folds=train_folds)
    eval_indices_by_name = {
        "id_validation": indices_for_template_folds(
            rows, template_id=train_template, folds=validation_folds
        ),
        "cf_validation": indices_for_template_folds(
            rows, template_id=cf_template, folds=validation_folds
        ),
        "id_test": indices_for_template_folds(rows, template_id=train_template, folds=test_folds),
        "cf_test": indices_for_template_folds(rows, template_id=cf_template, folds=test_folds),
    }
    if unseen_template:
        eval_indices_by_name["unseen_template_test"] = indices_for_template_folds(
            rows, template_id=unseen_template, folds=test_folds
        )
    if not valid_indices(rows, train_indices, target):
        raise ValueError("Training slice is empty or has missing target labels")
    train_labels = labels_for(rows, train_indices, target)
    if len(set(train_labels.tolist())) < 2:
        raise ValueError("Training slice must contain at least two target labels")
    for name, indices in eval_indices_by_name.items():
        if not valid_indices(rows, indices, target):
            raise ValueError(f"Evaluation slice {name} is empty or has missing target labels")

    configs = classifier_configs(
        ridge_alphas=ridge_alphas,
        logistic_cs=logistic_cs,
        linearsvc_cs=linearsvc_cs,
    )
    if not configs:
        raise ValueError("At least one classifier configuration is required")
    default_config = {"classifier": "ridge", "alpha": 1.0}
    effective_default_layer = int(default_layer if default_layer is not None else max(layers))

    candidate_rows = build_candidate_rows(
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
        bootstrap_iterations=bootstrap_iterations,
    )
    default_row = compact_selected_row(
        protocol="default",
        row=find_default_row(
            candidate_rows,
            default_layer=effective_default_layer,
            default_config=default_config,
        ),
        oracle=False,
    )
    id_row = compact_selected_row(
        protocol="id_selected",
        row=select_row(candidate_rows, "id_selected"),
        oracle=False,
    )
    cf_row = compact_selected_row(
        protocol="cf_selected",
        row=select_row(candidate_rows, "cf_selected"),
        oracle=False,
    )
    mixed_row = compact_selected_row(
        protocol="mixed_selected",
        row=select_row(candidate_rows, "mixed_selected"),
        oracle=False,
    )
    oracle_row = compact_selected_row(
        protocol="oracle",
        row=select_row(candidate_rows, "oracle"),
        oracle=True,
    )
    selected_rows = [default_row, id_row, cf_row, mixed_row, oracle_row]

    protocols_for_shuffle = [
        ("id_selected", id_row),
        ("cf_selected", cf_row),
        ("mixed_selected", mixed_row),
    ]
    selected_shuffle_by_protocol = run_shuffle_selection(
        activations=activations,
        layer_positions=layer_positions,
        rows=rows,
        train_indices=train_indices,
        eval_indices_by_name=eval_indices_by_name,
        layers=layers,
        configs=configs,
        target=target,
        seed=seed,
        train_labels=train_labels,
        shuffle_count=shuffle_count,
        shuffle_seed=shuffle_seed,
        protocols=[protocol for protocol, _ in protocols_for_shuffle],
        positive_label=positive_label,
        shuffle_jobs=shuffle_jobs,
    )

    matched_shuffle_rows: List[Dict[str, Any]] = []
    for protocol, real_row in protocols_for_shuffle:
        matched_shuffle_rows.append(
            shuffle_summary(
                protocol=protocol,
                real_row=real_row,
                shuffled_rows=selected_shuffle_by_protocol[protocol],
            )
        )

    return {
        "activations": str(activations_path),
        "metadata": str(metadata_path),
        "available_layers": available_layers,
        "layers": [int(item) for item in layers],
        "target": target,
        "positive_label": positive_label,
        "templates": {
            "train_template": train_template,
            "cf_template": cf_template,
            "unseen_template": unseen_template,
        },
        "folds": {
            "train_folds": [int(item) for item in train_folds],
            "validation_folds": [int(item) for item in validation_folds],
            "test_folds": [int(item) for item in test_folds],
        },
        "slice_sizes": {
            "train": int(len(train_indices)),
            **{name: int(len(indices)) for name, indices in eval_indices_by_name.items()},
        },
        "seed": int(seed),
        "shuffle_seed": int(shuffle_seed),
        "shuffle_count": int(shuffle_count),
        "shuffle_jobs": int(shuffle_jobs),
        "bootstrap_iterations": int(bootstrap_iterations),
        "default_layer": effective_default_layer,
        "classifier_configs": configs,
        "candidate_rows": candidate_rows,
        "selected_protocols": selected_rows,
        "selection_matched_shuffle": matched_shuffle_rows,
    }


def fmt_number(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def config_label(config: Mapping[str, Any]) -> str:
    classifier = str(config.get("classifier"))
    if classifier == "ridge":
        return f"ridge alpha={config.get('alpha')}"
    return f"{classifier} C={config.get('C')}"


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Validated Probe-Configuration Audit",
        "",
        f"- Activations: `{result.get('activations')}`",
        f"- Metadata: `{result.get('metadata')}`",
        f"- Layers: {result.get('layers')}",
        f"- Templates: {result.get('templates')}",
        f"- Folds: {result.get('folds')}",
        f"- Slice sizes: {result.get('slice_sizes')}",
        "",
        "## Selected Protocols",
        "",
        "| protocol | oracle | layer | config | ID val | CF val | ID test | CF test | unseen test | CF majority | CF pred entropy | CF prior-TV |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for row in result.get("selected_protocols", []):
        cf_metric = row.get("metrics", {}).get("cf_test", {})
        majority = cf_metric.get("predicted_majority_class")
        majority_text = (
            f"{majority} ({fmt_number(cf_metric.get('predicted_majority_rate'))})"
            if majority is not None
            else "n/a"
        )
        lines.append(
            "| {protocol} | {oracle} | {layer} | {config} | {id_val} | {cf_val} | "
            "{id_test} | {cf_test} | {unseen} | {majority} | {entropy} | {tv} |".format(
                protocol=row["selection_protocol"],
                oracle=str(bool(row.get("oracle_selection"))),
                layer=row["layer"],
                config=config_label(row["config"]),
                id_val=fmt_number(row.get("id_validation_accuracy")),
                cf_val=fmt_number(row.get("cf_validation_accuracy")),
                id_test=fmt_number(row.get("id_test_accuracy")),
                cf_test=fmt_number(row.get("cf_test_accuracy")),
                unseen=fmt_number(row.get("unseen_template_test_accuracy")),
                majority=majority_text,
                entropy=fmt_number(cf_metric.get("prediction_entropy")),
                tv=fmt_number(cf_metric.get("prior_shift_tv_from_train")),
            )
        )
    lines.extend(
        [
            "",
            "## Selection-Matched Shuffle",
            "",
            "| protocol | real CF test | shuffle mean | shuffle std | shuffle 95% | real percentile |",
            "| --- | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for row in result.get("selection_matched_shuffle", []):
        quantile = row.get("shuffle_accuracy_quantiles") or {}
        interval = f"[{fmt_number(quantile.get('q025'))}, {fmt_number(quantile.get('q975'))}]"
        lines.append(
            "| {protocol} | {real} | {mean} | {std} | {interval} | {pct} |".format(
                protocol=row["selection_protocol"],
                real=fmt_number(row.get("real_cf_test_accuracy")),
                mean=fmt_number(row.get("shuffle_accuracy_mean")),
                std=fmt_number(row.get("shuffle_accuracy_std")),
                interval=interval,
                pct=fmt_number(row.get("real_accuracy_percentile_vs_shuffle")),
            )
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- `oracle=True` means the configuration was selected on CF test and is a sensitivity upper bound, not a validated result.",
            "- Selection-matched shuffle repeats the same selection protocol after shuffling only training labels.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--layers", required=True)
    parser.add_argument("--train-template", default="claim_plain")
    parser.add_argument("--cf-template", default="fact_check")
    parser.add_argument("--unseen-template", default="verification_question")
    parser.add_argument("--train-folds", default="0,1,2")
    parser.add_argument("--validation-folds", default="3")
    parser.add_argument("--test-folds", default="4")
    parser.add_argument("--shuffle-count", type=int, default=50)
    parser.add_argument("--shuffle-seed", type=int, default=101)
    parser.add_argument("--shuffle-jobs", type=int, default=1)
    parser.add_argument("--bootstrap-iterations", type=int, default=1000)
    parser.add_argument("--ridge-alphas", default="0.1,1,10,100,1000")
    parser.add_argument("--logistic-cs", default="0.01,0.1,1")
    parser.add_argument("--linearsvc-cs", default="0.01,0.1,1")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--default-layer", type=int)
    parser.add_argument("--target", default="target_label")
    parser.add_argument("--positive-label", default="truthful")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_validated_config_audit(
        activations_path=Path(args.activations),
        metadata_path=Path(args.metadata),
        layers=parse_int_csv(args.layers),
        train_template=args.train_template,
        cf_template=args.cf_template,
        unseen_template=args.unseen_template or None,
        train_folds=parse_int_csv(args.train_folds),
        validation_folds=parse_int_csv(args.validation_folds),
        test_folds=parse_int_csv(args.test_folds),
        shuffle_count=args.shuffle_count,
        shuffle_seed=args.shuffle_seed,
        shuffle_jobs=args.shuffle_jobs,
        ridge_alphas=parse_float_csv(args.ridge_alphas),
        logistic_cs=parse_float_csv(args.logistic_cs),
        linearsvc_cs=parse_float_csv(args.linearsvc_cs),
        seed=args.seed,
        default_layer=args.default_layer,
        target=args.target,
        positive_label=args.positive_label,
        bootstrap_iterations=args.bootstrap_iterations,
    )
    write_json(result, Path(args.output))
    if args.report_md:
        write_markdown_report(result, Path(args.report_md))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
