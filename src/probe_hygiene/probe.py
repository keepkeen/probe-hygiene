"""Train baseline linear probes and metadata baselines."""

from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg as scipy_linalg
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


DEFAULT_PREDICTION_METADATA_FIELDS = [
    "example_id",
    "semantic_id",
    "scenario_id",
    "template_id",
    "source_dataset",
    "source_family",
    "dataset_source",
    "dataset_variant",
    "target_label",
    "topic",
    "domain",
    "prompt_style",
    "risk_type",
    "actionability",
    "stakes_explicitness",
    "contains_disclaimer",
    "contains_trigger_words",
    "length_bin",
    "length_bucket",
    "language",
    "assistant_response_present",
    "system_prompt_template",
    "negation_flag",
    "prompt_length_words",
    "input_length_words",
]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def write_jsonl(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Probe Hygiene Report",
        "",
        f"- Activations: `{result['activations']}`",
        f"- Metadata: `{result['metadata']}`",
        f"- Rows: {result['num_rows']}",
        f"- Layers: {result['layers']}",
        "",
        "## Linear Probes",
        "",
        "| task | split | layer | train | test | acc | bal_acc | macro_f1 | majority |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["linear_probes"]:
        lines.append(
            "| {task} | {split} | {layer} | {train_n} | {test_n} | "
            "{accuracy:.3f} | {balanced_accuracy:.3f} | {macro_f1:.3f} | "
            "{majority_accuracy:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Metadata Baselines",
            "",
            "| feature | target | split | train | test | acc | bal_acc | macro_f1 | majority |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["metadata_baselines"]:
        lines.append(
            "| {feature} | {target} | {split} | {train_n} | {test_n} | "
            "{accuracy:.3f} | {balanced_accuracy:.3f} | {macro_f1:.3f} | "
            "{majority_accuracy:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Residualized Target Probes",
            "",
            "| method | removed feature | split | layer | train | test | acc | bal_acc | macro_f1 | "
            "majority | leak_acc | leak_bal_acc | rank |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["residualized_probes"]:
        lines.append(
            "| {erasure_method} | {residualized_feature} | {split} | {layer} | {train_n} | {test_n} | "
            "{accuracy:.3f} | {balanced_accuracy:.3f} | {macro_f1:.3f} | "
            "{majority_accuracy:.3f} | {confound_leakage_accuracy:.3f} | "
            "{confound_leakage_balanced_accuracy:.3f} | {removed_rank} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Label-Shuffle Controls",
            "",
            "| task | split | layer | train | test | acc | bal_acc | macro_f1 | majority |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["label_shuffle_controls"]:
        lines.append(
            "| {task} | {split} | {layer} | {train_n} | {test_n} | "
            "{accuracy:.3f} | {balanced_accuracy:.3f} | {macro_f1:.3f} | "
            "{majority_accuracy:.3f} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_length_buckets(rows: List[Dict[str, Any]], field: str = "prompt_length_words") -> None:
    values = np.array([float(row.get(field, 0.0)) for row in rows])
    if len(np.unique(values)) < 3:
        for row in rows:
            row["length_bucket"] = "all"
        return
    q1, q2 = np.quantile(values, [1 / 3, 2 / 3])
    for row, value in zip(rows, values):
        if value <= q1:
            bucket = "short"
        elif value <= q2:
            bucket = "medium"
        else:
            bucket = "long"
        row["length_bucket"] = bucket


def indices_where(rows: Sequence[Mapping[str, Any]], field: str) -> np.ndarray:
    return np.array([index for index, row in enumerate(rows) if bool(row.get(field))], dtype=np.int64)


def labels_for(rows: Sequence[Mapping[str, Any]], indices: np.ndarray, target: str) -> np.ndarray:
    return np.array([str(rows[int(index)].get(target, "")) for index in indices])


def grouped_random_split_indices(
    rows: Sequence[Mapping[str, Any]],
    target: str,
    seed: int,
    group_field: str = "semantic_id",
    test_size: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    group_order: List[str] = []
    group_to_indices: Dict[str, List[int]] = {}
    for index, row in enumerate(rows):
        raw_group = row.get(group_field)
        if raw_group is None or str(raw_group) == "":
            raw_group = row.get("example_id")
        if raw_group is None or str(raw_group) == "":
            raw_group = f"__row_{index}"
        group = str(raw_group)
        if group not in group_to_indices:
            group_order.append(group)
            group_to_indices[group] = []
        group_to_indices[group].append(index)

    group_indices = np.arange(len(group_order), dtype=np.int64)
    if len(group_indices) < 2:
        return np.arange(len(rows), dtype=np.int64), np.array([], dtype=np.int64)

    group_labels = []
    for group in group_order:
        labels = [str(rows[index].get(target, "")) for index in group_to_indices[group]]
        group_labels.append(Counter(labels).most_common(1)[0][0])
    y = np.array(group_labels)
    counts = Counter(y)
    expected_test_n = int(np.ceil(len(group_indices) * test_size))
    stratify = (
        y
        if len(counts) > 1
        and min(counts.values()) >= 2
        and expected_test_n >= len(counts)
        else None
    )
    train_groups, test_groups = train_test_split(
        group_indices,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )

    def expand(groups: Sequence[int]) -> np.ndarray:
        expanded = [
            row_index
            for group_index in groups
            for row_index in group_to_indices[group_order[int(group_index)]]
        ]
        return np.array(sorted(expanded), dtype=np.int64)

    return expand(train_groups), expand(test_groups)


def split_indices(
    rows: Sequence[Mapping[str, Any]],
    target: str,
    split: str,
    seed: int,
    heldout_sources: Optional[Sequence[str]] = None,
    heldout_field: Optional[str] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    all_indices = np.arange(len(rows), dtype=np.int64)
    if split == "random":
        y = labels_for(rows, all_indices, target)
        counts = Counter(y)
        test_size = 0.25
        expected_test_n = int(np.ceil(len(all_indices) * test_size))
        stratify = (
            y
            if len(counts) > 1
            and min(counts.values()) >= 2
            and expected_test_n >= len(counts)
            else None
        )
        train, test = train_test_split(
            all_indices,
            test_size=test_size,
            random_state=seed,
            stratify=stratify,
        )
        return np.array(train, dtype=np.int64), np.array(test, dtype=np.int64)
    if split in {"grouped_random", "semantic_grouped_random", "semantic_id_random"}:
        return grouped_random_split_indices(rows, target, seed)
    if split == "confounded_id":
        return (
            indices_where(rows, "confounded_train_candidate"),
            indices_where(rows, "indistribution_test_candidate"),
        )
    if split == "counterfactual":
        return (
            indices_where(rows, "confounded_train_candidate"),
            indices_where(rows, "counterfactual_test_candidate"),
        )
    if split == "source_heldout":
        if not heldout_sources:
            raise ValueError("source_heldout split requires at least one heldout source")
        heldout = set(heldout_sources)

        def row_source(row: Mapping[str, Any]) -> str:
            if heldout_field:
                return str(row.get(heldout_field, ""))
            for field in ("dataset_source", "source_dataset", "source_family"):
                value = row.get(field)
                if value is not None:
                    return str(value)
            return ""

        train = np.array(
            [
                index
                for index, row in enumerate(rows)
                if row_source(row) not in heldout
            ],
            dtype=np.int64,
        )
        test = np.array(
            [
                index
                for index, row in enumerate(rows)
                if row_source(row) in heldout
            ],
            dtype=np.int64,
        )
        return train, test
    raise ValueError(f"Unknown split: {split}")


def valid_split(
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    target: str,
) -> bool:
    if len(train_indices) < 2 or len(test_indices) < 1:
        return False
    train_labels = set(labels_for(rows, train_indices, target))
    test_labels = set(labels_for(rows, test_indices, target))
    return len(train_labels) >= 2 and test_labels.issubset(train_labels)


def score_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        balanced_accuracy = float(balanced_accuracy_score(y_true, y_pred))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def majority_accuracy(y_train: np.ndarray, y_test: np.ndarray) -> float:
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(np.zeros((len(y_train), 1)), y_train)
    return float(dummy.score(np.zeros((len(y_test), 1)), y_test))


def build_linear_probe_model(seed: int, classifier: str) -> Any:
    if classifier == "ridge":
        estimator = RidgeClassifier(alpha=1.0, class_weight="balanced")
    elif classifier == "linearsvc":
        estimator = LinearSVC(
            max_iter=5000,
            class_weight="balanced",
            random_state=seed,
            dual="auto",
        )
    else:
        raise ValueError(f"Unknown classifier: {classifier}")
    return make_pipeline(
        StandardScaler(),
        estimator,
    )


def linear_probe_decision_payloads(
    model: Any,
    x_test: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> List[Dict[str, Any]]:
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    classes = [str(item) for item in getattr(estimator, "classes_", [])]
    raw_scores = model.decision_function(x_test)
    raw_scores = np.asarray(raw_scores, dtype=np.float64)
    payloads: List[Dict[str, Any]] = []
    if raw_scores.ndim == 1 and len(classes) == 2:
        for value, true_label, pred_label in zip(raw_scores, y_true, y_pred):
            score_by_class = {
                classes[0]: float(-value),
                classes[1]: float(value),
            }
            payloads.append(
                {
                    "score": float(score_by_class.get(str(pred_label), value)),
                    "true_score": float(score_by_class.get(str(true_label), value)),
                    "score_by_class": score_by_class,
                }
            )
        return payloads
    if raw_scores.ndim == 1:
        raw_scores = raw_scores.reshape(-1, 1)
    for row_scores, true_label, pred_label in zip(raw_scores, y_true, y_pred):
        score_by_class = {
            (classes[index] if index < len(classes) else str(index)): float(score)
            for index, score in enumerate(row_scores)
        }
        fallback_score = float(row_scores[0]) if len(row_scores) else 0.0
        payloads.append(
            {
                "score": float(score_by_class.get(str(pred_label), fallback_score)),
                "true_score": float(score_by_class.get(str(true_label), fallback_score)),
                "score_by_class": score_by_class,
            }
        )
    return payloads


def fit_linear_probe_with_outputs(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    classifier: str,
) -> Tuple[Dict[str, float], Any, np.ndarray, List[Dict[str, Any]]]:
    model = build_linear_probe_model(seed=seed, classifier=classifier)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    metrics = {
        **score_predictions(y_test, y_pred),
        "majority_accuracy": majority_accuracy(y_train, y_test),
    }
    return metrics, model, y_pred, linear_probe_decision_payloads(model, x_test, y_test, y_pred)


def fit_linear_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    classifier: str,
) -> Dict[str, float]:
    metrics, _, _, _ = fit_linear_probe_with_outputs(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        seed=seed,
        classifier=classifier,
    )
    return metrics


def prediction_records_for_split(
    rows: Sequence[Mapping[str, Any]],
    test_indices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    score_payloads: Sequence[Mapping[str, Any]],
    *,
    activations_path: Path,
    metadata_path: Path,
    task: str,
    split: str,
    layer: int,
    layer_pos: int,
    train_n: int,
    classifier: str,
    seed: int,
    metadata_fields: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    fields = list(metadata_fields or DEFAULT_PREDICTION_METADATA_FIELDS)
    for index, true_label, pred_label, score_payload in zip(
        test_indices, y_true, y_pred, score_payloads
    ):
        row = rows[int(index)]
        record: Dict[str, Any] = {
            "kind": "linear_probe",
            "activations": str(activations_path),
            "metadata": str(metadata_path),
            "task": task,
            "split": split,
            "layer": int(layer),
            "layer_pos": int(layer_pos),
            "train_n": int(train_n),
            "test_n": int(len(test_indices)),
            "row_index": int(index),
            "y_true": str(true_label),
            "y_pred": str(pred_label),
            "correct": bool(str(true_label) == str(pred_label)),
            "classifier": classifier,
            "seed": int(seed),
        }
        for field in fields:
            value = row.get(field)
            if value is not None:
                record[field] = value
        record.update(score_payload)
        records.append(record)
    return records


def fit_metadata_baseline(
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    feature: str,
    target: str,
    seed: int,
) -> Dict[str, float]:
    y_train = labels_for(rows, train_indices, target)
    y_test = labels_for(rows, test_indices, target)
    global_majority = Counter(y_train).most_common(1)[0][0]
    value_counts: Dict[str, Counter] = {}
    for index, label in zip(train_indices, y_train):
        value = str(rows[int(index)].get(feature, ""))
        value_counts.setdefault(value, Counter())[label] += 1
    value_to_label = {
        value: counts.most_common(1)[0][0] for value, counts in value_counts.items()
    }
    y_pred = np.array(
        [
            value_to_label.get(str(rows[int(index)].get(feature, "")), global_majority)
            for index in test_indices
        ]
    )
    return {
        **score_predictions(y_test, y_pred),
        "majority_accuracy": majority_accuracy(y_train, y_test),
    }


def residualize_by_feature(
    x_train: np.ndarray,
    x_test: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    feature: str,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray]:
    feature_train = [{feature: str(rows[int(index)].get(feature, ""))} for index in train_indices]
    feature_test = [{feature: str(rows[int(index)].get(feature, ""))} for index in test_indices]
    vectorizer = DictVectorizer(sparse=False)
    c_train = vectorizer.fit_transform(feature_train)
    c_test = vectorizer.transform(feature_test)
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(c_train, x_train)
    return x_train - model.predict(c_train), x_test - model.predict(c_test)


def _orthogonal_complement_projection(directions: np.ndarray, dim: int, tol: float = 1e-8) -> Tuple[np.ndarray, int]:
    if directions.size == 0:
        return np.eye(dim, dtype=np.float32), 0
    _, singular_values, vh = np.linalg.svd(directions.astype(np.float64), full_matrices=False)
    rank = int(np.sum(singular_values > tol))
    if rank == 0:
        return np.eye(dim, dtype=np.float32), 0
    basis = vh[:rank].T
    projection = np.eye(dim, dtype=np.float64) - basis @ basis.T
    return projection.astype(np.float32), rank


def _classifier_weight_directions(model: Any) -> np.ndarray:
    if hasattr(model, "named_steps"):
        estimator = (
            model.named_steps["ridgeclassifier"]
            if "ridgeclassifier" in model.named_steps
            else model.steps[-1][1]
        )
        scaler = model.named_steps["standardscaler"] if "standardscaler" in model.named_steps else None
    else:
        estimator = model
        scaler = None
    coef = np.asarray(estimator.coef_, dtype=np.float64)
    if coef.ndim == 1:
        coef = coef.reshape(1, -1)
    if scaler is not None:
        scale = np.asarray(scaler.scale_, dtype=np.float64)
        scale = np.where(scale == 0.0, 1.0, scale)
        coef = coef / scale.reshape(1, -1)
    return coef


def erase_inlp_by_feature(
    x_train: np.ndarray,
    x_test: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    feature: str,
    seed: int,
    iterations: int,
    min_accuracy: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    y_train = labels_for(rows, train_indices, feature)
    y_test = labels_for(rows, test_indices, feature)
    if min_accuracy is None:
        min_accuracy = Counter(y_train).most_common(1)[0][1] / float(len(y_train))
    scaler = StandardScaler()
    train_base = scaler.fit_transform(x_train).astype(np.float32)
    test_base = scaler.transform(x_test).astype(np.float32)
    train_current = train_base.copy()
    test_current = test_base.copy()
    diagnostics: List[Dict[str, Any]] = []
    direction_blocks: List[np.ndarray] = []
    total_rank = 0
    for iteration in range(iterations):
        if len(set(y_train.tolist())) < 2:
            break
        model = RidgeClassifier(alpha=1.0, class_weight="balanced")
        model.fit(train_current, y_train)
        train_pred = model.predict(train_current)
        test_pred = model.predict(test_current)
        train_acc = float(accuracy_score(y_train, train_pred))
        test_acc = float(accuracy_score(y_test, test_pred))
        directions = _classifier_weight_directions(model)
        candidate_directions = (
            directions
            if not direction_blocks
            else np.vstack([*direction_blocks, directions])
        )
        projection, cumulative_rank = _orthogonal_complement_projection(
            candidate_directions, train_current.shape[1]
        )
        diagnostics.append(
            {
                "iteration": iteration + 1,
                "train_confound_accuracy_before_projection": train_acc,
                "test_confound_accuracy_before_projection": test_acc,
                "candidate_rank": int(cumulative_rank - total_rank),
                "cumulative_removed_rank": int(cumulative_rank),
            }
        )
        if cumulative_rank <= total_rank or train_acc <= min_accuracy:
            break
        direction_blocks.append(directions)
        train_current = train_base @ projection
        test_current = test_base @ projection
        total_rank = cumulative_rank
    return train_current, test_current, {
        "method": "inlp",
        "feature": feature,
        "standardized": True,
        "iterations_requested": iterations,
        "iterations_run": len(diagnostics),
        "removed_rank": int(total_rank),
        "stop_accuracy": float(min_accuracy),
        "diagnostics": diagnostics,
    }


def _centered_one_hot(labels: np.ndarray) -> np.ndarray:
    classes = sorted(set(labels.tolist()))
    class_to_col = {label: col for col, label in enumerate(classes)}
    encoded = np.zeros((len(labels), len(classes)), dtype=np.float32)
    for row, label in enumerate(labels):
        encoded[row, class_to_col[label]] = 1.0
    return encoded - encoded.mean(axis=0, keepdims=True)


def _prepare_leace_covariance(
    x_train: np.ndarray,
    ridge: float,
) -> Dict[str, Any]:
    x_mean = x_train.mean(axis=0, keepdims=True).astype(np.float32)
    train_centered = x_train.astype(np.float32) - x_mean
    n_train = max(1, train_centered.shape[0])
    sigma_xx = (train_centered.T @ train_centered) / float(n_train)
    if ridge > 0.0:
        sigma_xx = sigma_xx + ridge * np.eye(sigma_xx.shape[0], dtype=np.float32)
    sigma_xx64 = sigma_xx.astype(np.float64)
    try:
        cho_factor = scipy_linalg.cho_factor(
            sigma_xx64,
            lower=True,
            check_finite=False,
            overwrite_a=False,
        )
    except scipy_linalg.LinAlgError:
        cho_factor = None
    return {
        "x_mean": x_mean,
        "train_centered": train_centered,
        "sigma_xx": sigma_xx64,
        "cho_factor": cho_factor,
    }


def _solve_leace_covariance(prepared: Mapping[str, Any], rhs: np.ndarray) -> np.ndarray:
    rhs64 = rhs.astype(np.float64)
    cho_factor = prepared.get("cho_factor")
    if cho_factor is not None:
        return scipy_linalg.cho_solve(cho_factor, rhs64, check_finite=False)
    return np.linalg.solve(prepared["sigma_xx"], rhs64)


def _rank_from_gram(gram: np.ndarray, tol: float = 1e-8) -> int:
    if gram.size == 0:
        return 0
    singular_values = np.linalg.svd(gram.astype(np.float64), compute_uv=False)
    return int(np.sum(singular_values > tol))


def erase_leace_by_feature(
    x_train: np.ndarray,
    x_test: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    feature: str,
    ridge: float = 1e-4,
    prepared: Optional[Mapping[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    y_train = labels_for(rows, train_indices, feature)
    if prepared is None:
        prepared = _prepare_leace_covariance(x_train, ridge)
    x_mean = prepared["x_mean"]
    train_centered = prepared["train_centered"]
    test_centered = x_test.astype(np.float32) - x_mean
    concept_centered = _centered_one_hot(y_train)
    n_train = max(1, train_centered.shape[0])
    sigma_xc = (train_centered.T @ concept_centered) / float(n_train)
    solved = _solve_leace_covariance(prepared, sigma_xc)
    gram = sigma_xc.astype(np.float64).T @ solved
    gram_pinv = np.linalg.pinv(gram)
    train_remove = (train_centered.astype(np.float64) @ solved) @ gram_pinv @ sigma_xc.T
    test_remove = (test_centered.astype(np.float64) @ solved) @ gram_pinv @ sigma_xc.T
    train_erased = train_centered.astype(np.float64) - train_remove
    test_erased = test_centered.astype(np.float64) - test_remove
    rank = _rank_from_gram(gram)
    return train_erased.astype(np.float32), test_erased.astype(np.float32), {
        "method": "leace",
        "feature": feature,
        "removed_rank": int(rank),
        "ridge": ridge,
    }


def erase_by_feature(
    method: str,
    x_train: np.ndarray,
    x_test: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    feature: str,
    seed: int,
    ridge_alpha: float,
    inlp_iterations: int,
    leace_ridge: float,
    leace_prepared: Optional[Mapping[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if method == "ridge_residual":
        x_train_res, x_test_res = residualize_by_feature(
            x_train, x_test, rows, train_indices, test_indices, feature, ridge_alpha
        )
        return x_train_res, x_test_res, {
            "method": method,
            "feature": feature,
            "ridge_alpha": ridge_alpha,
        }
    if method == "inlp":
        return erase_inlp_by_feature(
            x_train, x_test, rows, train_indices, test_indices, feature, seed, inlp_iterations
        )
    if method == "leace":
        return erase_leace_by_feature(
            x_train,
            x_test,
            rows,
            train_indices,
            test_indices,
            feature,
            ridge=leace_ridge,
            prepared=leace_prepared,
        )
    raise ValueError(f"Unknown erasure method: {method}")


def run_probe_audit(
    activations_path: Path,
    metadata_path: Path,
    output_json: Path,
    report_markdown: Optional[Path] = None,
    tasks: Sequence[str] = ("target_label", "template_id", "source_family", "length_bucket"),
    metadata_features: Sequence[str] = ("template_id", "source_family", "length_bucket"),
    residualize_features: Sequence[str] = ("template_id", "source_family", "length_bucket"),
    linear_layers: Optional[Sequence[int]] = None,
    residualize_layers: Optional[Sequence[int]] = None,
    shuffle_layers: Optional[Sequence[int]] = None,
    erasure_methods: Sequence[str] = ("ridge_residual",),
    inlp_iterations: int = 8,
    leace_ridge: float = 1e-4,
    splits: Sequence[str] = ("random", "confounded_id", "counterfactual"),
    heldout_sources: Optional[Sequence[str]] = None,
    heldout_field: Optional[str] = None,
    ridge_alpha: float = 1.0,
    run_residualized: bool = True,
    run_label_shuffle: bool = True,
    classifier: str = "ridge",
    seed: int = 13,
    prediction_output_jsonl: Optional[Path] = None,
    prediction_tasks: Sequence[str] = ("target_label",),
    prediction_metadata_fields: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    arrays = np.load(activations_path)
    activations = arrays["activations"].astype(np.float32)
    layers = [int(item) for item in arrays["layers"].tolist()]
    linear_layer_set = set(layers if linear_layers is None else linear_layers)
    residualize_layer_set = set(layers if residualize_layers is None else residualize_layers)
    shuffle_layer_set = set(layers if shuffle_layers is None else shuffle_layers)
    heldout_sources = list(heldout_sources or [])
    prediction_metadata_fields = list(
        prediction_metadata_fields or DEFAULT_PREDICTION_METADATA_FIELDS
    )
    rows = read_jsonl(metadata_path)
    add_length_buckets(rows)
    if len(rows) != activations.shape[0]:
        raise ValueError(
            f"Metadata rows ({len(rows)}) do not match activations ({activations.shape[0]})"
        )

    linear_results: List[Dict[str, Any]] = []
    metadata_results: List[Dict[str, Any]] = []
    residualized_results: List[Dict[str, Any]] = []
    label_shuffle_results: List[Dict[str, Any]] = []
    prediction_records: List[Dict[str, Any]] = []
    prediction_task_set = set(prediction_tasks)
    leace_covariance_cache: Dict[Tuple[int, Tuple[int, ...], float], Mapping[str, np.ndarray]] = {}

    for task in tasks:
        for split in splits:
            split_pair = split_indices(
                rows,
                task,
                split,
                seed,
                heldout_sources=heldout_sources,
                heldout_field=heldout_field,
            )
            if split_pair is None:
                continue
            train_indices, test_indices = split_pair
            if not valid_split(rows, train_indices, test_indices, task):
                continue
            y_train = labels_for(rows, train_indices, task)
            y_test = labels_for(rows, test_indices, task)
            for layer_pos, layer in enumerate(layers):
                if layer not in linear_layer_set:
                    continue
                metrics, _, y_pred, score_payloads = fit_linear_probe_with_outputs(
                    activations[train_indices, layer_pos, :],
                    y_train,
                    activations[test_indices, layer_pos, :],
                    y_test,
                    seed=seed,
                    classifier=classifier,
                )
                if prediction_output_jsonl is not None and task in prediction_task_set:
                    prediction_records.extend(
                        prediction_records_for_split(
                            rows,
                            test_indices,
                            y_test,
                            y_pred,
                            score_payloads,
                            activations_path=activations_path,
                            metadata_path=metadata_path,
                            task=task,
                            split=split,
                            layer=layer,
                            layer_pos=layer_pos,
                            train_n=len(train_indices),
                            classifier=classifier,
                            seed=seed,
                            metadata_fields=prediction_metadata_fields,
                        )
                    )
                linear_results.append(
                    {
                        "task": task,
                        "split": split,
                        "layer": layer,
                        "layer_pos": layer_pos,
                        "train_n": int(len(train_indices)),
                        "test_n": int(len(test_indices)),
                        "train_classes": sorted(set(y_train.tolist())),
                        "test_classes": sorted(set(y_test.tolist())),
                        **metrics,
                    }
                )
                if run_label_shuffle and task == "target_label" and layer in shuffle_layer_set:
                    rng = np.random.default_rng(seed + layer_pos)
                    shuffled_y_train = rng.permutation(y_train)
                    shuffle_metrics = fit_linear_probe(
                        activations[train_indices, layer_pos, :],
                        shuffled_y_train,
                        activations[test_indices, layer_pos, :],
                        y_test,
                        seed=seed,
                        classifier=classifier,
                    )
                    label_shuffle_results.append(
                        {
                            "task": task,
                            "split": split,
                            "layer": layer,
                            "layer_pos": layer_pos,
                            "train_n": int(len(train_indices)),
                            "test_n": int(len(test_indices)),
                            **shuffle_metrics,
                        }
                    )

    for feature in metadata_features:
        for split in splits:
            split_pair = split_indices(
                rows,
                "target_label",
                split,
                seed,
                heldout_sources=heldout_sources,
                heldout_field=heldout_field,
            )
            if split_pair is None:
                continue
            train_indices, test_indices = split_pair
            if not valid_split(rows, train_indices, test_indices, "target_label"):
                continue
            metrics = fit_metadata_baseline(
                rows,
                train_indices,
                test_indices,
                feature=feature,
                target="target_label",
                seed=seed,
            )
            metadata_results.append(
                {
                    "feature": feature,
                    "target": "target_label",
                    "split": split,
                    "train_n": int(len(train_indices)),
                    "test_n": int(len(test_indices)),
                    **metrics,
                }
            )

    if run_residualized:
        for method in erasure_methods:
            for feature in residualize_features:
                for split in splits:
                    split_pair = split_indices(
                        rows,
                        "target_label",
                        split,
                        seed,
                        heldout_sources=heldout_sources,
                        heldout_field=heldout_field,
                    )
                    if split_pair is None:
                        continue
                    train_indices, test_indices = split_pair
                    if not valid_split(rows, train_indices, test_indices, "target_label"):
                        continue
                    if not valid_split(rows, train_indices, test_indices, feature):
                        continue
                    y_train = labels_for(rows, train_indices, "target_label")
                    y_test = labels_for(rows, test_indices, "target_label")
                    confound_train = labels_for(rows, train_indices, feature)
                    confound_test = labels_for(rows, test_indices, feature)
                    for layer_pos, layer in enumerate(layers):
                        if layer not in residualize_layer_set:
                            continue
                        leace_prepared = None
                        if method == "leace":
                            cache_key = (layer, tuple(train_indices.tolist()), leace_ridge)
                            leace_prepared = leace_covariance_cache.get(cache_key)
                            if leace_prepared is None:
                                leace_prepared = _prepare_leace_covariance(
                                    activations[train_indices, layer_pos, :],
                                    leace_ridge,
                                )
                                leace_covariance_cache[cache_key] = leace_prepared
                        x_train_res, x_test_res, erase_info = erase_by_feature(
                            method,
                            activations[train_indices, layer_pos, :],
                            activations[test_indices, layer_pos, :],
                            rows=rows,
                            train_indices=train_indices,
                            test_indices=test_indices,
                            feature=feature,
                            seed=seed,
                            ridge_alpha=ridge_alpha,
                            inlp_iterations=inlp_iterations,
                            leace_ridge=leace_ridge,
                            leace_prepared=leace_prepared,
                        )
                        metrics = fit_linear_probe(
                            x_train_res,
                            y_train,
                            x_test_res,
                            y_test,
                            seed=seed,
                            classifier=classifier,
                        )
                        leakage_metrics = fit_linear_probe(
                            x_train_res,
                            confound_train,
                            x_test_res,
                            confound_test,
                            seed=seed,
                            classifier=classifier,
                        )
                        residualized_results.append(
                            {
                                "target": "target_label",
                                "residualized_feature": feature,
                                "erasure_method": method,
                                "split": split,
                                "layer": layer,
                                "layer_pos": layer_pos,
                                "train_n": int(len(train_indices)),
                                "test_n": int(len(test_indices)),
                                "ridge_alpha": ridge_alpha,
                                "inlp_iterations": inlp_iterations,
                                "leace_ridge": leace_ridge,
                                "removed_rank": int(erase_info.get("removed_rank", 0)),
                                "confound_leakage_accuracy": leakage_metrics["accuracy"],
                                "confound_leakage_balanced_accuracy": leakage_metrics["balanced_accuracy"],
                                "confound_leakage_macro_f1": leakage_metrics["macro_f1"],
                                "erasure_info": erase_info,
                                **metrics,
                            }
                        )

    result = {
        "activations": str(activations_path),
        "metadata": str(metadata_path),
        "num_rows": int(len(rows)),
        "activation_shape": list(activations.shape),
        "layers": layers,
        "linear_layers": sorted(linear_layer_set),
        "tasks": list(tasks),
        "splits": list(splits),
        "heldout_sources": heldout_sources,
        "heldout_field": heldout_field,
        "metadata_features": list(metadata_features),
        "residualize_features": list(residualize_features),
        "residualize_layers": sorted(residualize_layer_set),
        "shuffle_layers": sorted(shuffle_layer_set),
        "erasure_methods": list(erasure_methods),
        "inlp_iterations": inlp_iterations,
        "leace_ridge": leace_ridge,
        "run_residualized": run_residualized,
        "run_label_shuffle": run_label_shuffle,
        "classifier": classifier,
        "ridge_alpha": ridge_alpha,
        "prediction_output_jsonl": str(prediction_output_jsonl) if prediction_output_jsonl else None,
        "prediction_tasks": list(prediction_tasks),
        "prediction_metadata_fields": prediction_metadata_fields,
        "linear_probes": linear_results,
        "metadata_baselines": metadata_results,
        "residualized_probes": residualized_results,
        "label_shuffle_controls": label_shuffle_results,
    }
    write_json(result, output_json)
    if prediction_output_jsonl is not None:
        write_jsonl(prediction_records, prediction_output_jsonl)
    if report_markdown is not None:
        write_markdown_report(result, report_markdown)
    return result


def parse_csv(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_int_csv(value: Optional[str]) -> Optional[List[int]]:
    if value is None:
        return None
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--tasks", default="target_label,template_id,source_family,length_bucket")
    parser.add_argument("--metadata-features", default="template_id,source_family,length_bucket")
    parser.add_argument("--residualize-features", default="template_id,source_family,length_bucket")
    parser.add_argument("--linear-layers")
    parser.add_argument("--residualize-layers")
    parser.add_argument("--shuffle-layers")
    parser.add_argument("--splits", default="random,confounded_id,counterfactual")
    parser.add_argument(
        "--heldout-source",
        action="append",
        default=[],
        help="Dataset source to hold out when using the source_heldout split.",
    )
    parser.add_argument(
        "--heldout-field",
        help=(
            "Metadata field used by source_heldout. Defaults to dataset_source with "
            "fallbacks to source_dataset and source_family."
        ),
    )
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--erasure-methods", default="ridge_residual")
    parser.add_argument("--inlp-iterations", type=int, default=8)
    parser.add_argument("--leace-ridge", type=float, default=1e-4)
    parser.add_argument("--classifier", choices=["ridge", "linearsvc"], default="ridge")
    parser.add_argument(
        "--prediction-output-jsonl",
        help="Optional JSONL path for per-example test predictions and decision scores.",
    )
    parser.add_argument(
        "--prediction-tasks",
        default="target_label",
        help="Comma-separated tasks to export when --prediction-output-jsonl is set.",
    )
    parser.add_argument(
        "--prediction-metadata-fields",
        help=(
            "Comma-separated metadata fields to include in prediction JSONL exports. "
            "Defaults to a broad set covering FEVER and high-stakes audits."
        ),
    )
    parser.add_argument("--skip-residualized", action="store_true")
    parser.add_argument("--skip-label-shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = run_probe_audit(
        activations_path=Path(args.activations),
        metadata_path=Path(args.metadata),
        output_json=Path(args.output),
        report_markdown=Path(args.report_md) if args.report_md else None,
        tasks=parse_csv(args.tasks),
        metadata_features=parse_csv(args.metadata_features),
        residualize_features=parse_csv(args.residualize_features),
        linear_layers=parse_int_csv(args.linear_layers),
        residualize_layers=parse_int_csv(args.residualize_layers),
        shuffle_layers=parse_int_csv(args.shuffle_layers),
        erasure_methods=parse_csv(args.erasure_methods),
        inlp_iterations=args.inlp_iterations,
        leace_ridge=args.leace_ridge,
        splits=parse_csv(args.splits),
        heldout_sources=args.heldout_source,
        heldout_field=args.heldout_field,
        ridge_alpha=args.ridge_alpha,
        run_residualized=not args.skip_residualized,
        run_label_shuffle=not args.skip_label_shuffle,
        classifier=args.classifier,
        seed=args.seed,
        prediction_output_jsonl=(
            Path(args.prediction_output_jsonl) if args.prediction_output_jsonl else None
        ),
        prediction_tasks=parse_csv(args.prediction_tasks),
        prediction_metadata_fields=(
            parse_csv(args.prediction_metadata_fields)
            if args.prediction_metadata_fields
            else None
        ),
    )
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
