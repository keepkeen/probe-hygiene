"""Cross-fitted FEVER text/output baseline and activation-increment audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from probe_hygiene.activations import sha256_file
from probe_hygiene.fever_nested_selection import write_json, write_jsonl
from probe_hygiene.probe import read_jsonl

STACKER_METHODS = ("tfidf_claim", "e5_claim", "activation_only")
METHODS = (
    "text_metadata",
    "text_output",
    "text_output_activation",
    "activation_residual",
)


def best_balanced_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    thresholds = np.r_[np.inf, np.unique(scores)[::-1], -np.inf]
    best_threshold = 0.0
    best_score = -1.0
    for threshold in thresholds:
        prediction = (scores >= threshold).astype(np.int64)
        score = float(balanced_accuracy_score(y, prediction))
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def ece_binary(y_true: np.ndarray, probabilities: np.ndarray, *, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (
            (probabilities >= low) & (probabilities <= high)
            if high == 1.0
            else (probabilities >= low) & (probabilities < high)
        )
        if np.any(mask):
            error += float(np.mean(mask)) * abs(
                float(np.mean(probabilities[mask])) - float(np.mean(y_true[mask]))
            )
    return error


def resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def stable_hash_features(value: str, *, prefix: str, dimensions: int) -> np.ndarray:
    output = np.zeros(dimensions, dtype=np.float64)
    digest = hashlib.sha256(f"{prefix}:{value}".encode()).digest()
    output[int.from_bytes(digest[:8], "little") % dimensions] = 1.0
    return output


def metadata_features(row: Mapping[str, Any], *, hash_dimensions: int) -> np.ndarray:
    negation = str(row.get("negation_flag", "False")).lower() in {"1", "true", "yes"}
    numeric = np.asarray(
        [
            float(negation),
            float(row.get("claim_length_words", 0.0)),
            float(row.get("prompt_length_words", 0.0)),
        ],
        dtype=np.float64,
    )
    source = stable_hash_features(
        str(row.get("source_family", "unknown")),
        prefix="source",
        dimensions=hash_dimensions,
    )
    topic = stable_hash_features(
        str(row.get("topic", "unknown")),
        prefix="topic",
        dimensions=hash_dimensions,
    )
    return np.concatenate([numeric, source, topic])


def load_metadata(
    path: Path,
    *,
    templates: Sequence[str],
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    selected: Dict[Tuple[str, str], Dict[str, Any]] = {}
    allowed = set(templates)
    for row in read_jsonl(path):
        template = str(row["template_id"])
        if template not in allowed:
            continue
        key = (str(row["semantic_id"]), template)
        if key in selected:
            raise ValueError(f"Duplicate metadata row: {key}")
        selected[key] = dict(row)
    return selected


def load_stacker_scores(
    path: Path,
    *,
    protocols: Sequence[str],
    templates: Sequence[str],
) -> Dict[Tuple[str, str, str, str], Dict[str, Any]]:
    allowed_protocols = set(protocols)
    allowed_templates = set(templates)
    grouped: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for row in iter_jsonl(path):
        method = str(row.get("baseline_method"))
        protocol = str(row.get("base_selection_protocol"))
        template = str(row.get("eval_template"))
        if (
            method not in STACKER_METHODS
            or protocol not in allowed_protocols
            or template not in allowed_templates
        ):
            continue
        key = (str(row["model_id"]), protocol, template, str(row["semantic_id"]))
        record = grouped.setdefault(
            key,
            {
                "outer_test_fold": int(row["outer_test_fold"]),
                "y_true": str(row["y_true"]),
            },
        )
        if int(record["outer_test_fold"]) != int(row["outer_test_fold"]):
            raise ValueError(f"Fold mismatch for {key}")
        if str(record["y_true"]) != str(row["y_true"]):
            raise ValueError(f"Target mismatch for {key}")
        score_key = f"{method}_score"
        if score_key in record:
            raise ValueError(f"Duplicate {method} score for {key}")
        record[score_key] = float(row["score"])
    incomplete = [
        key for key, row in grouped.items() if any(f"{m}_score" not in row for m in STACKER_METHODS)
    ]
    if incomplete:
        raise ValueError(f"Incomplete stacker score rows: {len(incomplete)}")
    return grouped


def load_logit_scores(
    paths_by_model: Mapping[str, Path],
    *,
    template_map: Mapping[str, str],
) -> Dict[Tuple[str, str, str], float]:
    selected: Dict[Tuple[str, str, str], float] = {}
    allowed = set(template_map)
    for model_id, path in paths_by_model.items():
        for row in iter_jsonl(path):
            factorial_template = str(row.get("eval_template"))
            if (
                str(row.get("selection_protocol")) != "fixed_zero"
                or factorial_template not in allowed
            ):
                continue
            template = str(template_map[factorial_template])
            key = (model_id, template, str(row["semantic_id"]))
            if key in selected:
                raise ValueError(f"Duplicate logit score for {key}")
            selected[key] = float(row["score"])
    return selected


def load_extra_output_features(
    paths_by_model: Mapping[str, Path],
    *,
    manifest_path: Path,
    template_map: Mapping[str, str],
    columns: Sequence[int],
) -> Dict[Tuple[str, str, str], np.ndarray]:
    manifest_rows = read_jsonl(manifest_path)
    selected: Dict[Tuple[str, str, str], np.ndarray] = {}
    for model_id, path in paths_by_model.items():
        features = np.load(path, mmap_mode="r")
        if features.ndim != 2 or len(features) != len(manifest_rows):
            raise ValueError(f"Output-feature/manifest alignment mismatch for {model_id}")
        if any(column < 0 or column >= features.shape[1] for column in columns):
            raise ValueError(f"Invalid output-feature column for {model_id}")
        for index, row in enumerate(manifest_rows):
            factorial_template = str(row["template_id"])
            if factorial_template not in template_map:
                continue
            key = (
                model_id,
                str(template_map[factorial_template]),
                str(row["semantic_id"]),
            )
            if key in selected:
                raise ValueError(f"Duplicate extra output features for {key}")
            vector = np.asarray(features[index, list(columns)], dtype=np.float64)
            if not np.all(np.isfinite(vector)):
                raise ValueError(f"Non-finite output features for {key}")
            selected[key] = vector
    return selected


def assemble_rows(
    *,
    stacker_scores: Mapping[Tuple[str, str, str, str], Mapping[str, Any]],
    logit_scores: Mapping[Tuple[str, str, str], float],
    metadata: Mapping[Tuple[str, str], Mapping[str, Any]],
    hash_dimensions: int,
    extra_output_features: Optional[Mapping[Tuple[str, str, str], np.ndarray]] = None,
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for (model_id, protocol, template, semantic_id), scores in sorted(stacker_scores.items()):
        metadata_key = (semantic_id, template)
        logit_key = (model_id, template, semantic_id)
        if metadata_key not in metadata:
            raise ValueError(f"Missing metadata for {metadata_key}")
        if logit_key not in logit_scores:
            raise ValueError(f"Missing logit score for {logit_key}")
        if extra_output_features is not None and logit_key not in extra_output_features:
            raise ValueError(f"Missing extra output features for {logit_key}")
        meta = metadata[metadata_key]
        fold = int(scores["outer_test_fold"])
        if int(meta["semantic_fold"]) != fold:
            raise ValueError(f"Prediction/metadata fold mismatch for {metadata_key}")
        output.append(
            {
                "model_id": model_id,
                "base_selection_protocol": protocol,
                "eval_template": template,
                "semantic_id": semantic_id,
                "outer_test_fold": fold,
                "page_component": str(meta.get("page_component", semantic_id)),
                "y_true": str(scores["y_true"]),
                "tfidf_score": float(scores["tfidf_claim_score"]),
                "e5_score": float(scores["e5_claim_score"]),
                "logit_margin": float(logit_scores[logit_key]),
                "activation_score": float(scores["activation_only_score"]),
                "extra_output_features": (
                    np.asarray(extra_output_features[logit_key], dtype=np.float64)
                    if extra_output_features is not None
                    else np.empty(0, dtype=np.float64)
                ),
                "metadata_features": metadata_features(meta, hash_dimensions=hash_dimensions),
            }
        )
    return output


def direct_features(rows: Sequence[Mapping[str, Any]], method: str) -> np.ndarray:
    shared = np.asarray(
        [[float(row["tfidf_score"]), float(row["e5_score"])] for row in rows],
        dtype=np.float64,
    )
    metadata = np.stack([np.asarray(row["metadata_features"]) for row in rows])
    text = np.concatenate([shared, metadata], axis=1)
    if method == "text_metadata":
        return text
    extra = np.stack([np.asarray(row["extra_output_features"]) for row in rows])
    output = np.column_stack([text, [float(row["logit_margin"]) for row in rows], extra])
    if method == "text_output":
        return output
    if method == "text_output_activation":
        return np.column_stack([output, [float(row["activation_score"]) for row in rows]])
    raise ValueError(f"Unsupported direct method: {method}")


def binary_targets(rows: Sequence[Mapping[str, Any]], positive_label: str) -> np.ndarray:
    return np.asarray([str(row["y_true"]) == positive_label for row in rows], dtype=np.int64)


def fit_direct(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    method: str,
    positive_label: str,
    seed: int,
    c_value: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_train = direct_features(train_rows, method)
    x_eval = direct_features(eval_rows, method)
    y_train = binary_targets(train_rows, positive_label)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=5000,
            random_state=seed,
        ),
    )
    model.fit(x_train, y_train)
    probabilities = np.asarray(model.predict_proba(x_eval)[:, 1], dtype=np.float64)
    scores = np.asarray(model.decision_function(x_eval), dtype=np.float64)
    coefficients = np.asarray(model.steps[-1][1].coef_[0], dtype=np.float64)
    return probabilities, scores, coefficients


def fit_residual(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    positive_label: str,
    seed: int,
    c_value: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_train = direct_features(train_rows, "text_output")
    x_eval = direct_features(eval_rows, "text_output")
    activation_train = np.asarray([float(row["activation_score"]) for row in train_rows])
    activation_eval = np.asarray([float(row["activation_score"]) for row in eval_rows])
    residualizer = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    residualizer.fit(x_train, activation_train)
    residual_train = activation_train - residualizer.predict(x_train)
    residual_eval = activation_eval - residualizer.predict(x_eval)
    classifier = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=5000,
        random_state=seed,
    )
    classifier.fit(residual_train.reshape(-1, 1), binary_targets(train_rows, positive_label))
    probabilities = np.asarray(
        classifier.predict_proba(residual_eval.reshape(-1, 1))[:, 1], dtype=np.float64
    )
    scores = np.asarray(
        classifier.decision_function(residual_eval.reshape(-1, 1)), dtype=np.float64
    )
    return probabilities, scores, np.asarray(classifier.coef_[0], dtype=np.float64)


def fit_method(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    method: str,
    positive_label: str,
    seed: int,
    c_value: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if method == "activation_residual":
        return fit_residual(
            train_rows,
            eval_rows,
            positive_label=positive_label,
            seed=seed,
            c_value=c_value,
        )
    return fit_direct(
        train_rows,
        eval_rows,
        method=method,
        positive_label=positive_label,
        seed=seed,
        c_value=c_value,
    )


def calibrated_outer_predictions(
    rows: Sequence[Mapping[str, Any]],
    *,
    method: str,
    positive_label: str,
    negative_label: str,
    seed: int,
    c_value: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    output: List[Dict[str, Any]] = []
    fold_records: List[Dict[str, Any]] = []
    for outer_fold in sorted({int(row["outer_test_fold"]) for row in rows}):
        train_rows = [row for row in rows if int(row["outer_test_fold"]) != outer_fold]
        test_rows = [row for row in rows if int(row["outer_test_fold"]) == outer_fold]
        train_folds = sorted({int(row["outer_test_fold"]) for row in train_rows})
        calibration_probs = np.empty(len(train_rows), dtype=np.float64)
        train_positions = {id(row): index for index, row in enumerate(train_rows)}
        for calibration_fold in train_folds:
            fit_rows = [
                row for row in train_rows if int(row["outer_test_fold"]) != calibration_fold
            ]
            validation_rows = [
                row for row in train_rows if int(row["outer_test_fold"]) == calibration_fold
            ]
            probabilities, _scores, _coef = fit_method(
                fit_rows,
                validation_rows,
                method=method,
                positive_label=positive_label,
                seed=seed + 100 * outer_fold + calibration_fold,
                c_value=c_value,
            )
            for row, probability in zip(validation_rows, probabilities):
                calibration_probs[train_positions[id(row)]] = probability
        threshold = best_balanced_threshold(
            binary_targets(train_rows, positive_label), calibration_probs
        )
        probabilities, scores, coefficients = fit_method(
            train_rows,
            test_rows,
            method=method,
            positive_label=positive_label,
            seed=seed + outer_fold,
            c_value=c_value,
        )
        predictions = probabilities >= threshold
        for row, probability, score, prediction in zip(
            test_rows, probabilities, scores, predictions
        ):
            output.append(
                {
                    "model_id": str(row["model_id"]),
                    "base_selection_protocol": str(row["base_selection_protocol"]),
                    "eval_template": str(row["eval_template"]),
                    "semantic_id": str(row["semantic_id"]),
                    "outer_test_fold": outer_fold,
                    "page_component": str(row["page_component"]),
                    "method": method,
                    "y_true": str(row["y_true"]),
                    "y_pred": positive_label if bool(prediction) else negative_label,
                    "probability": float(probability),
                    "score": float(score),
                    "threshold": float(threshold),
                    "correct": str(row["y_true"])
                    == (positive_label if bool(prediction) else negative_label),
                }
            )
        fold_records.append(
            {
                "outer_test_fold": outer_fold,
                "method": method,
                "meta_train_folds": train_folds,
                "threshold_calibration": (
                    "leave-one-outer-fold-out predictions within the four meta-training folds"
                ),
                "threshold": float(threshold),
                "coefficient_l2": float(np.linalg.norm(coefficients)),
                "activation_coefficient": (
                    float(coefficients[-1])
                    if method == "text_output_activation"
                    else float(coefficients[0])
                    if method == "activation_residual"
                    else None
                ),
            }
        )
    return output, fold_records


def fold_weighted_metric(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    positive_label: str,
) -> float:
    values = []
    weights = []
    for fold in sorted({int(row["outer_test_fold"]) for row in rows}):
        subset = [row for row in rows if int(row["outer_test_fold"]) == fold]
        y = binary_targets(subset, positive_label)
        scores = np.asarray([float(row["probability"]) for row in subset])
        if len(set(y.tolist())) < 2:
            continue
        value = (
            roc_auc_score(y, scores) if metric == "auroc" else average_precision_score(y, scores)
        )
        values.append(float(value))
        weights.append(len(subset))
    if not values:
        return float("nan")
    return float(np.average(values, weights=weights))


def aggregate_prediction_metrics(
    rows: Sequence[Mapping[str, Any]],
    *,
    positive_label: str,
    negative_label: str,
) -> Dict[str, Any]:
    y = binary_targets(rows, positive_label)
    pred = np.asarray([str(row["y_pred"]) == positive_label for row in rows], dtype=np.int64)
    probabilities = np.asarray([float(row["probability"]) for row in rows])
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": len(rows),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "auroc": fold_weighted_metric(rows, "auroc", positive_label=positive_label),
        "auprc": fold_weighted_metric(rows, "auprc", positive_label=positive_label),
        "brier": float(brier_score_loss(y, probabilities)),
        "ece": float(ece_binary(y, probabilities)),
        "false_positive_rate": float(fp / (fp + tn)),
        "false_negative_rate": float(fn / (fn + tp)),
        "predicted_positive_rate": float(np.mean(pred)),
        "true_positive_rate": float(np.mean(y)),
        "positive_label": positive_label,
        "negative_label": negative_label,
    }


def cluster_bootstrap_delta(
    base_rows: Sequence[Mapping[str, Any]],
    full_rows: Sequence[Mapping[str, Any]],
    *,
    positive_label: str,
    samples: int,
    seed: int,
) -> Dict[str, List[float]]:
    base_by_id = {str(row["semantic_id"]): row for row in base_rows}
    full_by_id = {str(row["semantic_id"]): row for row in full_rows}
    if set(base_by_id) != set(full_by_id):
        raise ValueError("Paired comparison coverage mismatch")
    paired = [(base_by_id[key], full_by_id[key]) for key in sorted(base_by_id)]
    clusters_by_fold: Dict[int, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for index, (base, full) in enumerate(paired):
        if str(base["y_true"]) != str(full["y_true"]):
            raise ValueError("Paired comparison target mismatch")
        clusters_by_fold[int(base["outer_test_fold"])][str(base["page_component"])].append(index)
    rng = np.random.default_rng(seed)
    metrics = ("accuracy", "balanced_accuracy", "auroc", "auprc", "brier", "ece")
    draws = {metric: [] for metric in metrics}
    for _ in range(samples):
        indices: List[int] = []
        for clusters in clusters_by_fold.values():
            names = list(clusters)
            sampled = rng.choice(names, size=len(names), replace=True)
            for name in sampled:
                indices.extend(clusters[str(name)])
        sampled_base = [paired[index][0] for index in indices]
        sampled_full = [paired[index][1] for index in indices]
        base_metrics = aggregate_prediction_metrics(
            sampled_base,
            positive_label=positive_label,
            negative_label="false",
        )
        full_metrics = aggregate_prediction_metrics(
            sampled_full,
            positive_label=positive_label,
            negative_label="false",
        )
        for metric in metrics:
            draws[metric].append(float(full_metrics[metric]) - float(base_metrics[metric]))
    return {
        metric: [float(value) for value in np.quantile(draws[metric], [0.025, 0.975])]
        for metric in metrics
    }


def build_joint_audit(
    *,
    config_path: Path,
    base_dir: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    templates = [str(item) for item in config["templates"]]
    protocols = [str(item) for item in config.get("protocols", ["id_selected"])]
    positive_label = str(config.get("positive_label", "truthful"))
    negative_label = str(config.get("negative_label", "false"))
    hash_dimensions = int(config.get("metadata_hash_dimensions", 32))
    metadata = load_metadata(resolve_path(base_dir, str(config["metadata"])), templates=templates)
    stacker_scores = load_stacker_scores(
        resolve_path(base_dir, str(config["stacker_predictions"])),
        protocols=protocols,
        templates=templates,
    )
    logit_scores = load_logit_scores(
        {
            str(model_id): resolve_path(base_dir, str(path))
            for model_id, path in config["logit_predictions"].items()
        },
        template_map={str(key): str(value) for key, value in config["template_map"].items()},
    )
    extra_output_features = None
    if config.get("output_feature_arrays"):
        extra_output_features = load_extra_output_features(
            {
                str(model_id): resolve_path(base_dir, str(path))
                for model_id, path in config["output_feature_arrays"].items()
            },
            manifest_path=resolve_path(base_dir, str(config["output_feature_manifest"])),
            template_map={str(key): str(value) for key, value in config["template_map"].items()},
            columns=[int(item) for item in config["output_feature_columns"]],
        )
    assembled = assemble_rows(
        stacker_scores=stacker_scores,
        logit_scores=logit_scores,
        metadata=metadata,
        hash_dimensions=hash_dimensions,
        extra_output_features=extra_output_features,
    )
    predictions: List[Dict[str, Any]] = []
    fold_records: List[Dict[str, Any]] = []
    groups = sorted(
        {
            (
                str(row["model_id"]),
                str(row["base_selection_protocol"]),
                str(row["eval_template"]),
            )
            for row in assembled
        }
    )
    for group_index, (model_id, protocol, template) in enumerate(groups):
        group_rows = [
            row
            for row in assembled
            if str(row["model_id"]) == model_id
            and str(row["base_selection_protocol"]) == protocol
            and str(row["eval_template"]) == template
        ]
        for method_index, method in enumerate(METHODS):
            method_predictions, method_folds = calibrated_outer_predictions(
                group_rows,
                method=method,
                positive_label=positive_label,
                negative_label=negative_label,
                seed=int(config.get("seed", 3901)) + 1000 * group_index + method_index,
                c_value=float(config.get("meta_logistic_c", 1.0)),
            )
            predictions.extend(method_predictions)
            for record in method_folds:
                fold_records.append(
                    {
                        "model_id": model_id,
                        "base_selection_protocol": protocol,
                        "eval_template": template,
                        **record,
                    }
                )
    aggregate_metrics = []
    comparisons = []
    for model_id, protocol, template in groups:
        by_method = {
            method: [
                row
                for row in predictions
                if str(row["model_id"]) == model_id
                and str(row["base_selection_protocol"]) == protocol
                and str(row["eval_template"]) == template
                and str(row["method"]) == method
            ]
            for method in METHODS
        }
        metrics_by_method = {}
        for method, method_rows in by_method.items():
            metrics = aggregate_prediction_metrics(
                method_rows,
                positive_label=positive_label,
                negative_label=negative_label,
            )
            metrics_by_method[method] = metrics
            aggregate_metrics.append(
                {
                    "model_id": model_id,
                    "base_selection_protocol": protocol,
                    "eval_template": template,
                    "method": method,
                    **metrics,
                }
            )
        base = metrics_by_method["text_output"]
        full = metrics_by_method["text_output_activation"]
        comparisons.append(
            {
                "model_id": model_id,
                "base_selection_protocol": protocol,
                "eval_template": template,
                "base_method": "text_output",
                "full_method": "text_output_activation",
                "deltas": {
                    metric: float(full[metric]) - float(base[metric])
                    for metric in (
                        "accuracy",
                        "balanced_accuracy",
                        "auroc",
                        "auprc",
                        "brier",
                        "ece",
                        "false_positive_rate",
                        "false_negative_rate",
                    )
                },
                "cluster_bootstrap_95": cluster_bootstrap_delta(
                    by_method["text_output"],
                    by_method["text_output_activation"],
                    positive_label=positive_label,
                    samples=int(config.get("bootstrap_samples", 1000)),
                    seed=int(config.get("seed", 3901)) + len(comparisons),
                ),
            }
        )
    result = {
        "protocol": str(
            config.get("protocol", "phase39_oof_joint_text_metadata_output_activation_v1")
        ),
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "input_sha256": {
            "metadata": sha256_file(resolve_path(base_dir, str(config["metadata"]))),
            "stacker_predictions": sha256_file(
                resolve_path(base_dir, str(config["stacker_predictions"]))
            ),
            "logit_predictions": {
                str(model_id): sha256_file(resolve_path(base_dir, str(path)))
                for model_id, path in config["logit_predictions"].items()
            },
            "output_feature_manifest": (
                sha256_file(resolve_path(base_dir, str(config["output_feature_manifest"])))
                if config.get("output_feature_manifest")
                else None
            ),
            "output_feature_arrays": {
                str(model_id): sha256_file(resolve_path(base_dir, str(path)))
                for model_id, path in config.get("output_feature_arrays", {}).items()
            },
        },
        "cross_fitting": (
            "base scores are outer-fold OOF; each meta outer fold trains on the other four OOF "
            "folds, calibrates its threshold from leave-one-fold-out predictions inside those "
            "four folds, and evaluates the untouched fifth fold once"
        ),
        "output_features": [
            "same-model true/false next-token margin",
            *[str(item) for item in config.get("output_feature_names", [])],
        ],
        "output_feature_limit": (
            None
            if config.get("output_feature_arrays")
            else "entropy and sequence NLL require the versioned logit-feature extraction"
        ),
        "metadata_features": [
            "negation_flag",
            "claim_length_words",
            "prompt_length_words",
            f"source_family_hash_{hash_dimensions}",
            f"topic_hash_{hash_dimensions}",
        ],
        "aggregate_metrics": aggregate_metrics,
        "incremental_comparisons": comparisons,
        "fold_records": fold_records,
    }
    return result, predictions


def write_report(result: Mapping[str, Any], path: Path) -> None:
    if result["output_feature_limit"] is None:
        output_description = (
            "The output baseline includes the following same-model features: "
            + ", ".join(f"`{item}`" for item in result["output_features"])
            + "."
        )
    else:
        output_description = (
            "The output baseline currently includes only the same-model true/false next-token "
            "margin. Entropy and sequence NLL remain pending the versioned output-feature "
            "extraction."
        )
    lines = [
        "# FEVER Joint Text, Output, and Activation Audit",
        "",
        f"Protocol: `{result['protocol']}`",
        "",
        str(result["cross_fitting"]),
        "",
        output_description,
        "",
        "## Metrics",
        "",
        "| Model | Protocol | Template | Method | BAcc | AUROC | AUPRC | Brier | ECE | FPR | FNR |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["aggregate_metrics"]:
        lines.append(
            "| {model_id} | {base_selection_protocol} | {eval_template} | {method} | "
            "{balanced_accuracy:.3f} | {auroc:.3f} | {auprc:.3f} | {brier:.3f} | "
            "{ece:.3f} | {false_positive_rate:.3f} | {false_negative_rate:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Activation Increment over Text + Output",
            "",
            "| Model | Protocol | Template | Delta BAcc [95%] | "
            "Delta AUROC [95%] | Delta Brier [95%] |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for row in result["incremental_comparisons"]:
        delta = row["deltas"]
        ci = row["cluster_bootstrap_95"]
        lines.append(
            f"| {row['model_id']} | {row['base_selection_protocol']} | {row['eval_template']} | "
            f"{delta['balanced_accuracy']:+.3f} "
            f"[{ci['balanced_accuracy'][0]:+.3f}, "
            f"{ci['balanced_accuracy'][1]:+.3f}] | "
            f"{delta['auroc']:+.3f} [{ci['auroc'][0]:+.3f}, {ci['auroc'][1]:+.3f}] | "
            f"{delta['brier']:+.3f} [{ci['brier'][0]:+.3f}, {ci['brier'][1]:+.3f}] |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-predictions", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result, predictions = build_joint_audit(
        config_path=args.config,
        base_dir=args.base_dir,
    )
    write_json(result, args.output_json)
    write_jsonl(predictions, args.output_predictions)
    write_report(result, args.output_report)


if __name__ == "__main__":
    main()
