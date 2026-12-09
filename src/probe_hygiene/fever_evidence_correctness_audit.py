"""Nested page-heldout audit for evidence-grounded FEVER answer correctness."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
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
from probe_hygiene.fever_joint_output_stacker import ece_binary
from probe_hygiene.fever_nested_selection import write_json, write_jsonl
from probe_hygiene.probe import read_jsonl
from probe_hygiene.robustness_controls import build_classifier

PROTOCOL = "phase39_fever_evidence_correctness_nested_v1"
METHODS = (
    "tfidf_text",
    "output_confidence",
    "text_output",
    "layer0_activation",
    "selected_activation",
    "text_output_activation",
)


def resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def output_features(row: Mapping[str, Any]) -> np.ndarray:
    margin = float(row["true_false_margin"])
    return np.asarray(
        [
            margin,
            abs(margin),
            float(row["restricted_binary_entropy_nats"]),
            float(row["full_vocab_next_token_entropy_nats"]),
            float(row["prompt_mean_nll"]),
            float(row["top1_next_token_log_probability"]),
            float(bool(row["output_format_valid"])),
        ],
        dtype=np.float64,
    )


def labels(rows: Sequence[Mapping[str, Any]], indices: Sequence[int], target: str) -> np.ndarray:
    return np.asarray(
        [str(rows[int(index)][target]) == "correct" for index in indices],
        dtype=np.int64,
    )


def template_indices(
    rows: Sequence[Mapping[str, Any]],
    *,
    template: str,
    folds: Iterable[int],
) -> np.ndarray:
    allowed = set(map(int, folds))
    return np.asarray(
        [
            index
            for index, row in enumerate(rows)
            if str(row["template_id"]) == template and int(row["semantic_fold"]) in allowed
        ],
        dtype=np.int64,
    )


def positive_decision_scores(model: Any, x: np.ndarray) -> np.ndarray:
    raw = np.asarray(model.decision_function(x), dtype=np.float64)
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    classes = [int(item) for item in estimator.classes_]
    if raw.ndim == 1:
        if classes != [0, 1]:
            if classes == [1, 0]:
                return -raw
            raise ValueError(f"Unexpected binary class order: {classes}")
        return raw
    positive_position = classes.index(1)
    return raw[:, positive_position]


def fit_probe(
    activations: np.ndarray,
    *,
    layer_position: int,
    train_indices: Sequence[int],
    eval_indices: Sequence[int],
    y_train: np.ndarray,
    config: Mapping[str, Any],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    x_train = np.asarray(
        activations[np.asarray(train_indices), layer_position, :], dtype=np.float32
    )
    x_eval = np.asarray(activations[np.asarray(eval_indices), layer_position, :], dtype=np.float32)
    model = build_classifier(config, seed)
    model.fit(x_train, y_train)
    return positive_decision_scores(model, x_eval), np.asarray(
        model.predict(x_eval), dtype=np.int64
    )


def candidate_grid(config: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            "layer": int(item["layer"]),
            "config": {str(key): value for key, value in item["config"].items()},
            "candidate_id": str(item["candidate_id"]),
        }
        for item in config["activation_candidates"]
    ]


def select_candidate(
    candidates: Sequence[Mapping[str, Any]],
    *,
    protocol: str,
) -> Dict[str, Any]:
    if protocol not in {"id_selected", "shift_selected", "mixed_selected"}:
        raise ValueError(f"Unsupported selection protocol: {protocol}")
    score_key = {
        "id_selected": "id_balanced_accuracy",
        "shift_selected": "shift_balanced_accuracy",
        "mixed_selected": "mixed_balanced_accuracy",
    }[protocol]
    ranked = sorted(
        enumerate(candidates),
        key=lambda pair: (-float(pair[1][score_key]), pair[0]),
    )
    return {
        **dict(ranked[0][1]),
        "selection_protocol": protocol,
        "selection_score": float(ranked[0][1][score_key]),
    }


def evaluate_activation_candidates(
    *,
    activations: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    layer_positions: Mapping[int, int],
    candidates: Sequence[Mapping[str, Any]],
    outer_fold: int,
    folds: Sequence[int],
    id_template: str,
    shift_template: str,
    target: str,
    seed: int,
) -> List[Dict[str, Any]]:
    train_folds = [fold for fold in folds if int(fold) != int(outer_fold)]
    id_train = template_indices(rows, template=id_template, folds=train_folds)
    shift_train = template_indices(rows, template=shift_template, folds=train_folds)
    output: List[Dict[str, Any]] = []
    for candidate_index, candidate in enumerate(candidates):
        layer = int(candidate["layer"])
        if layer not in layer_positions:
            raise ValueError(f"Candidate layer {layer} is absent from extraction")
        id_true: List[int] = []
        id_pred: List[int] = []
        for inner_fold in train_folds:
            inner_train_folds = [fold for fold in train_folds if fold != inner_fold]
            fit_indices = template_indices(rows, template=id_template, folds=inner_train_folds)
            validation_indices = template_indices(rows, template=id_template, folds=[inner_fold])
            y_fit = labels(rows, fit_indices, target)
            y_validation = labels(rows, validation_indices, target)
            _scores, predictions = fit_probe(
                activations,
                layer_position=layer_positions[layer],
                train_indices=fit_indices,
                eval_indices=validation_indices,
                y_train=y_fit,
                config=candidate["config"],
                seed=seed + 100 * candidate_index + inner_fold,
            )
            id_true.extend(y_validation.tolist())
            id_pred.extend(predictions.tolist())
        y_id_train = labels(rows, id_train, target)
        y_shift = labels(rows, shift_train, target)
        _scores, shift_predictions = fit_probe(
            activations,
            layer_position=layer_positions[layer],
            train_indices=id_train,
            eval_indices=shift_train,
            y_train=y_id_train,
            config=candidate["config"],
            seed=seed + 1000 + candidate_index,
        )
        id_score = float(balanced_accuracy_score(id_true, id_pred))
        shift_score = float(balanced_accuracy_score(y_shift, shift_predictions))
        output.append(
            {
                **dict(candidate),
                "outer_test_fold": int(outer_fold),
                "id_balanced_accuracy": id_score,
                "shift_balanced_accuracy": shift_score,
                "mixed_balanced_accuracy": float((id_score + shift_score) / 2.0),
            }
        )
    return output


def select_logistic_c(
    *,
    rows: Sequence[Mapping[str, Any]],
    train_folds: Sequence[int],
    id_template: str,
    target: str,
    c_values: Sequence[float],
    feature_kind: str,
    seed: int,
    max_features: int,
) -> float:
    results = []
    for c_index, c_value in enumerate(c_values):
        all_true: List[int] = []
        all_pred: List[int] = []
        for validation_fold in train_folds:
            fit_folds = [fold for fold in train_folds if fold != validation_fold]
            fit_indices = template_indices(rows, template=id_template, folds=fit_folds)
            validation_indices = template_indices(
                rows, template=id_template, folds=[validation_fold]
            )
            y_fit = labels(rows, fit_indices, target)
            y_validation = labels(rows, validation_indices, target)
            probabilities = fit_base_probabilities(
                rows=rows,
                train_indices=fit_indices,
                eval_indices=validation_indices,
                y_train=y_fit,
                feature_kind=feature_kind,
                c_value=float(c_value),
                seed=seed + 100 * c_index + validation_fold,
                max_features=max_features,
            )
            all_true.extend(y_validation.tolist())
            all_pred.extend((probabilities >= 0.5).astype(np.int64).tolist())
        results.append((float(balanced_accuracy_score(all_true, all_pred)), c_index, c_value))
    return float(sorted(results, key=lambda item: (-item[0], item[1]))[0][2])


def fit_base_probabilities(
    *,
    rows: Sequence[Mapping[str, Any]],
    train_indices: Sequence[int],
    eval_indices: Sequence[int],
    y_train: np.ndarray,
    feature_kind: str,
    c_value: float,
    seed: int,
    max_features: int,
) -> np.ndarray:
    classifier = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=5000,
        random_state=seed,
    )
    if feature_kind == "output":
        x_train = np.stack([output_features(rows[int(index)]) for index in train_indices])
        x_eval = np.stack([output_features(rows[int(index)]) for index in eval_indices])
        model = make_pipeline(StandardScaler(), classifier)
        model.fit(x_train, y_train)
        return np.asarray(model.predict_proba(x_eval)[:, 1], dtype=np.float64)
    if feature_kind == "text":
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=max_features,
            sublinear_tf=True,
        )
        train_text = [str(rows[int(index)]["prompt"]) for index in train_indices]
        eval_text = [str(rows[int(index)]["prompt"]) for index in eval_indices]
        x_train = vectorizer.fit_transform(train_text)
        x_eval = vectorizer.transform(eval_text)
        classifier.fit(x_train, y_train)
        return np.asarray(classifier.predict_proba(x_eval)[:, 1], dtype=np.float64)
    raise ValueError(f"Unsupported base feature kind: {feature_kind}")


def oof_base_probabilities(
    *,
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    train_folds: Sequence[int],
    id_template: str,
    target: str,
    feature_kind: str,
    c_value: float,
    seed: int,
    max_features: int,
) -> np.ndarray:
    positions = {int(index): position for position, index in enumerate(train_indices)}
    output = np.empty(len(train_indices), dtype=np.float64)
    for validation_fold in train_folds:
        fit_folds = [fold for fold in train_folds if fold != validation_fold]
        fit_indices = template_indices(rows, template=id_template, folds=fit_folds)
        validation_indices = template_indices(rows, template=id_template, folds=[validation_fold])
        probabilities = fit_base_probabilities(
            rows=rows,
            train_indices=fit_indices,
            eval_indices=validation_indices,
            y_train=labels(rows, fit_indices, target),
            feature_kind=feature_kind,
            c_value=c_value,
            seed=seed + validation_fold,
            max_features=max_features,
        )
        for index, probability in zip(validation_indices, probabilities):
            output[positions[int(index)]] = probability
    return output


def probe_oof_scores(
    *,
    activations: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    train_folds: Sequence[int],
    id_template: str,
    target: str,
    layer_position: int,
    classifier_config: Mapping[str, Any],
    seed: int,
) -> np.ndarray:
    positions = {int(index): position for position, index in enumerate(train_indices)}
    output = np.empty(len(train_indices), dtype=np.float64)
    for validation_fold in train_folds:
        fit_folds = [fold for fold in train_folds if fold != validation_fold]
        fit_indices = template_indices(rows, template=id_template, folds=fit_folds)
        validation_indices = template_indices(rows, template=id_template, folds=[validation_fold])
        scores, _predictions = fit_probe(
            activations,
            layer_position=layer_position,
            train_indices=fit_indices,
            eval_indices=validation_indices,
            y_train=labels(rows, fit_indices, target),
            config=classifier_config,
            seed=seed + validation_fold,
        )
        for index, score in zip(validation_indices, scores):
            output[positions[int(index)]] = score
    return output


def fit_probability_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    *,
    seed: int,
) -> np.ndarray:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=5000,
            random_state=seed,
        ),
    )
    model.fit(x_train, y_train)
    return np.asarray(model.predict_proba(x_eval)[:, 1], dtype=np.float64)


def fold_weighted_ranking_metric(
    rows: Sequence[Mapping[str, Any]], metric: str
) -> float:
    values: List[float] = []
    weights: List[int] = []
    for fold in sorted({int(row["outer_test_fold"]) for row in rows}):
        subset = [row for row in rows if int(row["outer_test_fold"]) == fold]
        y = np.asarray([int(row["y_true"]) for row in subset])
        probabilities = np.asarray([float(row["probability"]) for row in subset])
        if len(np.unique(y)) < 2:
            continue
        value = (
            roc_auc_score(y, probabilities)
            if metric == "auroc"
            else average_precision_score(y, probabilities)
        )
        values.append(float(value))
        weights.append(len(subset))
    return float(np.average(values, weights=weights)) if values else float("nan")


def prediction_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    y = np.asarray([int(row["y_true"]) for row in rows])
    probabilities = np.asarray([float(row["probability"]) for row in rows])
    predictions = probabilities >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "n": len(rows),
        "correctness_prevalence": float(np.mean(y)),
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "auroc": fold_weighted_ranking_metric(rows, "auroc"),
        "auprc": fold_weighted_ranking_metric(rows, "auprc"),
        "brier": float(brier_score_loss(y, probabilities)),
        "ece": float(ece_binary(y, probabilities)),
        "false_positive_rate": float(fp / (fp + tn)),
        "false_negative_rate": float(fn / (fn + tp)),
    }


def cluster_bootstrap_delta(
    base_rows: Sequence[Mapping[str, Any]],
    full_rows: Sequence[Mapping[str, Any]],
    *,
    samples: int,
    seed: int,
) -> Dict[str, List[float]]:
    def key(row: Mapping[str, Any]) -> Tuple[str, int]:
        return str(row["semantic_id"]), int(row["outer_test_fold"])

    base = {key(row): row for row in base_rows}
    full = {key(row): row for row in full_rows}
    if set(base) != set(full):
        raise ValueError("Incremental comparison coverage mismatch")
    paired = [(base[item], full[item]) for item in sorted(base)]
    clusters: Dict[int, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for index, (base_row, full_row) in enumerate(paired):
        if int(base_row["y_true"]) != int(full_row["y_true"]):
            raise ValueError("Incremental comparison target mismatch")
        clusters[int(base_row["outer_test_fold"])][str(base_row["page_component"])].append(index)
    rng = np.random.default_rng(seed)
    metrics = ("balanced_accuracy", "auroc", "auprc", "brier")
    draws = {metric: [] for metric in metrics}
    for _ in range(samples):
        indices: List[int] = []
        for fold_clusters in clusters.values():
            names = sorted(fold_clusters)
            for name in rng.choice(names, size=len(names), replace=True):
                indices.extend(fold_clusters[str(name)])
        base_metrics = prediction_metrics([paired[index][0] for index in indices])
        full_metrics = prediction_metrics([paired[index][1] for index in indices])
        for metric in metrics:
            draws[metric].append(float(full_metrics[metric]) - float(base_metrics[metric]))
    return {
        metric: [float(value) for value in np.quantile(values, [0.025, 0.975])]
        for metric, values in draws.items()
    }


def validate_model_inputs(
    *,
    base_dir: Path,
    model_id: str,
    model_spec: Mapping[str, Any],
    expected_manifest_sha256: str,
) -> Tuple[List[Dict[str, Any]], np.ndarray, Dict[int, int], Dict[str, Any]]:
    predictions_path = resolve_path(base_dir, str(model_spec["predictions"]))
    activation_path = resolve_path(base_dir, str(model_spec["activations"]))
    summary_path = resolve_path(base_dir, str(model_spec["summary"]))
    state_path = resolve_path(base_dir, str(model_spec["state"]))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    state = json.loads(state_path.read_text(encoding="utf-8"))
    rows = read_jsonl(predictions_path)
    activations = np.load(activation_path, mmap_mode="r")
    if str(summary.get("manifest_sha256")) != expected_manifest_sha256:
        raise ValueError(f"Manifest hash mismatch for {model_id}")
    if str(state.get("fingerprint")) != str(summary.get("extraction_fingerprint")):
        raise ValueError(f"Extraction fingerprint mismatch for {model_id}")
    if not bool(state.get("complete")) or int(state.get("completed_rows", -1)) != len(rows):
        raise ValueError(f"Incomplete extraction for {model_id}")
    if list(activations.shape) != list(summary["activation_shape"]):
        raise ValueError(f"Activation shape mismatch for {model_id}")
    if len(rows) != activations.shape[0]:
        raise ValueError(f"Prediction/activation row mismatch for {model_id}")
    example_ids = [str(row["example_id"]) for row in rows]
    if len(set(example_ids)) != len(example_ids):
        raise ValueError(f"Duplicate prediction example IDs for {model_id}")
    layers = [int(item) for item in summary["resolved_layers"]]
    return rows, activations, {layer: index for index, layer in enumerate(layers)}, summary


def evaluate_model(
    *,
    model_id: str,
    rows: Sequence[Mapping[str, Any]],
    activations: np.ndarray,
    layer_positions: Mapping[int, int],
    config: Mapping[str, Any],
    model_index: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    folds = [int(item) for item in config["folds"]]
    templates = config["templates"]
    id_template = str(templates["train_id"])
    shift_template = str(templates["shift_validation"])
    eval_templates = {
        "train_id": id_template,
        "shift_validation": shift_template,
        "shift_test": str(templates["shift_test"]),
    }
    target = str(config["target"])
    protocols = [str(item) for item in config["selection_protocols"]]
    candidates = candidate_grid(config)
    seed = int(config["seed"]) + 10000 * model_index
    predictions: List[Dict[str, Any]] = []
    selection_records: List[Dict[str, Any]] = []
    fold_records: List[Dict[str, Any]] = []

    for outer_fold in folds:
        train_folds = [fold for fold in folds if fold != outer_fold]
        id_train = template_indices(rows, template=id_template, folds=train_folds)
        y_train = labels(rows, id_train, target)
        if len(np.unique(y_train)) != 2:
            raise ValueError(
                f"Training correctness is single-class for {model_id} fold {outer_fold}"
            )
        evaluated_candidates = evaluate_activation_candidates(
            activations=activations,
            rows=rows,
            layer_positions=layer_positions,
            candidates=candidates,
            outer_fold=outer_fold,
            folds=folds,
            id_template=id_template,
            shift_template=shift_template,
            target=target,
            seed=seed + 1000 * outer_fold,
        )
        selected_by_protocol = {
            protocol: select_candidate(evaluated_candidates, protocol=protocol)
            for protocol in protocols
        }
        for row in evaluated_candidates:
            selection_records.append({"model_id": model_id, **row})

        text_c = select_logistic_c(
            rows=rows,
            train_folds=train_folds,
            id_template=id_template,
            target=target,
            c_values=[float(item) for item in config["tfidf_cs"]],
            feature_kind="text",
            seed=seed + 2000 * outer_fold,
            max_features=int(config["tfidf_max_features"]),
        )
        output_c = select_logistic_c(
            rows=rows,
            train_folds=train_folds,
            id_template=id_template,
            target=target,
            c_values=[float(item) for item in config["output_cs"]],
            feature_kind="output",
            seed=seed + 3000 * outer_fold,
            max_features=int(config["tfidf_max_features"]),
        )
        text_oof = oof_base_probabilities(
            rows=rows,
            train_indices=id_train,
            train_folds=train_folds,
            id_template=id_template,
            target=target,
            feature_kind="text",
            c_value=text_c,
            seed=seed + 4000 * outer_fold,
            max_features=int(config["tfidf_max_features"]),
        )
        output_oof = oof_base_probabilities(
            rows=rows,
            train_indices=id_train,
            train_folds=train_folds,
            id_template=id_template,
            target=target,
            feature_kind="output",
            c_value=output_c,
            seed=seed + 5000 * outer_fold,
            max_features=int(config["tfidf_max_features"]),
        )
        raw_output_train = np.stack([output_features(rows[int(index)]) for index in id_train])
        layer0_config = {"classifier": "ridge", "alpha": 1.0}
        layer0_oof = probe_oof_scores(
            activations=activations,
            rows=rows,
            train_indices=id_train,
            train_folds=train_folds,
            id_template=id_template,
            target=target,
            layer_position=layer_positions[int(config["layer0_baseline_layer"])],
            classifier_config=layer0_config,
            seed=seed + 6000 * outer_fold,
        )

        eval_cache: Dict[str, Dict[str, Any]] = {}
        for environment_role, template in eval_templates.items():
            eval_indices = template_indices(rows, template=template, folds=[outer_fold])
            text_prob = fit_base_probabilities(
                rows=rows,
                train_indices=id_train,
                eval_indices=eval_indices,
                y_train=y_train,
                feature_kind="text",
                c_value=text_c,
                seed=seed + 7000 * outer_fold,
                max_features=int(config["tfidf_max_features"]),
            )
            output_prob = fit_base_probabilities(
                rows=rows,
                train_indices=id_train,
                eval_indices=eval_indices,
                y_train=y_train,
                feature_kind="output",
                c_value=output_c,
                seed=seed + 8000 * outer_fold,
                max_features=int(config["tfidf_max_features"]),
            )
            raw_output_eval = np.stack(
                [output_features(rows[int(index)]) for index in eval_indices]
            )
            layer0_score, _ = fit_probe(
                activations,
                layer_position=layer_positions[int(config["layer0_baseline_layer"])],
                train_indices=id_train,
                eval_indices=eval_indices,
                y_train=y_train,
                config=layer0_config,
                seed=seed + 9000 * outer_fold,
            )
            eval_cache[environment_role] = {
                "indices": eval_indices,
                "text_probability": text_prob,
                "output_probability": output_prob,
                "raw_output": raw_output_eval,
                "layer0_score": layer0_score,
            }

        for protocol_index, protocol in enumerate(protocols):
            selected = selected_by_protocol[protocol]
            selected_layer = int(selected["layer"])
            selected_config = dict(selected["config"])
            selected_oof = probe_oof_scores(
                activations=activations,
                rows=rows,
                train_indices=id_train,
                train_folds=train_folds,
                id_template=id_template,
                target=target,
                layer_position=layer_positions[selected_layer],
                classifier_config=selected_config,
                seed=seed + 10000 * outer_fold + 100 * protocol_index,
            )
            layer0_calibration_train = layer0_oof.reshape(-1, 1)
            selected_calibration_train = selected_oof.reshape(-1, 1)
            base_meta_train = np.column_stack(
                [logit(text_oof), logit(output_oof), raw_output_train]
            )
            full_meta_train = np.column_stack([base_meta_train, selected_oof])
            fold_records.append(
                {
                    "model_id": model_id,
                    "outer_test_fold": outer_fold,
                    "selection_protocol": protocol,
                    "selected_candidate_id": selected["candidate_id"],
                    "selected_layer": selected_layer,
                    "selected_config": selected_config,
                    "selection_score": selected["selection_score"],
                    "text_c": text_c,
                    "output_c": output_c,
                    "class_counts": dict(Counter(map(str, y_train.tolist()))),
                    "class_balance": "all rows retained; class_weight=balanced",
                }
            )
            for environment_role, cached in eval_cache.items():
                eval_indices = cached["indices"]
                selected_score, _ = fit_probe(
                    activations,
                    layer_position=layer_positions[selected_layer],
                    train_indices=id_train,
                    eval_indices=eval_indices,
                    y_train=y_train,
                    config=selected_config,
                    seed=seed + 11000 * outer_fold + protocol_index,
                )
                layer0_probability = fit_probability_model(
                    layer0_calibration_train,
                    y_train,
                    np.asarray(cached["layer0_score"]).reshape(-1, 1),
                    seed=seed + 12000 * outer_fold,
                )
                selected_probability = fit_probability_model(
                    selected_calibration_train,
                    y_train,
                    selected_score.reshape(-1, 1),
                    seed=seed + 13000 * outer_fold + protocol_index,
                )
                base_meta_eval = np.column_stack(
                    [
                        logit(cached["text_probability"]),
                        logit(cached["output_probability"]),
                        cached["raw_output"],
                    ]
                )
                full_meta_eval = np.column_stack([base_meta_eval, selected_score])
                text_output_probability = fit_probability_model(
                    base_meta_train,
                    y_train,
                    base_meta_eval,
                    seed=seed + 14000 * outer_fold,
                )
                full_probability = fit_probability_model(
                    full_meta_train,
                    y_train,
                    full_meta_eval,
                    seed=seed + 15000 * outer_fold + protocol_index,
                )
                probabilities = {
                    "tfidf_text": cached["text_probability"],
                    "output_confidence": cached["output_probability"],
                    "text_output": text_output_probability,
                    "layer0_activation": layer0_probability,
                    "selected_activation": selected_probability,
                    "text_output_activation": full_probability,
                }
                y_eval = labels(rows, eval_indices, target)
                for method in METHODS:
                    for index, y_true, probability in zip(
                        eval_indices, y_eval, probabilities[method]
                    ):
                        source = rows[int(index)]
                        predictions.append(
                            {
                                "model_id": model_id,
                                "target": target,
                                "selection_protocol": protocol,
                                "outer_test_fold": outer_fold,
                                "environment_role": environment_role,
                                "template_id": str(source["template_id"]),
                                "semantic_id": str(source["semantic_id"]),
                                "example_id": str(source["example_id"]),
                                "page_component": str(source["page_component"]),
                                "method": method,
                                "y_true": int(y_true),
                                "probability": float(probability),
                                "y_pred": int(float(probability) >= 0.5),
                            }
                        )
    return predictions, selection_records, fold_records


def build_audit(
    *,
    config_path: Path,
    base_dir: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest_path = resolve_path(base_dir, str(config["manifest"]))
    manifest_sha256 = sha256_file(manifest_path)
    if manifest_sha256 != str(config["manifest_sha256"]):
        raise ValueError("Frozen evidence-correctness manifest hash mismatch")
    all_predictions: List[Dict[str, Any]] = []
    all_selection_records: List[Dict[str, Any]] = []
    all_fold_records: List[Dict[str, Any]] = []
    extraction_summaries = {}
    for model_index, (model_id, model_spec) in enumerate(sorted(config["audit_models"].items())):
        rows, activations, layer_positions, summary = validate_model_inputs(
            base_dir=base_dir,
            model_id=str(model_id),
            model_spec=model_spec,
            expected_manifest_sha256=manifest_sha256,
        )
        model_predictions, selections, folds = evaluate_model(
            model_id=str(model_id),
            rows=rows,
            activations=activations,
            layer_positions=layer_positions,
            config=config,
            model_index=model_index,
        )
        all_predictions.extend(model_predictions)
        all_selection_records.extend(selections)
        all_fold_records.extend(folds)
        extraction_summaries[str(model_id)] = {
            "extraction_fingerprint": str(summary["extraction_fingerprint"]),
            "strict_correctness_counts": dict(summary["strict_correctness_counts"]),
            "invalid_output_rate": float(summary["invalid_output_rate"]),
        }

    metric_rows = []
    comparison_rows = []
    group_keys = sorted(
        {
            (
                str(row["model_id"]),
                str(row["selection_protocol"]),
                str(row["environment_role"]),
            )
            for row in all_predictions
        }
    )
    for model_id, protocol, environment in group_keys:
        by_method = {
            method: [
                row
                for row in all_predictions
                if str(row["model_id"]) == model_id
                and str(row["selection_protocol"]) == protocol
                and str(row["environment_role"]) == environment
                and str(row["method"]) == method
            ]
            for method in METHODS
        }
        method_metrics = {}
        for method, rows in by_method.items():
            metrics = prediction_metrics(rows)
            method_metrics[method] = metrics
            metric_rows.append(
                {
                    "model_id": model_id,
                    "selection_protocol": protocol,
                    "environment_role": environment,
                    "method": method,
                    **metrics,
                }
            )
        base = method_metrics["text_output"]
        full = method_metrics["text_output_activation"]
        comparison = {
            "model_id": model_id,
            "selection_protocol": protocol,
            "environment_role": environment,
            "base_method": "text_output",
            "full_method": "text_output_activation",
            "deltas": {
                metric: float(full[metric]) - float(base[metric])
                for metric in ("balanced_accuracy", "auroc", "auprc", "brier", "ece")
            },
        }
        if environment == "shift_test":
            comparison["page_component_bootstrap_95"] = cluster_bootstrap_delta(
                by_method["text_output"],
                by_method["text_output_activation"],
                samples=int(config["bootstrap_samples"]),
                seed=int(config["seed"]) + len(comparison_rows),
            )
        comparison_rows.append(comparison)

    fingerprint_payload = {
        "protocol": PROTOCOL,
        "config_sha256": sha256_file(config_path),
        "manifest_sha256": manifest_sha256,
        "extraction_fingerprints": {
            model_id: row["extraction_fingerprint"]
            for model_id, row in extraction_summaries.items()
        },
    }
    audit_fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    result = {
        **fingerprint_payload,
        "audit_fingerprint": audit_fingerprint,
        "config": str(config_path),
        "target": str(config["target"]),
        "selection_boundary": (
            "each outer page-component fold is untouched; activation configuration is selected "
            "from direct-template inner CV and/or formal-template rows in the other four folds"
        ),
        "base_prediction_boundary": (
            "TF-IDF and output-confidence hyperparameters use direct-template inner CV only; "
            "meta models consume direct-template OOF base scores and evaluate each outer fold once"
        ),
        "class_balance": "all examples retained with class_weight=balanced; no downsampling",
        "extraction_summaries": extraction_summaries,
        "aggregate_metrics": metric_rows,
        "incremental_comparisons": comparison_rows,
        "candidate_records": all_selection_records,
        "fold_records": all_fold_records,
    }
    return result, all_predictions


def write_report(result: Mapping[str, Any], path: Path) -> None:
    lines = [
        "# Phase 39 Evidence-Grounded FEVER Correctness Audit",
        "",
        f"Protocol: `{result['protocol']}`",
        "",
        str(result["selection_boundary"]),
        "",
        str(result["base_prediction_boundary"]),
        "",
        "All rows are retained with class-balanced training weights. The main target is strict",
        "greedy-answer correctness; invalid answer formats count as incorrect.",
        "",
        "| model | selection | environment | method | prev | BAcc | AUROC | AUPRC | Brier | ECE |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["aggregate_metrics"]:
        lines.append(
            f"| {row['model_id']} | {row['selection_protocol']} | {row['environment_role']} | "
            f"{row['method']} | {row['correctness_prevalence']:.3f} | "
            f"{row['balanced_accuracy']:.3f} | {row['auroc']:.3f} | {row['auprc']:.3f} | "
            f"{row['brier']:.3f} | {row['ece']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Shift-test activation increment",
            "",
            "| model | selection | delta BAcc | delta AUROC | delta AUPRC | 95% AUROC CI |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for row in result["incremental_comparisons"]:
        if row["environment_role"] != "shift_test":
            continue
        interval = row["page_component_bootstrap_95"]["auroc"]
        lines.append(
            f"| {row['model_id']} | {row['selection_protocol']} | "
            f"{row['deltas']['balanced_accuracy']:+.3f} | {row['deltas']['auroc']:+.3f} | "
            f"{row['deltas']['auprc']:+.3f} | [{interval[0]:+.3f}, {interval[1]:+.3f}] |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-predictions", required=True)
    parser.add_argument("--output-report", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result, predictions = build_audit(
        config_path=Path(args.config),
        base_dir=Path(args.base_dir),
    )
    write_json(result, Path(args.output_json))
    write_jsonl(predictions, Path(args.output_predictions))
    write_report(result, Path(args.output_report))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
