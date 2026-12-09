"""Nested FEVER template-by-readout factorial selection audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

from probe_hygiene.activations import sha256_file
from probe_hygiene.fever_nested_selection import (
    aggregate_metrics,
    paired_comparisons,
    prediction_metrics,
    write_json,
    write_json_atomic,
    write_jsonl,
)
from probe_hygiene.probe import labels_for, read_jsonl
from probe_hygiene.robustness_controls import build_classifier, classifier_configs
from probe_hygiene.threshold_margin_audit import decision_scores
from probe_hygiene.validated_config_audit import (
    classifier_priority,
    indices_for_template_folds,
)


def resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def protocol_fingerprint(
    *,
    config: Mapping[str, Any],
    model_spec: Mapping[str, Any],
    extraction_fingerprint: str,
) -> str:
    payload = {
        "protocol": str(config["protocol"]),
        "model_spec": dict(model_spec),
        "extraction_fingerprint": extraction_fingerprint,
        "folds": [int(item) for item in config["folds"]],
        "id_template": str(config["id_template"]),
        "shift_validation_templates": [str(item) for item in config["shift_validation_templates"]],
        "ridge_alphas": [float(item) for item in config["ridge_alphas"]],
        "logistic_cs": [float(item) for item in config["logistic_cs"]],
        "linearsvc_cs": [float(item) for item in config["linearsvc_cs"]],
        "direction_baselines": [str(item) for item in config.get("direction_baselines", [])],
        "target": str(config["target"]),
        "positive_label": str(config["positive_label"]),
        "seed": int(config["seed"]),
        "include_nested_layer0_baseline": True,
        "include_readout_constrained_baselines": True,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_template_protocol(
    rows: Sequence[Mapping[str, Any]],
    *,
    id_template: str,
    shift_validation_templates: Sequence[str],
) -> Tuple[List[str], Dict[str, Dict[str, str]]]:
    template_metadata: Dict[str, Dict[str, str]] = {}
    semantic_targets: Dict[str, str] = {}
    semantic_templates: Dict[str, set[str]] = {}
    for row in rows:
        template_id = str(row["template_id"])
        metadata = {
            "family": str(row["template_family"]),
            "role": str(row["environment_role"]),
        }
        if template_id in template_metadata and template_metadata[template_id] != metadata:
            raise ValueError(f"Inconsistent metadata for template {template_id}")
        template_metadata[template_id] = metadata
        semantic_id = str(row["semantic_id"])
        target = str(row["target_label"])
        if semantic_id in semantic_targets and semantic_targets[semantic_id] != target:
            raise ValueError(f"Inconsistent target for semantic item {semantic_id}")
        semantic_targets[semantic_id] = target
        semantic_templates.setdefault(semantic_id, set()).add(template_id)

    templates = sorted(template_metadata)
    if id_template not in template_metadata:
        raise ValueError(f"Missing ID template: {id_template}")
    if template_metadata[id_template]["role"] != "train_id":
        raise ValueError("ID template must have environment_role=train_id")
    for template_id in shift_validation_templates:
        if template_metadata.get(template_id, {}).get("role") != "shift_validation":
            raise ValueError(f"Shift-validation role mismatch for {template_id}")
    expected = set(templates)
    incomplete = [
        semantic_id for semantic_id, observed in semantic_templates.items() if observed != expected
    ]
    if incomplete:
        raise ValueError(f"Incomplete template factorial for {len(incomplete)} semantic items")
    return templates, template_metadata


def load_factorial_activations(
    *,
    model_spec: Mapping[str, Any],
    base_dir: Path,
    expected_rows: int,
    expected_manifest_sha256: str,
) -> Tuple[np.ndarray, Dict[str, int], Dict[int, int], Dict[str, Any], str]:
    activation_path = resolve_path(base_dir, str(model_spec["activations"]))
    summary_path = resolve_path(base_dir, str(model_spec["summary"]))
    state_path = activation_path.with_suffix(".state.json")
    summary = read_json(summary_path)
    state = read_json(state_path)
    if not bool(state.get("complete")) or int(state.get("completed_rows", -1)) != expected_rows:
        raise ValueError(f"Activation extraction is incomplete: {state_path}")
    if str(summary.get("storage")) != "memmap":
        raise ValueError("Factorial audit requires resumable memmap activations")
    if str(summary.get("manifest_sha256")) != expected_manifest_sha256:
        raise ValueError("Activation summary manifest hash does not match audit manifest")
    state_manifest_sha256 = str(state.get("fingerprint_payload", {}).get("manifest_sha256", ""))
    if state_manifest_sha256 != expected_manifest_sha256:
        raise ValueError("Activation state manifest hash does not match audit manifest")
    activations = np.load(activation_path, mmap_mode="r")
    if activations.ndim != 4 or activations.shape[0] != expected_rows:
        raise ValueError(f"Expected [rows,representations,layers,hidden], got {activations.shape}")
    representations = [str(item) for item in summary["representations"]]
    layers = [int(item) for item in summary["resolved_layers"]]
    requested_representations = [str(item) for item in model_spec["representations"]]
    requested_layers = [int(item) for item in model_spec["layers"]]
    if representations != requested_representations:
        raise ValueError("Activation representations do not match the frozen model spec")
    if layers != requested_layers:
        raise ValueError("Activation layers do not match the frozen model spec")
    if list(activations.shape[1:3]) != [len(representations), len(layers)]:
        raise ValueError("Activation axes do not match summary metadata")
    return (
        activations,
        {name: index for index, name in enumerate(representations)},
        {layer: index for index, layer in enumerate(layers)},
        summary,
        str(state["fingerprint"]),
    )


def validation_accuracy(model: Any, x_eval: np.ndarray, y_eval: np.ndarray) -> float:
    predictions = np.asarray(model.predict(x_eval))
    return float(np.mean(predictions == y_eval))


def fit_candidate_grid(
    *,
    activations: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    validation_indices: Mapping[str, np.ndarray],
    representation_positions: Mapping[str, int],
    layer_positions: Mapping[int, int],
    configs: Sequence[Mapping[str, Any]],
    target: str,
    seed: int,
    candidate_jobs: int = 1,
    feature_cache: Optional[Dict[Tuple[int, str, int], Dict[str, Any]]] = None,
    feature_cache_key: int = -1,
) -> List[Dict[str, Any]]:
    if int(candidate_jobs) <= 0:
        raise ValueError("candidate_jobs must be positive")
    y_train = labels_for(rows, train_indices, target)
    y_validation = {
        name: labels_for(rows, indices, target) for name, indices in validation_indices.items()
    }
    candidates: List[Dict[str, Any]] = []
    if int(candidate_jobs) == 1:
        for representation, representation_pos in representation_positions.items():
            for layer, layer_pos in layer_positions.items():
                x_train = np.asarray(
                    activations[train_indices, representation_pos, layer_pos, :],
                    dtype=np.float32,
                )
                x_validation = {
                    name: np.asarray(
                        activations[indices, representation_pos, layer_pos, :],
                        dtype=np.float32,
                    )
                    for name, indices in validation_indices.items()
                }
                for config_index, classifier_config in enumerate(configs):
                    model = build_classifier(classifier_config, seed + config_index)
                    model.fit(x_train, y_train)
                    accuracies = {
                        name: validation_accuracy(model, x_validation[name], y_validation[name])
                        for name in validation_indices
                    }
                    candidates.append(
                        {
                            "representation": representation,
                            "layer": int(layer),
                            "config": dict(classifier_config),
                            "validation_accuracy": accuracies,
                        }
                    )
        return candidates

    if feature_cache is None:
        feature_cache = {}
    tasks: List[Tuple[str, int, int, Mapping[str, Any]]] = []
    for representation, representation_pos in representation_positions.items():
        for layer, layer_pos in layer_positions.items():
            cache_key = (int(feature_cache_key), str(representation), int(layer))
            if cache_key not in feature_cache:
                x_train = np.asarray(
                    activations[train_indices, representation_pos, layer_pos, :],
                    dtype=np.float32,
                )
                scaler = StandardScaler()
                scaled_train = scaler.fit_transform(x_train)
                scaled_validation = {
                    name: scaler.transform(
                        np.asarray(
                            activations[indices, representation_pos, layer_pos, :],
                            dtype=np.float32,
                        )
                    )
                    for name, indices in validation_indices.items()
                }
                feature_cache[cache_key] = {
                    "x_train": scaled_train,
                    "x_validation": scaled_validation,
                }
            tasks.extend(
                (str(representation), int(layer), config_index, classifier_config)
                for config_index, classifier_config in enumerate(configs)
            )

    def fit_config(task: Tuple[str, int, int, Mapping[str, Any]]) -> Dict[str, Any]:
        representation, layer, config_index, classifier_config = task
        features = feature_cache[(int(feature_cache_key), representation, layer)]
        pipeline = build_classifier(classifier_config, seed + config_index)
        estimator = pipeline.steps[-1][1]
        estimator.fit(features["x_train"], y_train)
        accuracies = {
            name: validation_accuracy(
                estimator,
                features["x_validation"][name],
                y_validation[name],
            )
            for name in validation_indices
        }
        return {
            "representation": representation,
            "layer": layer,
            "config": dict(classifier_config),
            "validation_accuracy": accuracies,
        }

    with ThreadPoolExecutor(max_workers=min(int(candidate_jobs), len(tasks))) as executor:
        return list(executor.map(fit_config, tasks))


def candidate_selection_score(
    row: Mapping[str, Any],
    *,
    protocol: str,
    id_template: str,
    shift_validation_templates: Sequence[str],
) -> float:
    accuracies = row["validation_accuracy"]
    if protocol == "id_selected":
        return float(accuracies[id_template])
    if protocol == "mixed_selected":
        environments = [id_template, *shift_validation_templates]
        return min(float(accuracies[item]) for item in environments)
    raise ValueError(f"Unknown selection protocol: {protocol}")


def select_candidate(
    candidates: Sequence[Mapping[str, Any]],
    *,
    protocol: str,
    id_template: str,
    shift_validation_templates: Sequence[str],
    representation_order: Sequence[str],
) -> Mapping[str, Any]:
    if not candidates:
        raise ValueError("Candidate grid is empty")
    representation_priority = {name: index for index, name in enumerate(representation_order)}

    def key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
        score = candidate_selection_score(
            row,
            protocol=protocol,
            id_template=id_template,
            shift_validation_templates=shift_validation_templates,
        )
        family, regularization = classifier_priority(row["config"])
        deterministic = (
            -int(representation_priority[str(row["representation"])]),
            -int(family),
            float(regularization),
            int(row["layer"]),
            json.dumps(row["config"], sort_keys=True),
        )
        if protocol == "id_selected":
            return (score, *deterministic)
        accuracies = row["validation_accuracy"]
        environments = [id_template, *shift_validation_templates]
        mean_accuracy = float(np.mean([float(accuracies[item]) for item in environments]))
        return (score, mean_accuracy, float(accuracies[id_template]), *deterministic)

    return max(candidates, key=key)


def selected_summary(
    row: Mapping[str, Any],
    *,
    protocol: str,
    id_template: str,
    shift_validation_templates: Sequence[str],
) -> Dict[str, Any]:
    return {
        "selection_protocol": protocol,
        "selection_score": candidate_selection_score(
            row,
            protocol=protocol,
            id_template=id_template,
            shift_validation_templates=shift_validation_templates,
        ),
        "representation": str(row["representation"]),
        "layer": int(row["layer"]),
        "config": dict(row["config"]),
        "validation_accuracy": dict(row["validation_accuracy"]),
    }


def readout_run_id(representation: str) -> str:
    return f"nested_readout_{representation}"


def fit_selected_and_predict(
    *,
    run_id: str,
    model_id: str,
    outer_test_fold: int,
    inner_validation_fold: int,
    activations: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    templates: Sequence[str],
    template_metadata: Mapping[str, Mapping[str, str]],
    id_template: str,
    refit_folds: Sequence[int],
    selected_by_protocol: Mapping[str, Mapping[str, Any]],
    representation_positions: Mapping[str, int],
    layer_positions: Mapping[int, int],
    target: str,
    positive_label: str,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train_indices = indices_for_template_folds(
        rows,
        template_id=id_template,
        folds=refit_folds,
    )
    y_train = labels_for(rows, train_indices, target)
    train_counts = Counter(str(item) for item in y_train.tolist())
    cache: Dict[Tuple[str, int, str], Any] = {}
    predictions: List[Dict[str, Any]] = []
    metrics: List[Dict[str, Any]] = []
    for protocol, selected in selected_by_protocol.items():
        representation = str(selected["representation"])
        layer = int(selected["layer"])
        config = dict(selected["config"])
        cache_key = (representation, layer, json.dumps(config, sort_keys=True))
        if cache_key not in cache:
            x_train = np.asarray(
                activations[
                    train_indices,
                    representation_positions[representation],
                    layer_positions[layer],
                    :,
                ],
                dtype=np.float32,
            )
            model = build_classifier(config, seed + outer_test_fold)
            model.fit(x_train, y_train)
            cache[cache_key] = model
        model = cache[cache_key]
        for template_id in templates:
            eval_indices = indices_for_template_folds(
                rows,
                template_id=template_id,
                folds=[outer_test_fold],
            )
            x_eval = np.asarray(
                activations[
                    eval_indices,
                    representation_positions[representation],
                    layer_positions[layer],
                    :,
                ],
                dtype=np.float32,
            )
            y_true = labels_for(rows, eval_indices, target)
            y_pred = np.asarray(model.predict(x_eval))
            scores = decision_scores(model, x_eval, positive_label)
            metric = prediction_metrics(
                y_true=y_true,
                y_pred=y_pred,
                scores=scores,
                train_counts=train_counts,
                positive_label=positive_label,
            )
            metrics.append(
                {
                    "model_id": model_id,
                    "run_id": run_id,
                    "selection_protocol": protocol,
                    "outer_test_fold": int(outer_test_fold),
                    "inner_validation_fold": int(inner_validation_fold),
                    "eval_template": template_id,
                    "template_family": template_metadata[template_id]["family"],
                    "environment_role": template_metadata[template_id]["role"],
                    "representation": representation,
                    "layer": layer,
                    "config": config,
                    **metric,
                }
            )
            for index, truth, prediction, score in zip(
                eval_indices,
                y_true,
                y_pred,
                scores,
            ):
                metadata = rows[int(index)]
                predictions.append(
                    {
                        "model_id": model_id,
                        "run_id": run_id,
                        "selection_protocol": protocol,
                        "outer_test_fold": int(outer_test_fold),
                        "inner_validation_fold": int(inner_validation_fold),
                        "eval_template": template_id,
                        "template_family": template_metadata[template_id]["family"],
                        "environment_role": template_metadata[template_id]["role"],
                        "representation": representation,
                        "layer": layer,
                        "config": config,
                        "row_index": int(index),
                        "semantic_id": str(metadata["semantic_id"]),
                        "example_id": str(metadata["example_id"]),
                        "y_true": str(truth),
                        "y_pred": str(prediction),
                        "score": float(score),
                        "correct": bool(str(truth) == str(prediction)),
                    }
                )
    return predictions, metrics


def build_model_factorial_audit(
    *,
    model_spec: Mapping[str, Any],
    config: Mapping[str, Any],
    base_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    templates: Sequence[str],
    template_metadata: Mapping[str, Mapping[str, str]],
    classifier_grid: Sequence[Mapping[str, Any]],
    checkpoint_dir: Optional[Path],
    manifest_sha256: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    model_id = str(model_spec["model_id"])
    activations, representation_positions, layer_positions, summary, extraction_fingerprint = (
        load_factorial_activations(
            model_spec=model_spec,
            base_dir=base_dir,
            expected_rows=len(rows),
            expected_manifest_sha256=manifest_sha256,
        )
    )
    fingerprint = protocol_fingerprint(
        config=config,
        model_spec=model_spec,
        extraction_fingerprint=extraction_fingerprint,
    )
    folds = [int(item) for item in config["folds"]]
    id_template = str(config["id_template"])
    shift_templates = [str(item) for item in config["shift_validation_templates"]]
    target = str(config["target"])
    positive_label = str(config["positive_label"])
    seed = int(config["seed"])
    candidate_jobs = int(os.environ.get("PHASE38_FACTORIAL_CANDIDATE_JOBS", "1"))
    selections: List[Dict[str, Any]] = []
    candidate_summaries: List[Dict[str, Any]] = []
    fold_metrics: List[Dict[str, Any]] = []
    all_predictions: List[Dict[str, Any]] = []
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for outer_index, test_fold in enumerate(folds):
        checkpoint_path = (
            checkpoint_dir / f"{model_id}_outer_fold_{test_fold}.json"
            if checkpoint_dir is not None
            else None
        )
        if checkpoint_path is not None and checkpoint_path.exists():
            checkpoint = read_json(checkpoint_path)
            if str(checkpoint.get("fingerprint")) != fingerprint:
                raise ValueError(f"Checkpoint fingerprint mismatch: {checkpoint_path}")
            selections.extend(checkpoint["selections"])
            candidate_summaries.append(checkpoint["candidate_summary"])
            fold_metrics.extend(checkpoint["fold_metrics"])
            all_predictions.extend(checkpoint["predictions"])
            print(
                f"[phase38-factorial] {model_id} fold {test_fold}: resumed",
                file=sys.stderr,
                flush=True,
            )
            continue

        validation_fold = folds[(outer_index - 1) % len(folds)]
        train_folds = [fold for fold in folds if fold not in {int(test_fold), int(validation_fold)}]
        refit_folds = [fold for fold in folds if fold != int(test_fold)]
        train_indices = indices_for_template_folds(
            rows,
            template_id=id_template,
            folds=train_folds,
        )
        validation_indices = {
            template_id: indices_for_template_folds(
                rows,
                template_id=template_id,
                folds=[validation_fold],
            )
            for template_id in [id_template, *shift_templates]
        }
        print(
            f"[phase38-factorial] {model_id} fold {test_fold}: fitting grid",
            file=sys.stderr,
            flush=True,
        )
        candidates = fit_candidate_grid(
            activations=activations,
            rows=rows,
            train_indices=train_indices,
            validation_indices=validation_indices,
            representation_positions=representation_positions,
            layer_positions=layer_positions,
            configs=classifier_grid,
            target=target,
            seed=seed + test_fold,
            candidate_jobs=candidate_jobs,
            feature_cache_key=int(test_fold),
        )
        selected_by_protocol = {
            protocol: select_candidate(
                candidates,
                protocol=protocol,
                id_template=id_template,
                shift_validation_templates=shift_templates,
                representation_order=list(representation_positions),
            )
            for protocol in ["id_selected", "mixed_selected"]
        }
        layer0_candidates = [row for row in candidates if int(row["layer"]) == 0]
        layer0_selected_by_protocol = (
            {
                protocol: select_candidate(
                    layer0_candidates,
                    protocol=protocol,
                    id_template=id_template,
                    shift_validation_templates=shift_templates,
                    representation_order=list(representation_positions),
                )
                for protocol in ["id_selected", "mixed_selected"]
            }
            if layer0_candidates
            else {}
        )
        readout_selected_by_protocol = {
            representation: {
                protocol: select_candidate(
                    [row for row in candidates if str(row["representation"]) == representation],
                    protocol=protocol,
                    id_template=id_template,
                    shift_validation_templates=shift_templates,
                    representation_order=[representation],
                )
                for protocol in ["id_selected", "mixed_selected"]
            }
            for representation in representation_positions
        }
        fold_selections = [
            {
                "model_id": model_id,
                "run_id": "nested_factorial",
                "outer_test_fold": int(test_fold),
                "inner_validation_fold": int(validation_fold),
                "inner_train_folds": train_folds,
                "refit_folds": refit_folds,
                **selected_summary(
                    selected,
                    protocol=protocol,
                    id_template=id_template,
                    shift_validation_templates=shift_templates,
                ),
            }
            for protocol, selected in selected_by_protocol.items()
        ]
        fold_predictions, fold_metric_rows = fit_selected_and_predict(
            run_id="nested_factorial",
            model_id=model_id,
            outer_test_fold=test_fold,
            inner_validation_fold=validation_fold,
            activations=activations,
            rows=rows,
            templates=templates,
            template_metadata=template_metadata,
            id_template=id_template,
            refit_folds=refit_folds,
            selected_by_protocol=selected_by_protocol,
            representation_positions=representation_positions,
            layer_positions=layer_positions,
            target=target,
            positive_label=positive_label,
            seed=seed,
        )
        if layer0_selected_by_protocol:
            layer0_selections = [
                {
                    "model_id": model_id,
                    "run_id": "nested_layer0",
                    "outer_test_fold": int(test_fold),
                    "inner_validation_fold": int(validation_fold),
                    "inner_train_folds": train_folds,
                    "refit_folds": refit_folds,
                    **selected_summary(
                        selected,
                        protocol=protocol,
                        id_template=id_template,
                        shift_validation_templates=shift_templates,
                    ),
                }
                for protocol, selected in layer0_selected_by_protocol.items()
            ]
            layer0_predictions, layer0_metric_rows = fit_selected_and_predict(
                run_id="nested_layer0",
                model_id=model_id,
                outer_test_fold=test_fold,
                inner_validation_fold=validation_fold,
                activations=activations,
                rows=rows,
                templates=templates,
                template_metadata=template_metadata,
                id_template=id_template,
                refit_folds=refit_folds,
                selected_by_protocol=layer0_selected_by_protocol,
                representation_positions=representation_positions,
                layer_positions=layer_positions,
                target=target,
                positive_label=positive_label,
                seed=seed,
            )
            fold_selections.extend(layer0_selections)
            fold_predictions.extend(layer0_predictions)
            fold_metric_rows.extend(layer0_metric_rows)
        for representation, constrained_selected in readout_selected_by_protocol.items():
            run_id = readout_run_id(representation)
            constrained_selections = [
                {
                    "model_id": model_id,
                    "run_id": run_id,
                    "outer_test_fold": int(test_fold),
                    "inner_validation_fold": int(validation_fold),
                    "inner_train_folds": train_folds,
                    "refit_folds": refit_folds,
                    **selected_summary(
                        selected,
                        protocol=protocol,
                        id_template=id_template,
                        shift_validation_templates=shift_templates,
                    ),
                }
                for protocol, selected in constrained_selected.items()
            ]
            constrained_predictions, constrained_metric_rows = fit_selected_and_predict(
                run_id=run_id,
                model_id=model_id,
                outer_test_fold=test_fold,
                inner_validation_fold=validation_fold,
                activations=activations,
                rows=rows,
                templates=templates,
                template_metadata=template_metadata,
                id_template=id_template,
                refit_folds=refit_folds,
                selected_by_protocol=constrained_selected,
                representation_positions=representation_positions,
                layer_positions=layer_positions,
                target=target,
                positive_label=positive_label,
                seed=seed,
            )
            fold_selections.extend(constrained_selections)
            fold_predictions.extend(constrained_predictions)
            fold_metric_rows.extend(constrained_metric_rows)
        candidate_summary = {
            "outer_test_fold": int(test_fold),
            "inner_validation_fold": int(validation_fold),
            "inner_train_folds": train_folds,
            "candidate_count": len(candidates),
            "candidates": candidates,
        }
        if checkpoint_path is not None:
            write_json_atomic(
                {
                    "fingerprint": fingerprint,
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
            f"[phase38-factorial] {model_id} fold {test_fold}: checkpoint complete",
            file=sys.stderr,
            flush=True,
        )

    return (
        {
            "model_id": model_id,
            "activation_summary": summary,
            "selections": selections,
            "candidate_summaries": candidate_summaries,
            "fold_metrics": fold_metrics,
        },
        all_predictions,
    )


def selection_frequencies(models: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    counts: Counter = Counter()
    for model in models:
        for row in model["selections"]:
            key = (
                str(row["model_id"]),
                str(row.get("run_id", "nested_factorial")),
                str(row["selection_protocol"]),
                str(row["representation"]),
                int(row["layer"]),
                json.dumps(row["config"], sort_keys=True),
            )
            counts[key] += 1
    return [
        {
            "model_id": key[0],
            "run_id": key[1],
            "selection_protocol": key[2],
            "representation": key[3],
            "layer": key[4],
            "config": json.loads(key[5]),
            "fold_count": int(count),
        }
        for key, count in sorted(counts.items())
    ]


def build_factorial_audit(
    *,
    config_path: Path,
    base_dir: Path,
    checkpoint_dir: Optional[Path],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    config = read_json(config_path)
    manifest_path = resolve_path(base_dir, str(config["template_manifest"]))
    manifest_sha256 = sha256_file(manifest_path)
    rows = read_jsonl(manifest_path)
    id_template = str(config["id_template"])
    shift_templates = [str(item) for item in config["shift_validation_templates"]]
    templates, template_metadata = validate_template_protocol(
        rows,
        id_template=id_template,
        shift_validation_templates=shift_templates,
    )
    grid = classifier_configs(
        ridge_alphas=[float(item) for item in config["ridge_alphas"]],
        logistic_cs=[float(item) for item in config["logistic_cs"]],
        linearsvc_cs=[float(item) for item in config["linearsvc_cs"]],
    )
    grid.extend(
        {"classifier": str(classifier)} for classifier in config.get("direction_baselines", [])
    )
    if not grid:
        raise ValueError("Factorial classifier grid is empty")
    models: List[Dict[str, Any]] = []
    predictions: List[Dict[str, Any]] = []
    for model_spec in config["models"]:
        model_result, model_predictions = build_model_factorial_audit(
            model_spec=model_spec,
            config=config,
            base_dir=base_dir,
            rows=rows,
            templates=templates,
            template_metadata=template_metadata,
            classifier_grid=grid,
            checkpoint_dir=checkpoint_dir,
            manifest_sha256=manifest_sha256,
        )
        models.append(model_result)
        predictions.extend(model_predictions)
    bootstrap_samples = int(config["bootstrap_samples"])
    result = {
        "protocol": str(config["protocol"]),
        "config": str(config_path),
        "template_manifest": str(config["template_manifest"]),
        "template_manifest_sha256": manifest_sha256,
        "target_scope": "binary FEVER claim-label prediction without evidence input",
        "templates": template_metadata,
        "id_template": id_template,
        "shift_validation_templates": shift_templates,
        "test_only_templates": [
            item for item in templates if item not in {id_template, *shift_templates}
        ],
        "folds": [int(item) for item in config["folds"]],
        "classifier_grid": grid,
        "selection_definition": {
            "id_selected": "maximize ID inner-validation accuracy",
            "mixed_selected": (
                "maximize worst accuracy across ID and the three frozen shift-validation templates"
            ),
            "training_environment": id_template,
            "pooling_in_candidate_grid": True,
            "test_only_metrics_used_for_selection": False,
            "threshold_in_candidate_grid": False,
            "nested_refit": "four outer-development folds after selection",
        },
        "bootstrap_samples": bootstrap_samples,
        "runtime_candidate_jobs": int(os.environ.get("PHASE38_FACTORIAL_CANDIDATE_JOBS", "1")),
        "models": models,
        "aggregate_metrics": aggregate_metrics(
            predictions,
            positive_label=str(config["positive_label"]),
        ),
        "paired_comparisons": paired_comparisons(
            predictions,
            templates=templates,
            bootstrap_samples=bootstrap_samples,
            seed=int(config["seed"]) + 10_000,
            run_ids=["nested_factorial"],
        ),
        "layer0_paired_comparisons": paired_comparisons(
            predictions,
            templates=templates,
            bootstrap_samples=bootstrap_samples,
            seed=int(config["seed"]) + 20_000,
            run_ids=["nested_layer0"],
        ),
        "readout_paired_comparisons": paired_comparisons(
            predictions,
            templates=templates,
            bootstrap_samples=bootstrap_samples,
            seed=int(config["seed"]) + 30_000,
            run_ids=[readout_run_id(item) for item in config["models"][0]["representations"]],
        ),
        "nested_selection_frequencies": selection_frequencies(models),
    }
    return result, predictions


def fmt(value: float) -> str:
    return f"{float(value):.3f}"


def write_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 38 FEVER Template x Readout Factorial",
        "",
        "The target is binary FEVER claim-label prediction without evidence input. Every",
        "outer test fold is untouched during layer, classifier, regularization, and readout",
        "selection.",
        "",
        "## Nested Selection Frequencies",
        "",
        "| model | run | protocol | readout | layer | config | folds |",
        "| --- | --- | --- | --- | ---: | --- | ---: |",
    ]
    for row in result["nested_selection_frequencies"]:
        lines.append(
            f"| {row['model_id']} | {row['run_id']} | {row['selection_protocol']} | "
            f"{row['representation']} | {row['layer']} | "
            f"`{json.dumps(row['config'], sort_keys=True)}` | {row['fold_count']} |"
        )
    lines.extend(
        [
            "",
            "## Paired ID-only versus Shift-aware Results",
            "",
            "| model | template | family | ID acc | mixed acc | delta | paired 95% | Holm p |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    template_metadata = result["templates"]
    for row in result["paired_comparisons"]:
        low, high = row["mixed_minus_id_paired_bootstrap_95"]
        lines.append(
            f"| {row['model_id']} | {row['eval_template']} | "
            f"{template_metadata[row['eval_template']]['family']} | "
            f"{fmt(row['id_accuracy'])} | {fmt(row['mixed_accuracy'])} | "
            f"{fmt(row['mixed_minus_id'])} | [{fmt(low)}, {fmt(high)}] | "
            f"{fmt(row['paired_exact_sign_p_holm'])} |"
        )
    if result["layer0_paired_comparisons"]:
        lines.extend(
            [
                "",
                "## Layer-0 Input-Representation Baseline",
                "",
                "This baseline repeats nested readout/classifier selection while restricting",
                "the layer to 0. It therefore tests whether an input/early representation is",
                "already sufficient without using outer-test data.",
                "",
                "| model | template | ID acc | mixed acc | delta | paired 95% | Holm p |",
                "| --- | --- | ---: | ---: | ---: | --- | ---: |",
            ]
        )
        for row in result["layer0_paired_comparisons"]:
            low, high = row["mixed_minus_id_paired_bootstrap_95"]
            lines.append(
                f"| {row['model_id']} | {row['eval_template']} | "
                f"{fmt(row['id_accuracy'])} | {fmt(row['mixed_accuracy'])} | "
                f"{fmt(row['mixed_minus_id'])} | [{fmt(low)}, {fmt(high)}] | "
                f"{fmt(row['paired_exact_sign_p_holm'])} |"
            )
    if result["readout_paired_comparisons"]:
        lines.extend(
            [
                "",
                "## Readout-Constrained Nested Results",
                "",
                "Each run fixes one readout before nested layer/classifier/regularization",
                "selection. This distinguishes readout sensitivity from jointly selected",
                "factorial performance.",
                "",
                (
                    "| model | readout run | template | ID acc | mixed acc | delta | "
                    "paired 95% | Holm p |"
                ),
                "| --- | --- | --- | ---: | ---: | ---: | --- | ---: |",
            ]
        )
        for row in result["readout_paired_comparisons"]:
            low, high = row["mixed_minus_id_paired_bootstrap_95"]
            lines.append(
                f"| {row['model_id']} | {row['run_id']} | {row['eval_template']} | "
                f"{fmt(row['id_accuracy'])} | {fmt(row['mixed_accuracy'])} | "
                f"{fmt(row['mixed_minus_id'])} | [{fmt(low)}, {fmt(high)}] | "
                f"{fmt(row['paired_exact_sign_p_holm'])} |"
            )
    lines.extend(
        [
            "",
            "Protocol boundary:",
            "",
            f"- ID environment: `{result['id_template']}`.",
            "- Shift-validation environments: "
            + ", ".join(f"`{item}`" for item in result["shift_validation_templates"])
            + ".",
            "- All other templates are test-only and cannot break selection ties.",
            "- Mixed selection maximizes the worst validation accuracy across the four",
            "  development environments; training data remain ID-only.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--predictions-jsonl", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result, predictions = build_factorial_audit(
        config_path=Path(args.config),
        base_dir=Path(args.base_dir),
        checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None,
    )
    write_json(result, Path(args.output_json))
    write_jsonl(predictions, Path(args.predictions_jsonl))
    write_report(result, Path(args.report_md))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
