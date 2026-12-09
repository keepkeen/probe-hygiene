"""Export and aggregate fixed-tolerance probe-set predictions for discovery."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

from probe_hygiene.fever_factorial_audit import (
    load_factorial_activations,
    resolve_path,
    validate_template_protocol,
)
from probe_hygiene.fever_selection_transport import read_json, sha256_file, write_json
from probe_hygiene.probe import labels_for, read_jsonl
from probe_hygiene.robustness_controls import build_classifier, classifier_configs
from probe_hygiene.threshold_margin_audit import decision_scores
from probe_hygiene.validated_config_audit import indices_for_template_folds

PROTOCOL = "phase43_fever_probe_stability_discovery_v2"
SCHEMA_VERSION = 1


def _identity(candidate: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "representation": str(candidate["representation"]),
        "layer": int(candidate["layer"]),
        "config": dict(candidate["config"]),
    }


def _key(candidate: Mapping[str, Any]) -> str:
    return json.dumps(_identity(candidate), sort_keys=True, separators=(",", ":"))


def _candidate_id(candidate: Mapping[str, Any]) -> str:
    return hashlib.sha256(_key(candidate).encode("utf-8")).hexdigest()[:16]


def _jsonl_gzip_rows(path: Path) -> Iterable[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _write_jsonl_gzip(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
            count += 1
    return count


def _multiplicity_event(
    result: Mapping[str, Any],
    *,
    model_id: str,
    outer_fold: int,
    epsilon: float,
    id_environment: str,
) -> Mapping[str, Any]:
    matches = [
        row
        for row in result["events"]
        if str(row["model_id"]) == model_id
        and int(row["outer_test_fold"]) == outer_fold
        and str(row["scope"]) == "all_candidates"
        and int(row["identification_shift_count"]) == 0
        and float(row["epsilon"]) == epsilon
        and list(row["identification_environments"]) == [id_environment]
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one multiplicity event for {model_id}/fold-{outer_fold}, got {len(matches)}"
        )
    return matches[0]


def _inner_seed(base_seed: int, outer_fold: int, config_index: int) -> int:
    return int(base_seed) + int(outer_fold) + int(config_index)


def _validate_multiplicity_source(
    *,
    multiplicity: Mapping[str, Any],
    factorial_result: Mapping[str, Any],
    factorial_result_path: Path,
    expected_models: Sequence[str],
    expected_folds: Sequence[int],
) -> None:
    if multiplicity.get("protocol") != "phase43_fever_probe_multiplicity_discovery_v1":
        raise ValueError("Unexpected multiplicity source protocol")
    if multiplicity.get("discovery_gate", {}).get("status") != "pass":
        raise ValueError("Multiplicity discovery gate did not pass")
    source_hash = str(multiplicity.get("provenance", {}).get("source_factorial_sha256", ""))
    if source_hash != sha256_file(factorial_result_path):
        raise ValueError("Multiplicity source factorial hash is stale")
    if str(factorial_result.get("protocol")) != "phase38_fever_factorial_nested_v1":
        raise ValueError("Unexpected factorial result protocol")
    coverage = multiplicity.get("coverage", {})
    if sorted(str(value) for value in coverage.get("models", [])) != sorted(expected_models):
        raise ValueError("Multiplicity model coverage mismatch")
    if int(coverage.get("landscape_count", -1)) != len(expected_models) * len(expected_folds):
        raise ValueError("Multiplicity model-fold coverage mismatch")


def _factorial_model(result: Mapping[str, Any], model_id: str) -> Mapping[str, Any]:
    matches = [row for row in result["models"] if str(row["model_id"]) == model_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one factorial model {model_id!r}, got {len(matches)}")
    return matches[0]


def _candidate_summary(model: Mapping[str, Any], outer_fold: int) -> Mapping[str, Any]:
    matches = [
        row for row in model["candidate_summaries"] if int(row["outer_test_fold"]) == outer_fold
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one candidate summary for fold {outer_fold}, got {len(matches)}"
        )
    return matches[0]


def _winner_key(model: Mapping[str, Any], outer_fold: int) -> str:
    matches = [
        row
        for row in model["selections"]
        if int(row["outer_test_fold"]) == outer_fold
        and str(row.get("run_id")) == "nested_factorial"
        and str(row["selection_protocol"]) == "id_selected"
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one ID winner for fold {outer_fold}, got {len(matches)}")
    return _key(matches[0])


def _config_index(grid: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> int:
    matches = [index for index, row in enumerate(grid) if dict(row) == dict(config)]
    if len(matches) != 1:
        raise ValueError(f"Candidate config is not unique in frozen grid: {config}")
    return matches[0]


def _page_components(path: Path) -> Dict[str, str]:
    components: Dict[str, str] = {}
    for row in read_jsonl(path):
        semantic_id = str(row["semantic_id"])
        component = str(row["page_component"])
        if semantic_id in components and components[semantic_id] != component:
            raise ValueError(f"Inconsistent page component for {semantic_id}")
        components[semantic_id] = component
    return components


def _fit_group(
    *,
    activations: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    eval_indices: Mapping[str, np.ndarray],
    representation_positions: Mapping[str, int],
    layer_positions: Mapping[int, int],
    target: str,
    positive_label: str,
    seeds: Mapping[str, int],
) -> Iterable[Tuple[Mapping[str, Any], str, np.ndarray, np.ndarray, np.ndarray]]:
    grouped: Dict[Tuple[str, int], List[Mapping[str, Any]]] = {}
    for candidate in candidates:
        grouped.setdefault((str(candidate["representation"]), int(candidate["layer"])), []).append(
            candidate
        )
    y_train = labels_for(rows, train_indices, target)
    for (representation, layer), group in grouped.items():
        scaler = StandardScaler()
        x_train = scaler.fit_transform(
            np.asarray(
                activations[
                    train_indices,
                    representation_positions[representation],
                    layer_positions[layer],
                    :,
                ],
                dtype=np.float32,
            )
        )
        scaled_eval = {
            environment: scaler.transform(
                np.asarray(
                    activations[
                        indices,
                        representation_positions[representation],
                        layer_positions[layer],
                        :,
                    ],
                    dtype=np.float32,
                )
            )
            for environment, indices in eval_indices.items()
        }
        for candidate in group:
            pipeline = build_classifier(candidate["config"], int(seeds[_candidate_id(candidate)]))
            estimator = pipeline.steps[-1][1]
            estimator.fit(x_train, y_train)
            for environment, x_eval in scaled_eval.items():
                indices = eval_indices[environment]
                y_true = labels_for(rows, indices, target)
                y_pred = np.asarray(estimator.predict(x_eval))
                scores = decision_scores(estimator, x_eval, positive_label)
                yield candidate, environment, y_true, y_pred, scores


def export_fold(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    base_dir: Path,
    model_id: str,
    outer_fold: int,
    output_path: Path,
    summary_path: Path,
) -> Dict[str, Any]:
    factorial_config_path = resolve_path(base_dir, str(config["factorial_config"]))
    factorial_result_path = resolve_path(base_dir, str(config["source_factorial"]))
    multiplicity_path = resolve_path(base_dir, str(config["source_multiplicity"]))
    factorial_config = read_json(factorial_config_path)
    factorial_result = read_json(factorial_result_path)
    multiplicity = read_json(multiplicity_path)
    expected_models = [str(value) for value in config["models"]]
    expected_folds = [int(value) for value in config["outer_folds"]]
    if model_id not in expected_models or outer_fold not in expected_folds:
        raise ValueError(f"Unexpected export cell {model_id}/fold-{outer_fold}")
    _validate_multiplicity_source(
        multiplicity=multiplicity,
        factorial_result=factorial_result,
        factorial_result_path=factorial_result_path,
        expected_models=expected_models,
        expected_folds=expected_folds,
    )

    manifest_path = resolve_path(base_dir, str(factorial_config["template_manifest"]))
    rows = read_jsonl(manifest_path)
    manifest_sha = sha256_file(manifest_path)
    templates, template_metadata = validate_template_protocol(
        rows,
        id_template=str(factorial_config["id_template"]),
        shift_validation_templates=[
            str(value) for value in factorial_config["shift_validation_templates"]
        ],
    )
    model_specs = [row for row in factorial_config["models"] if str(row["model_id"]) == model_id]
    if len(model_specs) != 1:
        raise ValueError(f"Expected one factorial model spec for {model_id!r}")
    model_spec = model_specs[0]
    activations, representation_positions, layer_positions, activation_summary, fingerprint = (
        load_factorial_activations(
            model_spec=model_spec,
            base_dir=base_dir,
            expected_rows=len(rows),
            expected_manifest_sha256=manifest_sha,
        )
    )
    factorial_model = _factorial_model(factorial_result, model_id)
    candidate_summary = _candidate_summary(factorial_model, outer_fold)
    source_candidates = {_key(row): row for row in candidate_summary["candidates"]}
    event = _multiplicity_event(
        multiplicity,
        model_id=model_id,
        outer_fold=outer_fold,
        epsilon=float(config["epsilon"]),
        id_environment=str(config["id_environment"]),
    )
    candidate_keys = [str(value) for value in event["admissible_candidate_keys"]]
    missing = sorted(set(candidate_keys) - set(source_candidates))
    if missing:
        raise ValueError(f"Multiplicity candidates are absent from source grid: {missing[:3]}")
    candidates = [source_candidates[key] for key in candidate_keys]
    winner_key = _winner_key(factorial_model, outer_fold)
    if winner_key not in candidate_keys:
        raise ValueError("ID winner is not in the fixed-tolerance admissible set")

    grid = classifier_configs(
        ridge_alphas=[float(value) for value in factorial_config["ridge_alphas"]],
        logistic_cs=[float(value) for value in factorial_config["logistic_cs"]],
        linearsvc_cs=[float(value) for value in factorial_config["linearsvc_cs"]],
    )
    seed = int(factorial_config["seed"])
    inner_seeds = {
        _candidate_id(candidate): _inner_seed(
            seed, outer_fold, _config_index(grid, candidate["config"])
        )
        for candidate in candidates
    }
    outer_seeds = {_candidate_id(candidate): seed + int(outer_fold) for candidate in candidates}
    id_template = str(factorial_config["id_template"])
    target = str(factorial_config["target"])
    positive_label = str(factorial_config["positive_label"])
    train_folds = [int(value) for value in candidate_summary["inner_train_folds"]]
    validation_fold = int(candidate_summary["inner_validation_fold"])
    refit_folds = [
        fold for fold in [int(value) for value in factorial_config["folds"]] if fold != outer_fold
    ]
    inner_train = indices_for_template_folds(rows, template_id=id_template, folds=train_folds)
    refit_train = indices_for_template_folds(rows, template_id=id_template, folds=refit_folds)
    inner_eval = {
        template: indices_for_template_folds(rows, template_id=template, folds=[validation_fold])
        for template in templates
    }
    outer_eval = {
        template: indices_for_template_folds(rows, template_id=template, folds=[outer_fold])
        for template in templates
    }
    component_path = resolve_path(base_dir, str(config["page_component_manifest"]))
    components = _page_components(component_path)
    replay_differences: List[Dict[str, Any]] = []

    def rows_to_write() -> Iterable[Dict[str, Any]]:
        for split, train_indices, eval_indices, seeds in [
            ("inner_validation", inner_train, inner_eval, inner_seeds),
            ("outer_test", refit_train, outer_eval, outer_seeds),
        ]:
            for candidate, environment, y_true, y_pred, scores in _fit_group(
                activations=activations,
                rows=rows,
                candidates=candidates,
                train_indices=train_indices,
                eval_indices=eval_indices,
                representation_positions=representation_positions,
                layer_positions=layer_positions,
                target=target,
                positive_label=positive_label,
                seeds=seeds,
            ):
                indices = eval_indices[environment]
                if split == "inner_validation" and environment in candidate["validation_accuracy"]:
                    observed_correct = int(np.sum(y_true == y_pred))
                    observed = observed_correct / int(len(y_true))
                    expected = float(candidate["validation_accuracy"][environment])
                    expected_correct_float = expected * int(len(y_true))
                    expected_correct = int(round(expected_correct_float))
                    if abs(expected_correct_float - expected_correct) > 1e-6:
                        raise ValueError(
                            "Stored validation accuracy does not map to an integer count: "
                            f"candidate={_candidate_id(candidate)} environment={environment}"
                        )
                    replay_differences.append(
                        {
                            "candidate_id": _candidate_id(candidate),
                            "candidate": _identity(candidate),
                            "environment": environment,
                            "observed_accuracy": observed,
                            "expected_accuracy": expected,
                            "absolute_difference": abs(observed - expected),
                            "evaluation_count": int(len(y_true)),
                            "observed_correct_count": observed_correct,
                            "expected_correct_count": expected_correct,
                            "hard_disagreement_count": abs(
                                observed_correct - expected_correct
                            ),
                        }
                    )
                identity = _identity(candidate)
                candidate_id = _candidate_id(candidate)
                for index, truth, prediction, score in zip(indices, y_true, y_pred, scores):
                    metadata = rows[int(index)]
                    semantic_id = str(metadata["semantic_id"])
                    if semantic_id not in components:
                        raise ValueError(f"Missing page component for {semantic_id}")
                    yield {
                        "protocol": PROTOCOL,
                        "model_id": model_id,
                        "outer_test_fold": int(outer_fold),
                        "inner_validation_fold": validation_fold,
                        "split": split,
                        "environment": environment,
                        "environment_role": str(template_metadata[environment]["role"]),
                        "semantic_id": semantic_id,
                        "page_component": components[semantic_id],
                        "candidate_id": candidate_id,
                        "candidate": identity,
                        "is_id_winner": _key(candidate) == winner_key,
                        "y_true": str(truth),
                        "y_pred": str(prediction),
                        "raw_score": float(score),
                        "correct": bool(str(truth) == str(prediction)),
                    }

    row_count = _write_jsonl_gzip(output_path, rows_to_write())
    worst_replay = max(
        replay_differences,
        key=lambda row: float(row["absolute_difference"]),
        default=None,
    )
    max_replay_difference = (
        float(worst_replay["absolute_difference"]) if worst_replay is not None else 0.0
    )
    max_replay_disagreement_count = max(
        (
            int(row["hard_disagreement_count"])
            for row in replay_differences
        ),
        default=0,
    )
    replay_nonzero_cells = sum(
        int(row["hard_disagreement_count"]) > 0 for row in replay_differences
    )
    replay_count_tolerance = int(
        config["validation_replay_max_hard_disagreements_per_candidate_environment"]
    )
    if max_replay_disagreement_count > replay_count_tolerance:
        output_path.unlink(missing_ok=True)
        raise ValueError(
            "Validation replay hard-disagreement count "
            f"{max_replay_disagreement_count} exceeds {replay_count_tolerance}; "
            f"worst={json.dumps(worst_replay, sort_keys=True)}"
        )
    summary = {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "status": "conditional fixed-tolerance pointwise discovery export",
        "model_id": model_id,
        "outer_test_fold": outer_fold,
        "epsilon": float(config["epsilon"]),
        "candidate_count": len(candidates),
        "candidate_ids": [_candidate_id(candidate) for candidate in candidates],
        "row_count": row_count,
        "prediction_output": str(output_path),
        "prediction_sha256": sha256_file(output_path),
        "validation_replay_max_abs_difference": max_replay_difference,
        "validation_replay_worst_case": worst_replay,
        "validation_replay_candidate_environment_count": len(replay_differences),
        "validation_replay_nonzero_candidate_environment_count": replay_nonzero_cells,
        "validation_replay_max_hard_disagreement_count": max_replay_disagreement_count,
        "validation_replay_max_hard_disagreements_per_candidate_environment": (
            replay_count_tolerance
        ),
        "activation_fingerprint": fingerprint,
        "activation_summary": activation_summary,
        "provenance": {
            "config": str(config_path),
            "config_sha256": sha256_file(config_path),
            "factorial_config_sha256": sha256_file(factorial_config_path),
            "factorial_result_sha256": sha256_file(factorial_result_path),
            "multiplicity_result_sha256": sha256_file(multiplicity_path),
            "manifest_sha256": manifest_sha,
            "page_component_manifest_sha256": sha256_file(component_path),
        },
        "claim_boundary": config["claim_boundary"],
    }
    write_json(summary, summary_path)
    return summary


def _pointwise_rows(path: Path) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, int, str, str, str], List[Mapping[str, Any]]] = {}
    for row in _jsonl_gzip_rows(path):
        key = (
            str(row["model_id"]),
            int(row["outer_test_fold"]),
            str(row["split"]),
            str(row["environment"]),
            str(row["semantic_id"]),
        )
        grouped.setdefault(key, []).append(row)
    output = []
    for key, rows in grouped.items():
        truths = {str(row["y_true"]) for row in rows}
        if len(truths) != 1:
            raise ValueError(f"Inconsistent labels for pointwise group {key}")
        candidate_ids = [str(row["candidate_id"]) for row in rows]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError(f"Duplicate candidate prediction for pointwise group {key}")
        winners = [row for row in rows if bool(row["is_id_winner"])]
        if len(winners) != 1:
            raise ValueError(f"Expected one ID winner prediction for pointwise group {key}")
        predictions = {str(row["y_pred"]) for row in rows}
        truth = next(iter(truths))
        winner_prediction = str(winners[0]["y_pred"])
        output.append(
            {
                "model_id": key[0],
                "outer_test_fold": key[1],
                "split": key[2],
                "environment": key[3],
                "environment_role": str(rows[0]["environment_role"]),
                "semantic_id": key[4],
                "page_component": str(rows[0]["page_component"]),
                "candidate_count": len(rows),
                "unanimous": len(predictions) == 1,
                "winner_correct": winner_prediction == truth,
                "unanimous_correct": len(predictions) == 1 and next(iter(predictions)) == truth,
            }
        )
    return output


def validate_export_summary(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    base_dir: Path,
    prediction_path: Path,
    summary_path: Path,
    expected_model: str,
    expected_fold: int,
) -> Mapping[str, Any]:
    summary = read_json(summary_path)
    if str(summary.get("protocol")) != PROTOCOL:
        raise ValueError(f"Checkpoint protocol mismatch: {summary_path}")
    if str(summary.get("model_id")) != expected_model or int(
        summary.get("outer_test_fold", -1)
    ) != int(expected_fold):
        raise ValueError(f"Checkpoint cell mismatch: {summary_path}")
    if float(summary.get("epsilon", -1.0)) != float(config["epsilon"]):
        raise ValueError(f"Checkpoint epsilon mismatch: {summary_path}")
    if int(summary.get("row_count", 0)) <= 0:
        raise ValueError(f"Checkpoint has no prediction rows: {summary_path}")
    if str(summary.get("prediction_sha256")) != sha256_file(prediction_path):
        raise ValueError(f"Checkpoint prediction hash mismatch: {summary_path}")
    if int(summary.get("validation_replay_max_hard_disagreement_count", -1)) > int(
        config["validation_replay_max_hard_disagreements_per_candidate_environment"]
    ):
        raise ValueError(f"Checkpoint replay gate failed: {summary_path}")

    factorial_config_path = resolve_path(base_dir, str(config["factorial_config"]))
    factorial_config = read_json(factorial_config_path)
    source_factorial = resolve_path(base_dir, str(config["source_factorial"]))
    source_multiplicity = resolve_path(base_dir, str(config["source_multiplicity"]))
    manifest = resolve_path(base_dir, str(factorial_config["template_manifest"]))
    page_manifest = resolve_path(base_dir, str(config["page_component_manifest"]))
    expected_hashes = {
        "config_sha256": sha256_file(config_path),
        "factorial_config_sha256": sha256_file(factorial_config_path),
        "factorial_result_sha256": sha256_file(source_factorial),
        "multiplicity_result_sha256": sha256_file(source_multiplicity),
        "manifest_sha256": sha256_file(manifest),
        "page_component_manifest_sha256": sha256_file(page_manifest),
    }
    provenance = summary.get("provenance", {})
    for field, expected in expected_hashes.items():
        if str(provenance.get(field)) != expected:
            raise ValueError(f"Checkpoint provenance mismatch for {field}: {summary_path}")
    model_specs = [
        row for row in factorial_config["models"] if str(row["model_id"]) == expected_model
    ]
    if len(model_specs) != 1:
        raise ValueError(f"Missing model spec for checkpoint {expected_model}")
    activation_path = resolve_path(base_dir, str(model_specs[0]["activations"]))
    state = read_json(activation_path.with_suffix(".state.json"))
    if str(summary.get("activation_fingerprint")) != str(state.get("fingerprint")):
        raise ValueError(f"Checkpoint activation fingerprint mismatch: {summary_path}")
    return summary


def validated_exports(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    base_dir: Path,
    summary_paths: Sequence[Path],
) -> List[Tuple[Mapping[str, Any], Path]]:
    expected_cells = {
        (str(model), int(fold)) for model in config["models"] for fold in config["outer_folds"]
    }
    observed: Dict[Tuple[str, int], Tuple[Mapping[str, Any], Path]] = {}
    for summary_path in summary_paths:
        raw = read_json(summary_path)
        cell = (str(raw.get("model_id")), int(raw.get("outer_test_fold", -1)))
        if cell in observed:
            raise ValueError(f"Duplicate checkpoint cell: {cell}")
        prediction_path = resolve_path(base_dir, str(raw.get("prediction_output", "")))
        if not prediction_path.is_file():
            raise ValueError(f"Missing checkpoint predictions: {prediction_path}")
        summary = validate_export_summary(
            config=config,
            config_path=config_path,
            base_dir=base_dir,
            prediction_path=prediction_path,
            summary_path=summary_path,
            expected_model=cell[0],
            expected_fold=cell[1],
        )
        observed[cell] = (summary, prediction_path)
    if set(observed) != expected_cells:
        raise ValueError(
            f"Export coverage mismatch: expected {sorted(expected_cells)}, got {sorted(observed)}"
        )
    return [observed[cell] for cell in sorted(observed)]


def _metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not rows:
        raise ValueError("Cannot summarize empty pointwise rows")
    unanimous = [row for row in rows if bool(row["unanimous"])]
    ambiguous = [row for row in rows if not bool(row["unanimous"])]
    stable_error = (
        1.0 - float(np.mean([bool(row["unanimous_correct"]) for row in unanimous]))
        if unanimous
        else None
    )
    ambiguous_winner_error = (
        1.0 - float(np.mean([bool(row["winner_correct"]) for row in ambiguous]))
        if ambiguous
        else None
    )
    return {
        "point_count": len(rows),
        "stable_coverage": len(unanimous) / len(rows),
        "ambiguity_rate": len(ambiguous) / len(rows),
        "winner_accuracy": float(np.mean([bool(row["winner_correct"]) for row in rows])),
        "stable_subset_error": stable_error,
        "ambiguous_subset_winner_error": ambiguous_winner_error,
        "ambiguous_minus_stable_error": (
            ambiguous_winner_error - stable_error
            if ambiguous_winner_error is not None and stable_error is not None
            else None
        ),
    }


def aggregate_exports(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    exports: Sequence[Tuple[Mapping[str, Any], Path]],
) -> Dict[str, Any]:
    points: List[Dict[str, Any]] = []
    point_keys = set()
    expected_environments = set(str(value) for value in config["all_environments"])
    for summary, path in exports:
        file_points = _pointwise_rows(path)
        observed_pairs = {(str(row["split"]), str(row["environment"])) for row in file_points}
        expected_pairs = {
            (split, environment)
            for split in ("inner_validation", "outer_test")
            for environment in expected_environments
        }
        if observed_pairs != expected_pairs:
            raise ValueError(f"Split/environment coverage mismatch in {path}")
        if {int(row["candidate_count"]) for row in file_points} != {
            int(summary["candidate_count"])
        }:
            raise ValueError(f"Candidate coverage mismatch in {path}")
        for row in file_points:
            key = (
                row["model_id"],
                row["outer_test_fold"],
                row["split"],
                row["environment"],
                row["semantic_id"],
            )
            if key in point_keys:
                raise ValueError(f"Duplicate pointwise key across exports: {key}")
            point_keys.add(key)
        points.extend(file_points)
    test_only = set(str(value) for value in config["test_only_environments"])
    grouped: Dict[Tuple[str, str, str], List[Mapping[str, Any]]] = {}
    for row in points:
        grouped.setdefault(
            (str(row["model_id"]), str(row["split"]), str(row["environment"])), []
        ).append(row)
    metrics = [
        {
            "model_id": key[0],
            "split": key[1],
            "environment": key[2],
            **_metrics(rows),
        }
        for key, rows in sorted(grouped.items())
    ]
    model_test_metrics = []
    for model_id in sorted({str(row["model_id"]) for row in points}):
        rows = [
            row
            for row in points
            if str(row["model_id"]) == model_id
            and str(row["split"]) == "outer_test"
            and str(row["environment"]) in test_only
        ]
        model_test_metrics.append({"model_id": model_id, **_metrics(rows)})

    gate_config = config["pointwise_discovery_gate"]
    id_environment = str(config["id_environment"])
    fold_cells = []
    for model_id in sorted({str(row["model_id"]) for row in points}):
        for fold in sorted(
            {int(row["outer_test_fold"]) for row in points if row["model_id"] == model_id}
        ):
            rows = [
                row
                for row in points
                if row["model_id"] == model_id
                and int(row["outer_test_fold"]) == fold
                and row["split"] == "inner_validation"
                and row["environment"] == id_environment
            ]
            fold_cells.append(
                {
                    "model_id": model_id,
                    "outer_test_fold": fold,
                    **_metrics(rows),
                }
            )
    ambiguous_cells = sum(
        float(row["ambiguity_rate"]) >= float(gate_config["minimum_id_ambiguity_rate"])
        for row in fold_cells
    )
    model_passes = []
    for row in model_test_metrics:
        enrichment = row["ambiguous_minus_stable_error"]
        passed = (
            float(row["stable_coverage"]) >= float(gate_config["minimum_test_stable_coverage"])
            and enrichment is not None
            and float(enrichment) >= float(gate_config["minimum_error_enrichment"])
        )
        model_passes.append({"model_id": row["model_id"], "passed": passed})
    gate_passed = ambiguous_cells >= int(gate_config["minimum_model_fold_cells"]) and all(
        row["passed"] for row in model_passes
    )
    return {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "status": "conditional fixed-tolerance pointwise discovery analysis",
        "claim_boundary": config["claim_boundary"],
        "provenance": {
            "config": str(config_path),
            "config_sha256": sha256_file(config_path),
            "prediction_files": [
                {
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "summary_model_id": str(summary["model_id"]),
                    "summary_outer_test_fold": int(summary["outer_test_fold"]),
                }
                for summary, path in exports
            ],
        },
        "coverage": {
            "prediction_file_count": len(exports),
            "point_count": len(points),
        },
        "pointwise_discovery_gate": {
            "status": "pass" if gate_passed else "fail",
            "meaning": "fixed-tolerance discovery only; not simultaneous PSC coverage",
            "id_ambiguous_model_fold_cells": ambiguous_cells,
            "required_model_fold_cells": int(gate_config["minimum_model_fold_cells"]),
            "model_test_conditions": model_passes,
            "next_step": (
                "freeze simultaneous confidence-superset and prospective environment protocol"
                if gate_passed
                else "stop PSC method pivot or narrow it to predictive-multiplicity evidence"
            ),
        },
        "model_fold_id_metrics": fold_cells,
        "model_test_only_metrics": model_test_metrics,
        "environment_metrics": metrics,
    }


def write_report(result: Mapping[str, Any], path: Path) -> None:
    gate = result["pointwise_discovery_gate"]
    lines = [
        "# Phase 43 FEVER Conditional Probe-Set Agreement",
        "",
        "Status: **conditional fixed-tolerance pointwise discovery analysis**. This analysis",
        "uses native hard decisions from an empirically near-optimal set. It is not a",
        "post-selection confidence set, calibrated risk certificate, or prospective test.",
        "",
        "## Discovery gate",
        "",
        f"- Status: **{gate['status']}**",
        f"- ID-ambiguous model-fold cells: {gate['id_ambiguous_model_fold_cells']} / "
        f"{gate['required_model_fold_cells']} required",
        f"- Next step: {gate['next_step']}",
        "",
        "## Test-only environments (retrospective)",
        "",
        "| model | stable coverage | ambiguity | winner accuracy | stable error | "
        "ambiguous winner error | enrichment |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["model_test_only_metrics"]:
        values = [
            row["stable_coverage"],
            row["ambiguity_rate"],
            row["winner_accuracy"],
            row["stable_subset_error"],
            row["ambiguous_subset_winner_error"],
            row["ambiguous_minus_stable_error"],
        ]
        formatted = ["--" if value is None else f"{float(value):.4f}" for value in values]
        lines.append(f"| {row['model_id']} | " + " | ".join(formatted) + " |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    subparsers = parser.add_subparsers(dest="mode", required=True)
    export = subparsers.add_parser("export")
    export.add_argument("--model-id", required=True)
    export.add_argument("--outer-fold", type=int, required=True)
    export.add_argument("--predictions-output", type=Path, required=True)
    export.add_argument("--summary-output", type=Path, required=True)
    aggregate = subparsers.add_parser("aggregate")
    aggregate.add_argument("--summary-dir", type=Path, required=True)
    aggregate.add_argument("--output", type=Path, required=True)
    aggregate.add_argument("--report", type=Path, required=True)
    validate = subparsers.add_parser("validate")
    validate.add_argument("--model-id", required=True)
    validate.add_argument("--outer-fold", type=int, required=True)
    validate.add_argument("--predictions", type=Path, required=True)
    validate.add_argument("--summary", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    config = read_json(args.config)
    if config.get("protocol") != PROTOCOL:
        raise ValueError(f"Expected config protocol {PROTOCOL}, got {config.get('protocol')!r}")
    if args.mode == "export":
        result = export_fold(
            config=config,
            config_path=args.config,
            base_dir=args.base_dir,
            model_id=args.model_id,
            outer_fold=args.outer_fold,
            output_path=args.predictions_output,
            summary_path=args.summary_output,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    if args.mode == "validate":
        validate_export_summary(
            config=config,
            config_path=args.config,
            base_dir=args.base_dir,
            prediction_path=args.predictions,
            summary_path=args.summary,
            expected_model=args.model_id,
            expected_fold=args.outer_fold,
        )
        print("valid")
        return
    summary_paths = sorted(args.summary_dir.glob("*.summary.json"))
    exports = validated_exports(
        config=config,
        config_path=args.config,
        base_dir=args.base_dir,
        summary_paths=summary_paths,
    )
    result = aggregate_exports(
        config=config,
        config_path=args.config,
        exports=exports,
    )
    write_json(result, args.output)
    write_report(result, args.report)
    print(json.dumps(result["pointwise_discovery_gate"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
