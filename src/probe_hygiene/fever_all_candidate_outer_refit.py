"""Exact all-candidate outer-fold refits for the frozen FEVER factorial grid."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import socket
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_info, threadpool_limits

from probe_hygiene.fever_factorial_audit import (
    load_factorial_activations,
    resolve_path,
    validate_template_protocol,
)
from probe_hygiene.fever_nested_selection import prediction_metrics, write_json_atomic
from probe_hygiene.fever_selection_transport import (
    load_factorial_landscapes,
    loeo_selection_audit,
    read_json,
    sha256_file,
    validate_exclusion_provenance,
)
from probe_hygiene.probe import labels_for, read_jsonl
from probe_hygiene.robustness_controls import build_classifier
from probe_hygiene.threshold_margin_audit import decision_scores
from probe_hygiene.validated_config_audit import indices_for_template_folds

PROTOCOL = "phase44_fever_all_candidate_outer_refit_v2"
SCHEMA_VERSION = 1
PRIMARY_METRICS = ("accuracy", "balanced_accuracy", "auroc")
CANDIDATE_ARRAY_FIELDS = (
    "y_pred",
    "scores",
    "metrics",
    "canonical_converged",
    "robust_converged",
    "numerical_stable",
    "minimum_prediction_agreement",
    "maximum_environment_accuracy_difference",
    "maximum_environment_auroc_difference",
)
SHARED_ARRAY_FIELDS = (
    "environment_ids",
    "metric_names",
    "row_indices",
    "environment_offsets",
    "y_true",
)


def candidate_identity(candidate: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "representation": str(candidate["representation"]),
        "layer": int(candidate["layer"]),
        "config": dict(candidate["config"]),
    }


def candidate_key(candidate: Mapping[str, Any]) -> str:
    return json.dumps(
        candidate_identity(candidate),
        sort_keys=True,
        separators=(",", ":"),
    )


def candidate_id(candidate: Mapping[str, Any]) -> str:
    return hashlib.sha256(candidate_key(candidate).encode("utf-8")).hexdigest()[:16]


def atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def implementation_provenance(
    *,
    base_dir: Path,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    files = {
        str(value): sha256_file(resolve_path(base_dir, str(value)))
        for value in config["implementation_files"]
    }
    packages = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")
    }
    payload = {
        "files": files,
        "packages": packages,
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
        },
        "solver_specification": {
            "ridge": {"solver": "lsqr", "tol": 1e-7},
            "logistic": {"solver": "lbfgs", "max_iter": 50000, "tol": 1e-6},
            "linearsvc": {"max_iter": 50000, "tol": 1e-5},
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["fingerprint"] = hashlib.sha256(encoded).hexdigest()
    expected = str(config["expected_implementation_fingerprint"])
    if payload["fingerprint"] != expected:
        raise ValueError(
            "Phase 44 implementation fingerprint mismatch: "
            f"expected {expected}, got {payload['fingerprint']}"
        )
    return payload


@contextmanager
def exclusive_fold_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Phase 44 fold is already running: {path}") from error
        handle.seek(0)
        handle.truncate()
        handle.write(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "host": socket.gethostname(),
                    "started_unix": time.time(),
                },
                sort_keys=True,
            )
            + "\n"
        )
        handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def validate_frozen_sources(
    *,
    config: Mapping[str, Any],
    factorial_config_path: Path,
    factorial_result_path: Path,
    convergence_path: Path,
    manifest_path: Optional[Path] = None,
) -> None:
    expected = {
        factorial_config_path: str(config["expected_factorial_config_sha256"]),
        factorial_result_path: str(config["expected_factorial_sha256"]),
        convergence_path: str(config["expected_factorial_convergence_sha256"]),
    }
    if manifest_path is not None:
        expected[manifest_path] = str(config["expected_manifest_sha256"])
    for path, expected_hash in expected.items():
        observed_hash = sha256_file(path)
        if observed_hash != expected_hash:
            raise ValueError(
                f"Frozen source hash mismatch for {path}: "
                f"expected {expected_hash}, got {observed_hash}"
            )


def robust_estimator(config: Mapping[str, Any], seed: int) -> Any:
    classifier = str(config["classifier"])
    if classifier == "ridge":
        return RidgeClassifier(
            alpha=float(config.get("alpha", 1.0)),
            class_weight="balanced",
            solver="lsqr",
            tol=1e-7,
        )
    if classifier == "logistic":
        return LogisticRegression(
            C=float(config.get("C", 1.0)),
            class_weight="balanced",
            max_iter=50000,
            random_state=seed,
            solver="lbfgs",
            tol=1e-6,
        )
    if classifier == "linearsvc":
        return LinearSVC(
            C=float(config.get("C", 1.0)),
            class_weight="balanced",
            max_iter=50000,
            random_state=seed,
            dual="auto",
            tol=1e-5,
        )
    raise ValueError(f"Unsupported robust-refit classifier: {classifier}")


def estimator_converged(estimator: Any) -> bool:
    if not hasattr(estimator, "n_iter_") or estimator.n_iter_ is None:
        return True
    iterations = np.asarray(estimator.n_iter_, dtype=np.int64)
    maximum_value = getattr(estimator, "max_iter", None)
    if maximum_value is None:
        return True
    maximum = int(maximum_value)
    return bool(np.max(iterations) < maximum)


def validate_scope_protocol(
    config: Mapping[str, Any],
    template_metadata: Mapping[str, Mapping[str, str]],
) -> None:
    if str(config.get("scope_aggregation")) != "macro_environment_metrics":
        raise ValueError("Phase 44 freezes macro-environment metric aggregation")
    id_environment = str(config["id_environment"])
    heldout = [
        str(value)
        for value in config["selection_environments"]
        if str(value) != id_environment
    ]
    if set(config["heldout_test_scopes"]) != set(heldout):
        raise ValueError("Held-out test-scope keys do not match shift-validation environments")
    used: set[str] = set()
    for validation_environment in heldout:
        metadata = template_metadata.get(validation_environment, {})
        if str(metadata.get("role")) != "shift_validation":
            raise ValueError(f"Expected shift-validation role for {validation_environment}")
        family = str(metadata.get("family"))
        scope = [
            str(value) for value in config["heldout_test_scopes"][validation_environment]
        ]
        if not scope:
            raise ValueError(f"Empty outer-test scope for {validation_environment}")
        for environment in scope:
            test_metadata = template_metadata.get(environment, {})
            if str(test_metadata.get("role")) != "shift_test":
                raise ValueError(f"Expected shift-test role for {environment}")
            if str(test_metadata.get("family")) != family:
                raise ValueError(
                    f"Template-family mismatch: {validation_environment} -> {environment}"
                )
            if environment in used:
                raise ValueError(f"Outer-test environment reused across scopes: {environment}")
            used.add(environment)


def enforce_numerical_stability_gate(
    *,
    arrays: Mapping[str, np.ndarray],
    policy: Mapping[str, Any],
) -> None:
    if policy.get("require_converged_robust_refit") is not True:
        raise ValueError("Phase 44 requires converged robust refits")
    if not bool(np.all(arrays["robust_converged"])):
        failed = np.flatnonzero(np.asarray(arrays["robust_converged"]) == 0).tolist()
        raise ValueError(f"Nonconverged robust refits at candidate rows: {failed[:10]}")
    if policy.get("fail_if_any_candidate_unstable") is not True:
        raise ValueError("Phase 44 must fail rather than filter an unstable outer candidate")
    if not bool(np.all(arrays["numerical_stable"])):
        failed = np.flatnonzero(np.asarray(arrays["numerical_stable"]) == 0).tolist()
        raise ValueError(f"Numerically unstable candidate rows: {failed[:10]}")


def _group_checkpoint_paths(
    directory: Path,
    *,
    context: Mapping[str, Any],
    representation: str,
    layer: int,
) -> Tuple[Path, Path]:
    safe_representation = "".join(
        value if value.isalnum() or value in {"-", "_"} else "_"
        for value in representation
    )
    stem = (
        f"{context['model_id']}_fold{context['outer_test_fold']}_"
        f"{safe_representation}_layer{layer}"
    )
    return directory / f"{stem}.npz", directory / f"{stem}.summary.json"


def _validate_group_checkpoint(
    *,
    output_path: Path,
    summary_path: Path,
    context: Mapping[str, Any],
    candidate_ids: Sequence[str],
    environments: Sequence[str],
    metric_names: Sequence[str],
    row_indices: np.ndarray,
    offsets: np.ndarray,
    y_true: np.ndarray,
    numerical_stability: Mapping[str, Any],
) -> Dict[str, np.ndarray]:
    summary = read_json(summary_path)
    expected_protocol = str(context.get("protocol", PROTOCOL))
    if (
        summary.get("status") != "complete"
        or str(summary.get("protocol")) != expected_protocol
        or int(summary.get("schema_version", -1)) != SCHEMA_VERSION
    ):
        raise ValueError(f"Invalid Phase 44 group checkpoint: {summary_path}")
    if summary.get("context") != dict(context):
        raise ValueError(f"Group checkpoint context mismatch: {summary_path}")
    if [str(value) for value in summary.get("candidate_ids", [])] != list(candidate_ids):
        raise ValueError(f"Group checkpoint candidate coverage mismatch: {summary_path}")
    if str(summary.get("output_npz_sha256")) != sha256_file(output_path):
        raise ValueError(f"Group checkpoint NPZ hash mismatch: {summary_path}")
    expected_count = len(candidate_ids)
    expected_rows = len(row_indices)
    with np.load(output_path, allow_pickle=False) as raw:
        arrays = {field: np.asarray(raw[field]) for field in raw.files}
    if arrays["candidate_ids"].astype(str).tolist() != list(candidate_ids):
        raise ValueError(f"Group checkpoint candidate IDs mismatch: {summary_path}")
    if arrays["environment_ids"].astype(str).tolist() != list(environments):
        raise ValueError(f"Group checkpoint environment IDs mismatch: {summary_path}")
    if arrays["metric_names"].astype(str).tolist() != list(metric_names):
        raise ValueError(f"Group checkpoint metric names mismatch: {summary_path}")
    if not np.array_equal(arrays["row_indices"], row_indices.astype(np.int32)):
        raise ValueError(f"Group checkpoint row indices mismatch: {summary_path}")
    if not np.array_equal(arrays["environment_offsets"], offsets):
        raise ValueError(f"Group checkpoint offsets mismatch: {summary_path}")
    if not np.array_equal(arrays["y_true"], y_true):
        raise ValueError(f"Group checkpoint labels mismatch: {summary_path}")
    expected_shapes = {
        "y_pred": (expected_count, expected_rows),
        "scores": (expected_count, expected_rows),
        "metrics": (expected_count, len(environments), len(metric_names)),
    }
    for field, shape in expected_shapes.items():
        if arrays[field].shape != shape:
            raise ValueError(f"Group checkpoint shape mismatch for {field}: {summary_path}")
    for field in CANDIDATE_ARRAY_FIELDS[3:]:
        if arrays[field].shape != (expected_count,):
            raise ValueError(f"Group checkpoint shape mismatch for {field}: {summary_path}")
    if not set(np.unique(arrays["y_pred"]).tolist()).issubset({0, 1}):
        raise ValueError(f"Group checkpoint predictions are not binary: {summary_path}")
    for field in CANDIDATE_ARRAY_FIELDS:
        if not np.isfinite(arrays[field]).all():
            raise ValueError(f"Group checkpoint has nonfinite {field}: {summary_path}")
    enforce_numerical_stability_gate(arrays=arrays, policy=numerical_stability)
    return arrays


def _write_group_checkpoint(
    *,
    output_path: Path,
    summary_path: Path,
    context: Mapping[str, Any],
    candidate_ids: Sequence[str],
    arrays: Mapping[str, np.ndarray],
) -> None:
    atomic_savez(output_path, **arrays)
    write_json_atomic(
        {
            "protocol": str(context.get("protocol", PROTOCOL)),
            "schema_version": SCHEMA_VERSION,
            "status": "complete",
            "context": dict(context),
            "candidate_ids": list(candidate_ids),
            "candidate_count": len(candidate_ids),
            "output_npz": str(output_path),
            "output_npz_sha256": sha256_file(output_path),
        },
        summary_path,
    )


def landscape_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    output = dict(config)
    output["environments"] = list(config["selection_environments"])
    return output


def eligible_landscapes(
    *,
    config: Mapping[str, Any],
    factorial_result: Mapping[str, Any],
    convergence_result: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    validate_exclusion_provenance(config, convergence_result)
    landscapes = load_factorial_landscapes(
        factorial_result,
        landscape_config(config),
    )
    expected = {
        str(model): int(count)
        for model, count in config["eligible_candidate_count_per_model_fold"].items()
    }
    ordered_reference: Dict[str, List[str]] = {}
    for landscape in landscapes:
        model_id = str(landscape["model_id"])
        observed = len(landscape["candidates"])
        if observed != expected[model_id]:
            raise ValueError(
                f"Eligible candidate count mismatch for {model_id}: "
                f"expected {expected[model_id]}, got {observed}"
            )
        ordered_keys = [candidate_key(row) for row in landscape["candidates"]]
        if model_id not in ordered_reference:
            ordered_reference[model_id] = ordered_keys
        elif ordered_reference[model_id] != ordered_keys:
            raise ValueError(f"Ordered candidate coverage changed across folds for {model_id}")
    return landscapes


def _factorial_model(
    factorial_result: Mapping[str, Any], model_id: str
) -> Mapping[str, Any]:
    matches = [
        row for row in factorial_result["models"] if str(row["model_id"]) == model_id
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one factorial model for {model_id}, got {len(matches)}")
    return matches[0]


def _model_spec(
    factorial_config: Mapping[str, Any], model_id: str
) -> Mapping[str, Any]:
    matches = [
        row for row in factorial_config["models"] if str(row["model_id"]) == model_id
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one factorial model spec for {model_id}")
    return matches[0]


def _metric_array(
    *,
    metric_names: Sequence[str],
    environments: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    offsets: np.ndarray,
    train_counts: Mapping[str, int],
    positive_label: str,
) -> np.ndarray:
    output = np.empty((len(environments), len(metric_names)), dtype=np.float32)
    for environment_index, _ in enumerate(environments):
        start = int(offsets[environment_index])
        stop = int(offsets[environment_index + 1])
        metrics = prediction_metrics(
            y_true=y_true[start:stop],
            y_pred=y_pred[start:stop],
            scores=scores[start:stop],
            train_counts=train_counts,
            positive_label=positive_label,
        )
        for metric_index, metric_name in enumerate(metric_names):
            value = metrics.get(metric_name)
            output[environment_index, metric_index] = (
                np.nan if value is None else float(value)
            )
    return output


def fit_candidate_matrix(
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
    metric_names: Sequence[str],
    seed: int,
    candidate_jobs: int,
    native_threads_per_candidate: int,
    numerical_stability: Mapping[str, Any],
    group_checkpoint_dir: Optional[Path] = None,
    group_checkpoint_context: Optional[Mapping[str, Any]] = None,
    score_storage_dtype: str = "float32",
) -> Dict[str, np.ndarray]:
    if candidate_jobs < 1 or native_threads_per_candidate < 1:
        raise ValueError("candidate_jobs and native_threads_per_candidate must be positive")
    if numerical_stability.get("robust_refit_all_candidates") is not True:
        raise ValueError("Phase 44 requires robust refits for every candidate")
    if (group_checkpoint_dir is None) != (group_checkpoint_context is None):
        raise ValueError("Group checkpoint directory and context must be provided together")
    score_dtype = np.dtype(score_storage_dtype)
    if score_dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("Score storage dtype must be float32 or float64")
    environments = list(eval_indices)
    concatenated_indices = np.concatenate(
        [np.asarray(eval_indices[name], dtype=np.int64) for name in environments]
    )
    offsets = np.asarray(
        [0]
        + list(
            np.cumsum([len(eval_indices[name]) for name in environments], dtype=np.int64)
        ),
        dtype=np.int64,
    )
    y_train = labels_for(rows, train_indices, target)
    y_true = labels_for(rows, concatenated_indices, target)
    train_counts = Counter(str(value) for value in y_train.tolist())
    labels = sorted({str(value) for value in y_train.tolist()} | {str(value) for value in y_true})
    if len(labels) != 2 or positive_label not in labels:
        raise ValueError(f"Expected a binary target containing {positive_label!r}: {labels}")
    encoded_y_true = np.asarray(
        [str(value) == positive_label for value in y_true.tolist()],
        dtype=np.uint8,
    )

    candidate_count = len(candidates)
    row_count = len(concatenated_indices)
    scores = np.empty((candidate_count, row_count), dtype=score_dtype)
    predictions = np.empty((candidate_count, row_count), dtype=np.uint8)
    metrics = np.empty(
        (candidate_count, len(environments), len(metric_names)),
        dtype=np.float32,
    )
    numerical_stable = np.empty(candidate_count, dtype=np.uint8)
    canonical_converged = np.empty(candidate_count, dtype=np.uint8)
    robust_converged = np.empty(candidate_count, dtype=np.uint8)
    minimum_prediction_agreement = np.empty(candidate_count, dtype=np.float32)
    maximum_accuracy_difference = np.empty(candidate_count, dtype=np.float32)
    maximum_auroc_difference = np.empty(candidate_count, dtype=np.float32)
    grouped: Dict[Tuple[str, int], List[Tuple[int, Mapping[str, Any]]]] = {}
    for index, candidate in enumerate(candidates):
        key = (str(candidate["representation"]), int(candidate["layer"]))
        grouped.setdefault(key, []).append((index, candidate))

    for (representation, layer), group in grouped.items():
        group_indices = np.asarray([index for index, _ in group], dtype=np.int64)
        group_candidate_ids = [candidate_id(candidate) for _, candidate in group]
        output_path: Optional[Path] = None
        summary_path: Optional[Path] = None
        if group_checkpoint_dir is not None and group_checkpoint_context is not None:
            output_path, summary_path = _group_checkpoint_paths(
                group_checkpoint_dir,
                context=group_checkpoint_context,
                representation=representation,
                layer=layer,
            )
            if output_path.is_file() and summary_path.is_file():
                restored = _validate_group_checkpoint(
                    output_path=output_path,
                    summary_path=summary_path,
                    context=group_checkpoint_context,
                    candidate_ids=group_candidate_ids,
                    environments=environments,
                    metric_names=metric_names,
                    row_indices=concatenated_indices,
                    offsets=offsets,
                    y_true=encoded_y_true,
                    numerical_stability=numerical_stability,
                )
                for field, destination in (
                    ("y_pred", predictions),
                    ("scores", scores),
                    ("metrics", metrics),
                    ("canonical_converged", canonical_converged),
                    ("robust_converged", robust_converged),
                    ("numerical_stable", numerical_stable),
                    ("minimum_prediction_agreement", minimum_prediction_agreement),
                    (
                        "maximum_environment_accuracy_difference",
                        maximum_accuracy_difference,
                    ),
                    ("maximum_environment_auroc_difference", maximum_auroc_difference),
                ):
                    destination[group_indices] = restored[field]
                print(
                    f"[phase44] restored shard {representation}/layer-{layer} "
                    f"({len(group)} candidates)",
                    flush=True,
                )
                continue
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
        x_eval = scaler.transform(
            np.asarray(
                activations[
                    concatenated_indices,
                    representation_positions[representation],
                    layer_positions[layer],
                    :,
                ],
                dtype=np.float32,
            )
        )

        def fit_one(
            item: Tuple[int, Mapping[str, Any]],
            x_train: np.ndarray = x_train,
            x_eval: np.ndarray = x_eval,
        ) -> Tuple[Any, ...]:
            index, candidate = item
            pipeline = build_classifier(candidate["config"], seed)
            estimator = pipeline.steps[-1][1]
            estimator.fit(x_train, y_train)
            y_pred = np.asarray(estimator.predict(x_eval))
            raw_scores = np.asarray(
                decision_scores(estimator, x_eval, positive_label),
                dtype=np.float64,
            )
            stored_scores = raw_scores.astype(score_dtype, copy=False)
            robust = robust_estimator(candidate["config"], seed)
            robust.fit(x_train, y_train)
            robust_pred = np.asarray(robust.predict(x_eval))
            robust_scores = np.asarray(
                decision_scores(robust, x_eval, positive_label),
                dtype=np.float64,
            )
            unexpected = sorted(set(str(value) for value in y_pred.tolist()) - set(labels))
            if unexpected:
                raise ValueError(f"Classifier emitted unknown labels: {unexpected}")
            metric_values = _metric_array(
                metric_names=metric_names,
                environments=environments,
                y_true=y_true,
                y_pred=y_pred,
                scores=stored_scores,
                offsets=offsets,
                train_counts=train_counts,
                positive_label=positive_label,
            )
            robust_metric_values = _metric_array(
                metric_names=metric_names,
                environments=environments,
                y_true=y_true,
                y_pred=robust_pred,
                scores=robust_scores,
                offsets=offsets,
                train_counts=train_counts,
                positive_label=positive_label,
            )
            agreement_values = []
            for environment_index, _ in enumerate(environments):
                start = int(offsets[environment_index])
                stop = int(offsets[environment_index + 1])
                agreement_values.append(
                    float(np.mean(y_pred[start:stop] == robust_pred[start:stop]))
                )
            accuracy_index = list(metric_names).index("accuracy")
            auroc_index = list(metric_names).index("auroc")
            min_agreement = min(agreement_values)
            max_accuracy_delta = float(
                np.max(
                    np.abs(
                        metric_values[:, accuracy_index]
                        - robust_metric_values[:, accuracy_index]
                    )
                )
            )
            max_auroc_delta = float(
                np.max(
                    np.abs(
                        metric_values[:, auroc_index]
                        - robust_metric_values[:, auroc_index]
                    )
                )
            )
            canonical_ok = estimator_converged(estimator)
            robust_ok = estimator_converged(robust)
            stable = (
                robust_ok
                and min_agreement
                >= float(numerical_stability["minimum_prediction_agreement"])
                and max_accuracy_delta
                <= float(
                    numerical_stability["maximum_environment_accuracy_difference"]
                )
                and max_auroc_delta
                <= float(numerical_stability["maximum_environment_auroc_difference"])
            )
            encoded = np.asarray(
                [str(value) == positive_label for value in y_pred.tolist()],
                dtype=np.uint8,
            )
            return (
                index,
                encoded,
                stored_scores,
                metric_values,
                canonical_ok,
                robust_ok,
                stable,
                min_agreement,
                max_accuracy_delta,
                max_auroc_delta,
            )

        with threadpool_limits(limits=native_threads_per_candidate), ThreadPoolExecutor(
            max_workers=min(candidate_jobs, len(group))
        ) as executor:
            fitted_rows = executor.map(fit_one, group)
            for fitted in fitted_rows:
                (
                    index,
                    encoded,
                    raw_scores,
                    metric_values,
                    canonical_ok,
                    robust_ok,
                    stable,
                    min_agreement,
                    max_accuracy_delta,
                    max_auroc_delta,
                ) = fitted
                predictions[index] = encoded
                scores[index] = raw_scores
                metrics[index] = metric_values
                canonical_converged[index] = canonical_ok
                robust_converged[index] = robust_ok
                numerical_stable[index] = stable
                minimum_prediction_agreement[index] = min_agreement
                maximum_accuracy_difference[index] = max_accuracy_delta
                maximum_auroc_difference[index] = max_auroc_delta

        if output_path is not None and summary_path is not None:
            group_arrays = {
                "candidate_ids": np.asarray(group_candidate_ids),
                "environment_ids": np.asarray(environments),
                "metric_names": np.asarray(metric_names),
                "row_indices": np.asarray(concatenated_indices, dtype=np.int32),
                "environment_offsets": offsets,
                "y_true": encoded_y_true,
                "y_pred": predictions[group_indices],
                "scores": scores[group_indices],
                "metrics": metrics[group_indices],
                "canonical_converged": canonical_converged[group_indices],
                "robust_converged": robust_converged[group_indices],
                "numerical_stable": numerical_stable[group_indices],
                "minimum_prediction_agreement": minimum_prediction_agreement[group_indices],
                "maximum_environment_accuracy_difference": (
                    maximum_accuracy_difference[group_indices]
                ),
                "maximum_environment_auroc_difference": maximum_auroc_difference[
                    group_indices
                ],
            }
            enforce_numerical_stability_gate(
                arrays=group_arrays,
                policy=numerical_stability,
            )
            _write_group_checkpoint(
                output_path=output_path,
                summary_path=summary_path,
                context=group_checkpoint_context,
                candidate_ids=group_candidate_ids,
                arrays=group_arrays,
            )
            print(
                f"[phase44] wrote shard {representation}/layer-{layer} "
                f"({len(group)} candidates)",
                flush=True,
            )

    return {
        "candidate_ids": np.asarray([candidate_id(row) for row in candidates]),
        "environment_ids": np.asarray(environments),
        "metric_names": np.asarray(metric_names),
        "row_indices": np.asarray(concatenated_indices, dtype=np.int32),
        "environment_offsets": offsets,
        "y_true": encoded_y_true,
        "y_pred": predictions,
        "scores": scores,
        "metrics": metrics,
        "canonical_converged": canonical_converged,
        "robust_converged": robust_converged,
        "numerical_stable": numerical_stable,
        "minimum_prediction_agreement": minimum_prediction_agreement,
        "maximum_environment_accuracy_difference": maximum_accuracy_difference,
        "maximum_environment_auroc_difference": maximum_auroc_difference,
    }


def _selected_metric_replay(
    *,
    factorial_model: Mapping[str, Any],
    outer_fold: int,
    candidates: Sequence[Mapping[str, Any]],
    environments: Sequence[str],
    metric_names: Sequence[str],
    metrics: np.ndarray,
    environment_counts: Sequence[int],
) -> Dict[str, Any]:
    candidate_positions = {
        candidate_key(candidate): index for index, candidate in enumerate(candidates)
    }
    environment_positions = {name: index for index, name in enumerate(environments)}
    accuracy_index = list(metric_names).index("accuracy")
    auroc_index = list(metric_names).index("auroc")
    auprc_index = list(metric_names).index("auprc")
    grouped: Dict[Tuple[str, str], List[Mapping[str, Any]]] = {}
    for row in factorial_model["fold_metrics"]:
        if int(row["outer_test_fold"]) == outer_fold:
            key = candidate_key(row)
            environment = str(row["eval_template"])
            if key in candidate_positions and environment in environment_positions:
                grouped.setdefault((key, environment), []).append(row)
    selected_keys = sorted(
        {
            candidate_key(row)
            for row in factorial_model["selections"]
            if int(row["outer_test_fold"]) == outer_fold
            and candidate_key(row) in candidate_positions
        }
    )
    if not selected_keys:
        raise ValueError("Frozen selections contain no eligible selected candidates")
    expected_pairs = {
        (key, environment) for key in selected_keys for environment in environments
    }
    if set(grouped) != expected_pairs:
        missing = sorted(expected_pairs - set(grouped))
        extra = sorted(set(grouped) - expected_pairs)
        raise ValueError(
            f"Selected-metric replay coverage mismatch: missing={missing[:3]}, "
            f"extra={extra[:3]}"
        )
    comparisons: List[Dict[str, Any]] = []
    for (key, environment), source_rows in sorted(grouped.items()):
        candidate_position = candidate_positions[key]
        environment_position = environment_positions[environment]
        count = int(environment_counts[environment_position])
        for field in ("n", "accuracy", "auroc", "auprc"):
            source_values = {float(row[field]) for row in source_rows}
            if len(source_values) != 1:
                raise ValueError(
                    f"Inconsistent duplicate replay rows for {field}: "
                    f"candidate={candidate_id(candidates[candidate_position])}, "
                    f"environment={environment}"
                )
        source = source_rows[0]
        if int(source["n"]) != count:
            raise ValueError(
                f"Selected-metric replay n mismatch for {environment}: "
                f"expected {count}, got {source['n']}"
            )
        observed = float(metrics[candidate_position, environment_position, accuracy_index])
        expected = float(source["accuracy"])
        observed_correct = int(round(observed * count))
        expected_correct = int(round(expected * count))
        auroc_difference = abs(
            float(metrics[candidate_position, environment_position, auroc_index])
            - float(source["auroc"])
        )
        auprc_difference = abs(
            float(metrics[candidate_position, environment_position, auprc_index])
            - float(source["auprc"])
        )
        comparisons.append(
            {
                "candidate_id": candidate_id(candidates[candidate_position]),
                "environment": environment,
                "observed_accuracy": observed,
                "expected_accuracy": expected,
                "evaluation_count": count,
                "hard_disagreement_count": abs(observed_correct - expected_correct),
                "auroc_absolute_difference": auroc_difference,
                "auprc_absolute_difference": auprc_difference,
            }
        )
    return {
        "selected_candidate_ids": [
            candidate_id(candidates[candidate_positions[key]]) for key in selected_keys
        ],
        "comparison_count": len(comparisons),
        "nonzero_comparison_count": sum(
            int(row["hard_disagreement_count"]) > 0 for row in comparisons
        ),
        "max_hard_disagreement_count": max(
            (int(row["hard_disagreement_count"]) for row in comparisons),
            default=0,
        ),
        "max_score_metric_absolute_difference": max(
            max(
                float(row["auroc_absolute_difference"]),
                float(row["auprc_absolute_difference"]),
            )
            for row in comparisons
        ),
        "worst_score_case": max(
            comparisons,
            key=lambda row: max(
                float(row["auroc_absolute_difference"]),
                float(row["auprc_absolute_difference"]),
            ),
        ),
        "worst_case": max(
            comparisons,
            key=lambda row: int(row["hard_disagreement_count"]),
            default=None,
        ),
    }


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
    started = time.monotonic()
    implementation = implementation_provenance(base_dir=base_dir, config=config)
    factorial_config_path = resolve_path(base_dir, str(config["factorial_config"]))
    factorial_result_path = resolve_path(base_dir, str(config["source_factorial"]))
    convergence_path = resolve_path(
        base_dir,
        str(config["source_factorial_convergence"]),
    )
    validate_frozen_sources(
        config=config,
        factorial_config_path=factorial_config_path,
        factorial_result_path=factorial_result_path,
        convergence_path=convergence_path,
    )
    factorial_config = read_json(factorial_config_path)
    factorial_result = read_json(factorial_result_path)
    convergence_result = read_json(convergence_path)
    landscapes = eligible_landscapes(
        config=config,
        factorial_result=factorial_result,
        convergence_result=convergence_result,
    )
    matches = [
        row
        for row in landscapes
        if str(row["model_id"]) == model_id
        and int(row["outer_test_fold"]) == outer_fold
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one landscape for {model_id}/fold-{outer_fold}")
    candidates = matches[0]["candidates"]

    manifest_path = resolve_path(base_dir, str(factorial_config["template_manifest"]))
    validate_frozen_sources(
        config=config,
        factorial_config_path=factorial_config_path,
        factorial_result_path=factorial_result_path,
        convergence_path=convergence_path,
        manifest_path=manifest_path,
    )
    rows = read_jsonl(manifest_path)
    manifest_sha = sha256_file(manifest_path)
    templates, template_metadata = validate_template_protocol(
        rows,
        id_template=str(factorial_config["id_template"]),
        shift_validation_templates=[
            str(value) for value in factorial_config["shift_validation_templates"]
        ],
    )
    environments = [str(value) for value in config["evaluation_environments"]]
    if set(templates) != set(environments) or len(templates) != len(environments):
        raise ValueError("Evaluation environments do not match the factorial manifest")
    validate_scope_protocol(config, template_metadata)
    model_spec = _model_spec(factorial_config, model_id)
    activation_path = resolve_path(base_dir, str(model_spec["activations"]))
    activation_sha256 = sha256_file(activation_path)
    expected_activation_sha256 = str(config["expected_activation_sha256"][model_id])
    if activation_sha256 != expected_activation_sha256:
        raise ValueError(
            f"Activation SHA-256 mismatch for {model_id}: "
            f"expected {expected_activation_sha256}, got {activation_sha256}"
        )
    activations, representation_positions, layer_positions, activation_summary, fingerprint = (
        load_factorial_activations(
            model_spec=model_spec,
            base_dir=base_dir,
            expected_rows=len(rows),
            expected_manifest_sha256=manifest_sha,
        )
    )
    expected_fingerprint = str(config["expected_activation_fingerprints"][model_id])
    if fingerprint != expected_fingerprint:
        raise ValueError(
            f"Activation fingerprint mismatch for {model_id}: "
            f"expected {expected_fingerprint}, got {fingerprint}"
        )
    source_fingerprint = str(
        _factorial_model(factorial_result, model_id)["activation_summary"].get(
            "extraction_fingerprint", ""
        )
    )
    if source_fingerprint != expected_fingerprint:
        raise ValueError(f"Factorial result activation fingerprint mismatch for {model_id}")
    id_environment = str(config["id_environment"])
    all_folds = [int(value) for value in config["outer_folds"]]
    train_folds = [fold for fold in all_folds if fold != outer_fold]
    train_indices = indices_for_template_folds(
        rows,
        template_id=id_environment,
        folds=train_folds,
    )
    eval_indices = {
        environment: indices_for_template_folds(
            rows,
            template_id=environment,
            folds=[outer_fold],
        )
        for environment in environments
    }
    group_checkpoint_dir = summary_path.parent / "shards"
    group_checkpoint_context = {
        "model_id": model_id,
        "outer_test_fold": outer_fold,
        "seed": int(factorial_config["seed"]) + outer_fold,
        "config_sha256": sha256_file(config_path),
        "factorial_config_sha256": sha256_file(factorial_config_path),
        "factorial_result_sha256": sha256_file(factorial_result_path),
        "factorial_convergence_sha256": sha256_file(convergence_path),
        "manifest_sha256": manifest_sha,
        "activation_fingerprint": fingerprint,
        "activation_sha256": activation_sha256,
        "implementation_fingerprint": implementation["fingerprint"],
        "evaluation_environments": environments,
        "metric_names": [str(value) for value in config["metric_names"]],
    }
    arrays = fit_candidate_matrix(
        activations=activations,
        rows=rows,
        candidates=candidates,
        train_indices=train_indices,
        eval_indices=eval_indices,
        representation_positions=representation_positions,
        layer_positions=layer_positions,
        target=str(factorial_config["target"]),
        positive_label=str(factorial_config["positive_label"]),
        metric_names=[str(value) for value in config["metric_names"]],
        seed=int(factorial_config["seed"]) + outer_fold,
        candidate_jobs=int(config["candidate_jobs"]),
        native_threads_per_candidate=int(config["native_threads_per_candidate"]),
        numerical_stability=config["numerical_stability"],
        group_checkpoint_dir=group_checkpoint_dir,
        group_checkpoint_context=group_checkpoint_context,
    )
    enforce_numerical_stability_gate(
        arrays=arrays,
        policy=config["numerical_stability"],
    )
    environment_counts = [len(eval_indices[name]) for name in environments]
    replay = _selected_metric_replay(
        factorial_model=_factorial_model(factorial_result, model_id),
        outer_fold=outer_fold,
        candidates=candidates,
        environments=environments,
        metric_names=[str(value) for value in config["metric_names"]],
        metrics=arrays["metrics"],
        environment_counts=environment_counts,
    )
    replay_tolerance = int(
        config[
            "selected_metric_replay_max_hard_disagreements_per_candidate_environment"
        ]
    )
    if int(replay["max_hard_disagreement_count"]) > replay_tolerance:
        raise ValueError(
            "Selected-candidate outer metric replay exceeded the frozen tolerance: "
            f"{json.dumps(replay['worst_case'], sort_keys=True)}"
        )
    score_replay_tolerance = float(
        config["selected_metric_replay_max_score_metric_abs_difference"]
    )
    if float(replay["max_score_metric_absolute_difference"]) > score_replay_tolerance:
        raise ValueError(
            "Selected-candidate AUROC/AUPRC replay exceeded the frozen tolerance: "
            f"{json.dumps(replay['worst_score_case'], sort_keys=True)}"
        )
    atomic_savez(output_path, **arrays)
    summary = {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "model_id": model_id,
        "outer_test_fold": outer_fold,
        "candidate_count": len(candidates),
        "candidates": [candidate_identity(row) for row in candidates],
        "candidate_ids": [candidate_id(row) for row in candidates],
        "evaluation_environments": environments,
        "environment_counts": environment_counts,
        "metric_names": [str(value) for value in config["metric_names"]],
        "scope_aggregation": str(config["scope_aggregation"]),
        "prediction_shape": list(arrays["y_pred"].shape),
        "score_shape": list(arrays["scores"].shape),
        "score_storage_dtype": str(arrays["scores"].dtype),
        "metric_computation_score_dtype": str(arrays["scores"].dtype),
        "metric_shape": list(arrays["metrics"].shape),
        "output_npz": str(output_path),
        "output_npz_sha256": sha256_file(output_path),
        "selected_metric_replay": replay,
        "selected_metric_replay_tolerance": replay_tolerance,
        "selected_score_metric_replay_tolerance": score_replay_tolerance,
        "numerical_stability": {
            "stable_candidate_count": int(np.sum(arrays["numerical_stable"])),
            "unstable_candidate_count": int(
                len(candidates) - np.sum(arrays["numerical_stable"])
            ),
            "minimum_prediction_agreement": float(
                np.min(arrays["minimum_prediction_agreement"])
            ),
            "maximum_environment_accuracy_difference": float(
                np.max(arrays["maximum_environment_accuracy_difference"])
            ),
            "maximum_environment_auroc_difference": float(
                np.max(arrays["maximum_environment_auroc_difference"])
            ),
            "policy": dict(config["numerical_stability"]),
        },
        "runtime_seconds": time.monotonic() - started,
        "peak_rss_raw": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "peak_rss_platform": platform.system(),
        "candidate_jobs": int(config["candidate_jobs"]),
        "native_threads_per_candidate": int(config["native_threads_per_candidate"]),
        "group_checkpoint_dir": str(group_checkpoint_dir),
        "group_checkpoint_count": len(
            {
                (str(candidate["representation"]), int(candidate["layer"]))
                for candidate in candidates
            }
        ),
        "threadpool_info": threadpool_info(),
        "activation_fingerprint": fingerprint,
        "activation_summary": activation_summary,
        "provenance": {
            "config": str(config_path),
            "config_sha256": sha256_file(config_path),
            "factorial_config_sha256": sha256_file(factorial_config_path),
            "factorial_result_sha256": sha256_file(factorial_result_path),
            "factorial_convergence_sha256": sha256_file(convergence_path),
            "manifest_sha256": manifest_sha,
            "activation_sha256": activation_sha256,
            "implementation": implementation,
        },
        "claim_boundary": str(config["claim_boundary"]),
    }
    write_json_atomic(summary, summary_path)
    return summary


def validate_checkpoint(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    base_dir: Path,
    model_id: str,
    outer_fold: int,
    output_path: Path,
    summary_path: Path,
) -> Mapping[str, Any]:
    implementation = implementation_provenance(base_dir=base_dir, config=config)
    summary = read_json(summary_path)
    if (
        str(summary.get("protocol")) != PROTOCOL
        or int(summary.get("schema_version", -1)) != SCHEMA_VERSION
        or summary.get("status") != "complete"
    ):
        raise ValueError(f"Invalid Phase 44 checkpoint protocol/status: {summary_path}")
    if str(summary.get("model_id")) != model_id:
        raise ValueError(f"Checkpoint model mismatch: {summary_path}")
    if int(summary.get("outer_test_fold", -1)) != outer_fold:
        raise ValueError(f"Checkpoint fold mismatch: {summary_path}")
    expected_count = int(config["eligible_candidate_count_per_model_fold"][model_id])
    if int(summary.get("candidate_count", -1)) != expected_count:
        raise ValueError(f"Checkpoint candidate count mismatch: {summary_path}")
    if str(summary.get("output_npz_sha256")) != sha256_file(output_path):
        raise ValueError(f"Checkpoint NPZ hash mismatch: {summary_path}")
    factorial_config_path = resolve_path(base_dir, str(config["factorial_config"]))
    factorial_result_path = resolve_path(base_dir, str(config["source_factorial"]))
    convergence_path = resolve_path(
        base_dir,
        str(config["source_factorial_convergence"]),
    )
    factorial_config = read_json(factorial_config_path)
    model_spec = _model_spec(factorial_config, model_id)
    activation_path = resolve_path(base_dir, str(model_spec["activations"]))
    activation_sha256 = sha256_file(activation_path)
    expected_activation_sha256 = str(config["expected_activation_sha256"][model_id])
    if activation_sha256 != expected_activation_sha256:
        raise ValueError(f"Checkpoint activation SHA-256 mismatch: {summary_path}")
    manifest_path = resolve_path(base_dir, str(factorial_config["template_manifest"]))
    validate_frozen_sources(
        config=config,
        factorial_config_path=factorial_config_path,
        factorial_result_path=factorial_result_path,
        convergence_path=convergence_path,
        manifest_path=manifest_path,
    )
    expected_hashes = {
        "config_sha256": sha256_file(config_path),
        "factorial_config_sha256": sha256_file(factorial_config_path),
        "factorial_result_sha256": sha256_file(factorial_result_path),
        "factorial_convergence_sha256": sha256_file(convergence_path),
        "manifest_sha256": sha256_file(manifest_path),
        "activation_sha256": activation_sha256,
    }
    provenance = summary.get("provenance", {})
    for field, expected in expected_hashes.items():
        if str(provenance.get(field)) != expected:
            raise ValueError(f"Checkpoint provenance mismatch for {field}: {summary_path}")
    if provenance.get("implementation") != implementation:
        raise ValueError(f"Checkpoint implementation provenance mismatch: {summary_path}")
    factorial_result = read_json(factorial_result_path)
    convergence_result = read_json(convergence_path)
    landscapes = eligible_landscapes(
        config=config,
        factorial_result=factorial_result,
        convergence_result=convergence_result,
    )
    matches = [
        row
        for row in landscapes
        if str(row["model_id"]) == model_id
        and int(row["outer_test_fold"]) == outer_fold
    ]
    if len(matches) != 1:
        raise ValueError(f"Checkpoint source landscape mismatch: {summary_path}")
    expected_candidates = matches[0]["candidates"]
    expected_candidate_ids = [candidate_id(row) for row in expected_candidates]
    if [candidate_key(row) for row in summary["candidates"]] != [
        candidate_key(row) for row in expected_candidates
    ]:
        raise ValueError(f"Checkpoint ordered candidate identities mismatch: {summary_path}")
    if [str(value) for value in summary["candidate_ids"]] != expected_candidate_ids:
        raise ValueError(f"Checkpoint summary candidate IDs mismatch: {summary_path}")
    rows = read_jsonl(manifest_path)
    _, template_metadata = validate_template_protocol(
        rows,
        id_template=str(factorial_config["id_template"]),
        shift_validation_templates=[
            str(value) for value in factorial_config["shift_validation_templates"]
        ],
    )
    validate_scope_protocol(config, template_metadata)
    environments = [str(value) for value in config["evaluation_environments"]]
    eval_indices = {
        environment: indices_for_template_folds(
            rows,
            template_id=environment,
            folds=[outer_fold],
        )
        for environment in environments
    }
    expected_indices = np.concatenate([eval_indices[value] for value in environments])
    expected_offsets = np.asarray(
        [0]
        + list(
            np.cumsum([len(eval_indices[value]) for value in environments], dtype=np.int64)
        ),
        dtype=np.int64,
    )
    expected_truth = labels_for(
        rows,
        expected_indices,
        str(factorial_config["target"]),
    )
    positive_label = str(factorial_config["positive_label"])
    expected_truth_encoded = np.asarray(
        [str(value) == positive_label for value in expected_truth.tolist()],
        dtype=np.uint8,
    )
    expected_environment_counts = [len(eval_indices[value]) for value in environments]
    if [int(value) for value in summary["environment_counts"]] != expected_environment_counts:
        raise ValueError(f"Checkpoint environment counts mismatch: {summary_path}")
    expected_fingerprint = str(config["expected_activation_fingerprints"][model_id])
    if str(summary.get("activation_fingerprint")) != expected_fingerprint:
        raise ValueError(f"Checkpoint activation fingerprint mismatch: {summary_path}")
    with np.load(output_path, allow_pickle=False) as arrays:
        candidate_ids = arrays["candidate_ids"].astype(str).tolist()
        observed_environments = arrays["environment_ids"].astype(str).tolist()
        metric_names = arrays["metric_names"].astype(str).tolist()
        expected_rows = int(sum(int(value) for value in summary["environment_counts"]))
        if candidate_ids != expected_candidate_ids:
            raise ValueError(f"Checkpoint candidate IDs mismatch: {summary_path}")
        if observed_environments != environments:
            raise ValueError(f"Checkpoint environments mismatch: {summary_path}")
        if metric_names != [str(value) for value in config["metric_names"]]:
            raise ValueError(f"Checkpoint metric names mismatch: {summary_path}")
        if arrays["scores"].shape != (expected_count, expected_rows):
            raise ValueError(f"Checkpoint score shape mismatch: {summary_path}")
        if arrays["y_pred"].shape != (expected_count, expected_rows):
            raise ValueError(f"Checkpoint prediction shape mismatch: {summary_path}")
        if arrays["metrics"].shape != (
            expected_count,
            len(observed_environments),
            len(metric_names),
        ):
            raise ValueError(f"Checkpoint metric shape mismatch: {summary_path}")
        if not np.array_equal(arrays["row_indices"], expected_indices.astype(np.int32)):
            raise ValueError(f"Checkpoint row indices mismatch: {summary_path}")
        if not np.array_equal(
            arrays["environment_offsets"],
            expected_offsets,
        ):
            raise ValueError(f"Checkpoint environment offsets mismatch: {summary_path}")
        if not np.array_equal(
            arrays["y_true"],
            expected_truth_encoded,
        ):
            raise ValueError(f"Checkpoint labels mismatch: {summary_path}")
        if not set(np.unique(arrays["y_pred"]).tolist()).issubset({0, 1}):
            raise ValueError(f"Checkpoint predictions are not binary: {summary_path}")
        if not np.isfinite(arrays["scores"]).all():
            raise ValueError(f"Checkpoint scores are nonfinite: {summary_path}")
        if not np.isfinite(arrays["metrics"]).all():
            raise ValueError(f"Checkpoint metrics are nonfinite: {summary_path}")
        stability_fields = (
            "canonical_converged",
            "robust_converged",
            "numerical_stable",
            "minimum_prediction_agreement",
            "maximum_environment_accuracy_difference",
            "maximum_environment_auroc_difference",
        )
        for field in stability_fields:
            if arrays[field].shape != (expected_count,):
                raise ValueError(f"Checkpoint stability shape mismatch for {field}")
            if not np.isfinite(arrays[field]).all():
                raise ValueError(f"Checkpoint stability values are nonfinite for {field}")
        for field in ("canonical_converged", "robust_converged", "numerical_stable"):
            if not set(np.unique(arrays[field]).tolist()).issubset({0, 1}):
                raise ValueError(f"Checkpoint stability flag is not binary for {field}")
        enforce_numerical_stability_gate(
            arrays=arrays,
            policy=config["numerical_stability"],
        )
        stable_count = int(np.sum(arrays["numerical_stable"]))
        if stable_count != int(summary["numerical_stability"]["stable_candidate_count"]):
            raise ValueError(f"Checkpoint stable-candidate count mismatch: {summary_path}")
        replay = _selected_metric_replay(
            factorial_model=_factorial_model(factorial_result, model_id),
            outer_fold=outer_fold,
            candidates=expected_candidates,
            environments=environments,
            metric_names=metric_names,
            metrics=np.asarray(arrays["metrics"], dtype=np.float64),
            environment_counts=expected_environment_counts,
        )
        for field in (
            "selected_candidate_ids",
            "comparison_count",
            "max_hard_disagreement_count",
            "max_score_metric_absolute_difference",
        ):
            if replay[field] != summary["selected_metric_replay"][field]:
                raise ValueError(f"Checkpoint replay mismatch for {field}: {summary_path}")
    if int(summary["selected_metric_replay"]["max_hard_disagreement_count"]) > int(
        config[
            "selected_metric_replay_max_hard_disagreements_per_candidate_environment"
        ]
    ):
        raise ValueError(f"Checkpoint replay gate failed: {summary_path}")
    if float(
        summary["selected_metric_replay"]["max_score_metric_absolute_difference"]
    ) > float(config["selected_metric_replay_max_score_metric_abs_difference"]):
        raise ValueError(f"Checkpoint score-metric replay gate failed: {summary_path}")
    return summary


def _cluster_interval(
    values: Sequence[float],
    clusters: Sequence[int],
    *,
    samples: int,
    seed: int,
) -> List[float]:
    grouped: Dict[int, List[float]] = {}
    for value, cluster in zip(values, clusters):
        grouped.setdefault(int(cluster), []).append(float(value))
    keys = sorted(grouped)
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        estimates[index] = np.mean(
            [value for cluster in sampled for value in grouped[int(cluster)]]
        )
    return [float(value) for value in np.quantile(estimates, [0.025, 0.975])]


def _outer_events(
    *,
    config: Mapping[str, Any],
    factorial_result: Mapping[str, Any],
    convergence_result: Mapping[str, Any],
    checkpoints: Mapping[Tuple[str, int], Tuple[Mapping[str, Any], Path]],
) -> List[Dict[str, Any]]:
    landscapes = eligible_landscapes(
        config=config,
        factorial_result=factorial_result,
        convergence_result=convergence_result,
    )
    selection_events = loeo_selection_audit(
        landscapes,
        environments=[str(value) for value in config["selection_environments"]],
        id_environment=str(config["id_environment"]),
        lcb_gamma=1.0,
    )
    output: List[Dict[str, Any]] = []
    by_cell: Dict[Tuple[str, int], List[Mapping[str, Any]]] = {}
    for row in selection_events:
        by_cell.setdefault(
            (str(row["model_id"]), int(row["outer_test_fold"])), []
        ).append(row)
    for cell, rows in by_cell.items():
        summary, npz_path = checkpoints[cell]
        with np.load(npz_path, allow_pickle=False) as arrays:
            candidate_ids = arrays["candidate_ids"].astype(str).tolist()
            candidate_positions = {
                value: index for index, value in enumerate(candidate_ids)
            }
            environment_positions = {
                value: index
                for index, value in enumerate(arrays["environment_ids"].astype(str).tolist())
            }
            metric_positions = {
                value: index
                for index, value in enumerate(arrays["metric_names"].astype(str).tolist())
            }
            metrics = np.asarray(arrays["metrics"], dtype=np.float64)
            stable = np.asarray(arrays["numerical_stable"], dtype=bool)
            if not np.all(stable):
                raise ValueError(f"Incomplete numerical-stability gate for {cell}")
            identity_to_id = {
                candidate_key(candidate): value
                for candidate, value in zip(summary["candidates"], candidate_ids)
            }
            for event in rows:
                heldout = str(event["heldout_environment"])
                scope = [str(value) for value in config["heldout_test_scopes"][heldout]]
                environment_indices = [environment_positions[value] for value in scope]
                selected_id = identity_to_id[candidate_key(event["selected_candidate"])]
                id_event = next(
                    row
                    for row in rows
                    if str(row["heldout_environment"]) == heldout
                    and str(row["selector"]) == "id_only"
                )
                id_id = identity_to_id[candidate_key(id_event["selected_candidate"])]
                for metric_name in PRIMARY_METRICS:
                    metric_index = metric_positions[metric_name]
                    values = np.mean(
                        metrics[:, environment_indices, metric_index],
                        axis=1,
                    )
                    if not np.isfinite(values).all():
                        raise ValueError(f"Nonfinite outer metrics for {cell}/{metric_name}")
                    selected_position = candidate_positions[selected_id]
                    id_position = candidate_positions[id_id]
                    selected_score = float(values[selected_position])
                    id_score = float(values[id_position])
                    oracle_score = float(np.max(values))
                    output.append(
                        {
                            "model_id": cell[0],
                            "outer_test_fold": cell[1],
                            "heldout_development_environment": heldout,
                            "outer_test_scope": scope,
                            "selector": str(event["selector"]),
                            "metric": metric_name,
                            "selected_candidate_id": selected_id,
                            "selected_score": selected_score,
                            "id_selected_score": id_score,
                            "outer_oracle_score": oracle_score,
                            "stable_candidate_count": int(np.sum(stable)),
                            "outer_oracle_regret": oracle_score - selected_score,
                            "delta_vs_id": selected_score - id_score,
                        }
                    )
    return output


def _summarize_outer_events(
    events: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    models = sorted({str(row["model_id"]) for row in events})
    selectors = sorted({str(row["selector"]) for row in events})
    metrics = sorted({str(row["metric"]) for row in events})
    for model_id in ["all", *models]:
        for selector in selectors:
            for metric in metrics:
                rows = [
                    row
                    for row in events
                    if str(row["selector"]) == selector
                    and str(row["metric"]) == metric
                    and (model_id == "all" or str(row["model_id"]) == model_id)
                ]
                regrets = [float(row["outer_oracle_regret"]) for row in rows]
                deltas = [float(row["delta_vs_id"]) for row in rows]
                folds = [int(row["outer_test_fold"]) for row in rows]
                output.append(
                    {
                        "model_id": model_id,
                        "selector": selector,
                        "metric": metric,
                        "event_count": len(rows),
                        "mean_selected_score": float(
                            np.mean([float(row["selected_score"]) for row in rows])
                        ),
                        "mean_outer_oracle_regret": float(np.mean(regrets)),
                        "outer_oracle_regret_conditional_95ci": _cluster_interval(
                            regrets,
                            folds,
                            samples=bootstrap_samples,
                            seed=seed + len(output) * 2,
                        ),
                        "mean_delta_vs_id": float(np.mean(deltas)),
                        "delta_vs_id_conditional_95ci": _cluster_interval(
                            deltas,
                            folds,
                            samples=bootstrap_samples,
                            seed=seed + len(output) * 2 + 1,
                        ),
                    }
                )
    return output


def aggregate(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    base_dir: Path,
    summary_dir: Path,
    output_json: Path,
    report_md: Path,
) -> Dict[str, Any]:
    checkpoints: Dict[Tuple[str, int], Tuple[Mapping[str, Any], Path]] = {}
    for model_id in [str(value) for value in config["models"]]:
        for fold in [int(value) for value in config["outer_folds"]]:
            summary_path = summary_dir / f"{model_id}_fold{fold}.summary.json"
            raw = read_json(summary_path)
            npz_path = resolve_path(base_dir, str(raw["output_npz"]))
            summary = validate_checkpoint(
                config=config,
                config_path=config_path,
                base_dir=base_dir,
                model_id=model_id,
                outer_fold=fold,
                output_path=npz_path,
                summary_path=summary_path,
            )
            checkpoints[(model_id, fold)] = (summary, npz_path)
    factorial_result_path = resolve_path(base_dir, str(config["source_factorial"]))
    convergence_path = resolve_path(
        base_dir,
        str(config["source_factorial_convergence"]),
    )
    factorial_result = read_json(factorial_result_path)
    convergence_result = read_json(convergence_path)
    events = _outer_events(
        config=config,
        factorial_result=factorial_result,
        convergence_result=convergence_result,
        checkpoints=checkpoints,
    )
    summary = _summarize_outer_events(
        events,
        bootstrap_samples=int(config["bootstrap_samples"]),
        seed=int(config["seed"]),
    )
    result = {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "checkpoint_count": len(checkpoints),
        "candidate_refit_count": sum(
            int(row[0]["candidate_count"]) for row in checkpoints.values()
        ),
        "outer_events": events,
        "outer_summary": summary,
        "scope_aggregation": str(config["scope_aggregation"]),
        "numerical_stability_by_checkpoint": [
            {
                "model_id": cell[0],
                "outer_test_fold": cell[1],
                **dict(value[0]["numerical_stability"]),
            }
            for cell, value in sorted(checkpoints.items())
        ],
        "provenance": {
            "config": str(config_path),
            "config_sha256": sha256_file(config_path),
            "factorial_result_sha256": sha256_file(factorial_result_path),
            "factorial_convergence_sha256": sha256_file(convergence_path),
        },
        "claim_boundary": str(config["claim_boundary"]),
    }
    write_json_atomic(result, output_json)
    lines = [
        "# Phase 44 FEVER All-Candidate Outer-Test Refit",
        "",
        f"Status: **{result['status']}**. {result['claim_boundary']}.",
        "",
        f"- Checkpoints: {result['checkpoint_count']}",
        f"- Candidate refits: {result['candidate_refit_count']}",
        "",
        "| model | selector | metric | mean score | mean oracle regret | "
        "delta vs ID (conditional 95% CI) |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for row in summary:
        if row["model_id"] != "all":
            continue
        interval = row["delta_vs_id_conditional_95ci"]
        lines.append(
            f"| {row['model_id']} | {row['selector']} | {row['metric']} | "
            f"{row['mean_selected_score']:.4f} | "
            f"{row['mean_outer_oracle_regret']:.4f} | "
            f"{row['mean_delta_vs_id']:+.4f} "
            f"([{interval[0]:+.4f}, {interval[1]:+.4f}]) |"
        )
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-dir", default=".")
    subparsers = parser.add_subparsers(dest="command", required=True)
    export_parser = subparsers.add_parser("export")
    export_parser.add_argument("--model-id", required=True)
    export_parser.add_argument("--outer-fold", type=int, required=True)
    export_parser.add_argument("--output-npz", required=True)
    export_parser.add_argument("--summary-output", required=True)
    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("--model-id", required=True)
    validate_parser.add_argument("--outer-fold", type=int, required=True)
    validate_parser.add_argument("--output-npz", required=True)
    validate_parser.add_argument("--summary", required=True)
    aggregate_parser = subparsers.add_parser("aggregate")
    aggregate_parser.add_argument("--summary-dir", required=True)
    aggregate_parser.add_argument("--output-json", required=True)
    aggregate_parser.add_argument("--report-md", required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    config_path = Path(args.config)
    config = read_json(config_path)
    if str(config.get("protocol")) != PROTOCOL:
        raise ValueError(f"Unexpected Phase 44 protocol: {config.get('protocol')}")
    base_dir = Path(args.base_dir)
    if args.command == "export":
        summary_path = Path(args.summary_output)
        lock_path = summary_path.with_suffix(summary_path.suffix + ".lock")
        with exclusive_fold_lock(lock_path):
            summary = export_fold(
                config=config,
                config_path=config_path,
                base_dir=base_dir,
                model_id=str(args.model_id),
                outer_fold=int(args.outer_fold),
                output_path=Path(args.output_npz),
                summary_path=summary_path,
            )
        print(json.dumps(summary, sort_keys=True))
    elif args.command == "validate":
        summary = validate_checkpoint(
            config=config,
            config_path=config_path,
            base_dir=base_dir,
            model_id=str(args.model_id),
            outer_fold=int(args.outer_fold),
            output_path=Path(args.output_npz),
            summary_path=Path(args.summary),
        )
        print(json.dumps(summary, sort_keys=True))
    elif args.command == "aggregate":
        result = aggregate(
            config=config,
            config_path=config_path,
            base_dir=base_dir,
            summary_dir=Path(args.summary_dir),
            output_json=Path(args.output_json),
            report_md=Path(args.report_md),
        )
        print(json.dumps(result, sort_keys=True))
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
