"""Targeted locked-test refits for frozen Phase 42 FEVER selectors."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from threadpoolctl import threadpool_info

from probe_hygiene.fever_all_candidate_outer_refit import (
    CANDIDATE_ARRAY_FIELDS,
    SHARED_ARRAY_FIELDS,
    _cluster_interval,
    _factorial_model,
    _metric_array,
    _model_spec,
    candidate_id,
    candidate_identity,
    candidate_key,
    eligible_landscapes,
    enforce_numerical_stability_gate,
    exclusive_fold_lock,
    fit_candidate_matrix,
    implementation_provenance,
    validate_frozen_sources,
    validate_scope_protocol,
)
from probe_hygiene.fever_factorial_audit import (
    load_factorial_activations,
    resolve_path,
    validate_template_protocol,
)
from probe_hygiene.fever_nested_selection import write_json_atomic
from probe_hygiene.fever_selection_transport import loeo_selection_audit, read_json, sha256_file
from probe_hygiene.probe import labels_for, read_jsonl
from probe_hygiene.validated_config_audit import indices_for_template_folds

PROTOCOL = "phase47_fever_targeted_outer_refit_v1"
SCHEMA_VERSION = 1


def _validate_expected_implementation_fingerprint(config: Mapping[str, Any]) -> None:
    value = str(config.get("expected_implementation_fingerprint", ""))
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError("Expected implementation fingerprint must be 64 lowercase hex digits")


def _validate_ordered_candidates(
    summary: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]]
) -> None:
    if [candidate_key(value) for value in summary.get("candidates", [])] != [
        candidate_key(value) for value in candidates
    ]:
        raise ValueError("Targeted checkpoint ordered candidate identities mismatch")


def _expected_cell_count(
    config: Mapping[str, Any],
    model_id: str,
    outer_fold: int,
) -> int:
    key = f"{model_id}:fold{outer_fold}"
    return int(config["expected_target_candidate_count_by_cell"][key])


def _phase42_event_signature(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "model_id": str(row["model_id"]),
        "outer_test_fold": int(row["outer_test_fold"]),
        "heldout_environment": str(row["heldout_environment"]),
        "available_environments": [str(value) for value in row["available_environments"]],
        "selector": str(row["selector"]),
        "selected_candidate": candidate_identity(row["selected_candidate"]),
        "oracle_candidate": candidate_identity(row["oracle_candidate"]),
        "source_objective": float(row["source_objective"]),
        "heldout_accuracy": float(row["heldout_accuracy"]),
    }


def _phase42_signature_sha256(events: Sequence[Mapping[str, Any]]) -> str:
    payload = [_phase42_event_signature(row) for row in events]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_phase42_semantics(
    *,
    config: Mapping[str, Any],
    source: Mapping[str, Any],
    factorial_result: Mapping[str, Any],
    convergence_result: Mapping[str, Any],
) -> Dict[str, Any]:
    provenance = source.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Phase 42 source has no provenance object")
    expected_provenance = {
        "config_sha256": str(config["expected_phase42_config_sha256"]),
        "factorial_sha256": str(config["expected_factorial_sha256"]),
        "factorial_convergence_sha256": str(
            config["expected_factorial_convergence_sha256"]
        ),
    }
    for field, expected in expected_provenance.items():
        if str(provenance.get(field)) != expected:
            raise ValueError(f"Phase 42 provenance mismatch for {field}")
    landscapes = eligible_landscapes(
        config=config,
        factorial_result=factorial_result,
        convergence_result=convergence_result,
    )
    replayed = loeo_selection_audit(
        landscapes,
        environments=[str(value) for value in config["selection_environments"]],
        id_environment=str(config["id_environment"]),
        lcb_gamma=float(config["phase42_lcb_gamma"]),
    )
    observed = source.get("loeo_events")
    if not isinstance(observed, list):
        raise ValueError("Phase 42 source has no LOEO event list")
    expected_count = int(config["expected_phase42_event_count"])
    if len(observed) != expected_count or len(replayed) != expected_count:
        raise ValueError(
            f"Phase 42 event-count mismatch: source={len(observed)}, replay={len(replayed)}"
        )
    observed_signature = [_phase42_event_signature(row) for row in observed]
    replayed_signature = [_phase42_event_signature(row) for row in replayed]
    if observed_signature != replayed_signature:
        raise ValueError("Phase 42 selector replay mismatch")
    signature_sha256 = _phase42_signature_sha256(observed)
    if signature_sha256 != str(config["expected_phase42_event_signature_sha256"]):
        raise ValueError("Phase 42 event-signature hash mismatch")
    return {
        "event_count": len(observed),
        "event_signature_sha256": signature_sha256,
        "selector_replay_exact": True,
    }


def _source_phase42(
    config: Mapping[str, Any],
    base_dir: Path,
    *,
    factorial_result: Optional[Mapping[str, Any]] = None,
    convergence_result: Optional[Mapping[str, Any]] = None,
) -> Mapping[str, Any]:
    path = resolve_path(base_dir, str(config["source_phase42_selection_transport"]))
    observed = sha256_file(path)
    expected = str(config["expected_phase42_selection_transport_sha256"])
    if observed != expected:
        raise ValueError(
            f"Phase 42 source hash mismatch: expected {expected}, got {observed}"
        )
    source = read_json(path)
    if str(source.get("protocol")) != str(config["expected_phase42_protocol"]):
        raise ValueError("Unexpected Phase 42 source protocol")
    if factorial_result is not None and convergence_result is not None:
        _validate_phase42_semantics(
            config=config,
            source=source,
            factorial_result=factorial_result,
            convergence_result=convergence_result,
        )
    return source


def target_candidates_and_events(
    *,
    config: Mapping[str, Any],
    factorial_result: Mapping[str, Any],
    convergence_result: Mapping[str, Any],
    phase42_result: Mapping[str, Any],
    model_id: str,
    outer_fold: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    landscapes = eligible_landscapes(
        config=config,
        factorial_result=factorial_result,
        convergence_result=convergence_result,
    )
    cells = [
        row
        for row in landscapes
        if str(row["model_id"]) == model_id
        and int(row["outer_test_fold"]) == outer_fold
    ]
    if len(cells) != 1:
        raise ValueError(f"Expected one factorial landscape for {model_id}/fold-{outer_fold}")
    selectors = [str(value) for value in config["selectors"]]
    heldout_environments = [str(value) for value in config["heldout_development_environments"]]
    events = [
        dict(row)
        for row in phase42_result["loeo_events"]
        if str(row["model_id"]) == model_id
        and int(row["outer_test_fold"]) == outer_fold
        and str(row["selector"]) in selectors
    ]
    observed_pairs = [(str(row["selector"]), str(row["heldout_environment"])) for row in events]
    expected_pairs = [
        (selector, environment)
        for selector in selectors
        for environment in heldout_environments
    ]
    if sorted(observed_pairs) != sorted(expected_pairs):
        raise ValueError(f"Phase 42 event coverage mismatch for {model_id}/fold-{outer_fold}")
    selected_keys = {candidate_key(row["selected_candidate"]) for row in events}
    candidates = [
        candidate_identity(candidate)
        for candidate in cells[0]["candidates"]
        if candidate_key(candidate) in selected_keys
    ]
    observed_keys = {candidate_key(row) for row in candidates}
    if observed_keys != selected_keys:
        raise ValueError(f"Target candidate is absent from the eligible grid for {model_id}")
    expected_count = _expected_cell_count(config, model_id, outer_fold)
    if len(candidates) != expected_count:
        raise ValueError(
            f"Target candidate count mismatch for {model_id}/fold-{outer_fold}: "
            f"expected {expected_count}, got {len(candidates)}"
        )
    return candidates, events


def replay_reference_candidates(
    *,
    config: Mapping[str, Any],
    factorial_model: Mapping[str, Any],
    model_id: str,
    outer_fold: int,
    candidates: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    environments = [str(value) for value in config["replay_environments"]]
    available_pairs = {
        (candidate_key(row), str(row["eval_template"]))
        for row in factorial_model["fold_metrics"]
        if int(row["outer_test_fold"]) == outer_fold
    }
    references = [
        candidate_identity(candidate)
        for candidate in candidates
        if all(
            (candidate_key(candidate), environment) in available_pairs
            for environment in environments
        )
    ]
    reference_keys = {candidate_key(candidate) for candidate in references}
    missing_ids = [
        candidate_id(candidate)
        for candidate in candidates
        if candidate_key(candidate) not in reference_keys
    ]
    cell = f"{model_id}:fold{outer_fold}"
    expected_ids = [
        str(value)
        for value in config["expected_replay_reference_candidate_ids_by_cell"][cell]
    ]
    observed_ids = [candidate_id(candidate) for candidate in references]
    if observed_ids != expected_ids:
        raise ValueError(
            f"Replay-reference candidates changed for {cell}: "
            f"expected {expected_ids}, got {observed_ids}"
        )
    return references, missing_ids


def _target_metric_replay(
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
    environment_positions = {value: index for index, value in enumerate(environments)}
    metric_positions = {value: index for index, value in enumerate(metric_names)}
    rows_by_pair: Dict[Tuple[str, str], List[Mapping[str, Any]]] = {}
    for row in factorial_model["fold_metrics"]:
        key = candidate_key(row)
        environment = str(row["eval_template"])
        if (
            int(row["outer_test_fold"]) == outer_fold
            and key in candidate_positions
            and environment in environment_positions
        ):
            rows_by_pair.setdefault((key, environment), []).append(row)
    expected_pairs = {
        (candidate_key(candidate), environment)
        for candidate in candidates
        for environment in environments
    }
    if set(rows_by_pair) != expected_pairs:
        missing = sorted(expected_pairs - set(rows_by_pair))
        extra = sorted(set(rows_by_pair) - expected_pairs)
        raise ValueError(
            f"Target replay coverage mismatch: missing={missing[:3]}, extra={extra[:3]}"
        )
    comparisons: List[Dict[str, Any]] = []
    for (key, environment), source_rows in sorted(rows_by_pair.items()):
        candidate_position = candidate_positions[key]
        environment_position = environment_positions[environment]
        count = int(environment_counts[environment_position])
        source = source_rows[0]
        for field in ("n", "accuracy", "auroc", "auprc"):
            values = {float(row[field]) for row in source_rows}
            if len(values) != 1:
                raise ValueError(f"Inconsistent replay rows for {key}/{environment}/{field}")
        if int(source["n"]) != count:
            raise ValueError(f"Target replay row-count mismatch for {key}/{environment}")
        observed_accuracy = float(
            metrics[candidate_position, environment_position, metric_positions["accuracy"]]
        )
        observed_correct = int(round(observed_accuracy * count))
        expected_correct = int(round(float(source["accuracy"]) * count))
        score_difference = max(
            abs(
                float(metrics[candidate_position, environment_position, metric_positions[field]])
                - float(source[field])
            )
            for field in ("auroc", "auprc")
        )
        comparisons.append(
            {
                "candidate_id": candidate_id(candidates[candidate_position]),
                "environment": environment,
                "hard_disagreement_count": abs(observed_correct - expected_correct),
                "max_score_metric_absolute_difference": score_difference,
            }
        )
    return {
        "reference_candidate_count": len(candidates),
        "reference_candidate_ids": [candidate_id(candidate) for candidate in candidates],
        "comparison_count": len(comparisons),
        "nonzero_hard_comparison_count": sum(
            int(row["hard_disagreement_count"]) > 0 for row in comparisons
        ),
        "max_hard_disagreement_count": max(
            int(row["hard_disagreement_count"]) for row in comparisons
        ),
        "max_score_metric_absolute_difference": max(
            float(row["max_score_metric_absolute_difference"]) for row in comparisons
        ),
        "worst_hard_case": max(
            comparisons,
            key=lambda row: int(row["hard_disagreement_count"]),
        ),
        "worst_score_case": max(
            comparisons,
            key=lambda row: float(row["max_score_metric_absolute_difference"]),
        ),
    }


def _load_protocol_inputs(
    *,
    config: Mapping[str, Any],
    base_dir: Path,
) -> Tuple[Path, Path, Path, Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    factorial_config_path = resolve_path(base_dir, str(config["factorial_config"]))
    factorial_result_path = resolve_path(base_dir, str(config["source_factorial"]))
    convergence_path = resolve_path(base_dir, str(config["source_factorial_convergence"]))
    validate_frozen_sources(
        config=config,
        factorial_config_path=factorial_config_path,
        factorial_result_path=factorial_result_path,
        convergence_path=convergence_path,
    )
    return (
        factorial_config_path,
        factorial_result_path,
        convergence_path,
        read_json(factorial_config_path),
        read_json(factorial_result_path),
        read_json(convergence_path),
    )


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
    _validate_expected_implementation_fingerprint(config)
    implementation = implementation_provenance(base_dir=base_dir, config=config)
    (
        factorial_config_path,
        factorial_result_path,
        convergence_path,
        factorial_config,
        factorial_result,
        convergence_result,
    ) = _load_protocol_inputs(config=config, base_dir=base_dir)
    phase42_result = _source_phase42(
        config,
        base_dir,
        factorial_result=factorial_result,
        convergence_result=convergence_result,
    )
    candidates, events = target_candidates_and_events(
        config=config,
        factorial_result=factorial_result,
        convergence_result=convergence_result,
        phase42_result=phase42_result,
        model_id=model_id,
        outer_fold=outer_fold,
    )
    manifest_path = resolve_path(base_dir, str(factorial_config["template_manifest"]))
    validate_frozen_sources(
        config=config,
        factorial_config_path=factorial_config_path,
        factorial_result_path=factorial_result_path,
        convergence_path=convergence_path,
        manifest_path=manifest_path,
    )
    rows = read_jsonl(manifest_path)
    manifest_sha256 = sha256_file(manifest_path)
    templates, template_metadata = validate_template_protocol(
        rows,
        id_template=str(factorial_config["id_template"]),
        shift_validation_templates=[
            str(value) for value in factorial_config["shift_validation_templates"]
        ],
    )
    environments = [str(value) for value in config["evaluation_environments"]]
    if set(templates) != set(environments) or len(templates) != len(environments):
        raise ValueError("Targeted evaluation environments do not match the manifest")
    validate_scope_protocol(config, template_metadata)
    model_spec = _model_spec(factorial_config, model_id)
    activation_path = resolve_path(base_dir, str(model_spec["activations"]))
    activation_sha256 = sha256_file(activation_path)
    expected_activation_sha256 = str(config["expected_activation_sha256"][model_id])
    if activation_sha256 != expected_activation_sha256:
        raise ValueError(f"Activation SHA-256 mismatch for {model_id}")
    activations, representation_positions, layer_positions, activation_summary, fingerprint = (
        load_factorial_activations(
            model_spec=model_spec,
            base_dir=base_dir,
            expected_rows=len(rows),
            expected_manifest_sha256=manifest_sha256,
        )
    )
    if fingerprint != str(config["expected_activation_fingerprints"][model_id]):
        raise ValueError(f"Activation fingerprint mismatch for {model_id}")
    all_folds = [int(value) for value in config["outer_folds"]]
    train_indices = indices_for_template_folds(
        rows,
        template_id=str(config["id_environment"]),
        folds=[value for value in all_folds if value != outer_fold],
    )
    eval_indices = {
        environment: indices_for_template_folds(
            rows,
            template_id=environment,
            folds=[outer_fold],
        )
        for environment in environments
    }
    context = {
        "protocol": PROTOCOL,
        "model_id": model_id,
        "outer_test_fold": outer_fold,
        "seed": int(factorial_config["seed"]) + outer_fold,
        "config_sha256": sha256_file(config_path),
        "factorial_config_sha256": sha256_file(factorial_config_path),
        "factorial_result_sha256": sha256_file(factorial_result_path),
        "factorial_convergence_sha256": sha256_file(convergence_path),
        "phase42_selection_transport_sha256": str(
            config["expected_phase42_selection_transport_sha256"]
        ),
        "manifest_sha256": manifest_sha256,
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
        group_checkpoint_dir=summary_path.parent / "shards",
        group_checkpoint_context=context,
        score_storage_dtype=str(config["score_storage_dtype"]),
    )
    enforce_numerical_stability_gate(
        arrays=arrays,
        policy=config["numerical_stability"],
    )
    replay_environments = [str(value) for value in config["replay_environments"]]
    replay_positions = [environments.index(value) for value in replay_environments]
    reference_candidates, missing_reference_ids = replay_reference_candidates(
        config=config,
        factorial_model=_factorial_model(factorial_result, model_id),
        model_id=model_id,
        outer_fold=outer_fold,
        candidates=candidates,
    )
    candidate_positions = {
        candidate_key(candidate): index for index, candidate in enumerate(candidates)
    }
    reference_positions = [
        candidate_positions[candidate_key(candidate)] for candidate in reference_candidates
    ]
    replay = _target_metric_replay(
        factorial_model=_factorial_model(factorial_result, model_id),
        outer_fold=outer_fold,
        candidates=reference_candidates,
        environments=replay_environments,
        metric_names=[str(value) for value in config["metric_names"]],
        metrics=arrays["metrics"][reference_positions][:, replay_positions, :],
        environment_counts=[len(eval_indices[value]) for value in replay_environments],
    )
    replay["missing_reference_candidate_ids"] = missing_reference_ids
    if int(replay["max_hard_disagreement_count"]) > int(
        config["metric_replay_max_hard_disagreements_per_candidate_environment"]
    ):
        raise ValueError(f"Target hard replay failed: {replay['worst_hard_case']}")
    if float(replay["max_score_metric_absolute_difference"]) > float(
        config["metric_replay_max_score_metric_abs_difference"]
    ):
        raise ValueError(f"Target score replay failed: {replay['worst_score_case']}")
    from probe_hygiene.fever_all_candidate_outer_refit import atomic_savez

    atomic_savez(output_path, **arrays)
    summary = {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "model_id": model_id,
        "outer_test_fold": outer_fold,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "candidate_ids": [candidate_id(value) for value in candidates],
        "selection_event_count": len(events),
        "selectors": [str(value) for value in config["selectors"]],
        "evaluation_environments": environments,
        "environment_counts": [len(eval_indices[value]) for value in environments],
        "metric_names": [str(value) for value in config["metric_names"]],
        "score_storage_dtype": str(arrays["scores"].dtype),
        "metric_computation_score_dtype": str(arrays["scores"].dtype),
        "output_npz": str(output_path),
        "output_npz_sha256": sha256_file(output_path),
        "metric_replay": replay,
        "numerical_stability": {
            "stable_candidate_count": int(np.sum(arrays["numerical_stable"])),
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
        "threadpool_info": threadpool_info(),
        "activation_summary": activation_summary,
        "provenance": {
            **context,
            "implementation": implementation,
        },
        "claim_boundary": str(config["claim_boundary"]),
    }
    write_json_atomic(summary, summary_path)
    return summary


def _validate_checkpoint_arrays(
    *,
    config: Mapping[str, Any],
    summary: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    candidates: Sequence[Mapping[str, Any]],
    environments: Sequence[str],
    expected_indices: np.ndarray,
    expected_offsets: np.ndarray,
    expected_truth: np.ndarray,
    train_labels: np.ndarray,
    positive_label: str,
) -> None:
    expected_fields = {
        "candidate_ids",
        *SHARED_ARRAY_FIELDS,
        *CANDIDATE_ARRAY_FIELDS,
    }
    if set(arrays) != expected_fields:
        raise ValueError(
            "Targeted checkpoint array-field mismatch: "
            f"missing={sorted(expected_fields - set(arrays))}, "
            f"extra={sorted(set(arrays) - expected_fields)}"
        )
    candidate_ids = [candidate_id(candidate) for candidate in candidates]
    metric_names = [str(value) for value in config["metric_names"]]
    expected_rows = len(expected_indices)
    candidate_count = len(candidates)
    environment_count = len(environments)
    metric_count = len(metric_names)
    expected_shapes = {
        "candidate_ids": (candidate_count,),
        "environment_ids": (environment_count,),
        "metric_names": (metric_count,),
        "row_indices": (expected_rows,),
        "environment_offsets": (environment_count + 1,),
        "y_true": (expected_rows,),
        "y_pred": (candidate_count, expected_rows),
        "scores": (candidate_count, expected_rows),
        "metrics": (candidate_count, environment_count, metric_count),
        "canonical_converged": (candidate_count,),
        "robust_converged": (candidate_count,),
        "numerical_stable": (candidate_count,),
        "minimum_prediction_agreement": (candidate_count,),
        "maximum_environment_accuracy_difference": (candidate_count,),
        "maximum_environment_auroc_difference": (candidate_count,),
    }
    for field, shape in expected_shapes.items():
        if arrays[field].shape != shape:
            raise ValueError(
                f"Targeted checkpoint shape mismatch for {field}: "
                f"expected {shape}, got {arrays[field].shape}"
            )
    if arrays["candidate_ids"].astype(str).tolist() != candidate_ids:
        raise ValueError("Targeted checkpoint array candidate mismatch")
    if arrays["environment_ids"].astype(str).tolist() != list(environments):
        raise ValueError("Targeted checkpoint environment mismatch")
    if arrays["metric_names"].astype(str).tolist() != metric_names:
        raise ValueError("Targeted checkpoint metric-axis mismatch")
    expected_score_dtype = np.dtype(str(config["score_storage_dtype"]))
    if arrays["scores"].dtype != expected_score_dtype:
        raise ValueError(
            "Targeted checkpoint score dtype mismatch: "
            f"expected {expected_score_dtype}, got {arrays['scores'].dtype}"
        )
    if str(summary.get("score_storage_dtype")) != str(expected_score_dtype):
        raise ValueError("Targeted checkpoint summary score dtype mismatch")
    if str(summary.get("metric_computation_score_dtype")) != str(expected_score_dtype):
        raise ValueError("Targeted checkpoint metric-computation dtype mismatch")
    if not np.array_equal(arrays["row_indices"], expected_indices.astype(np.int32)):
        raise ValueError("Targeted checkpoint row-index mismatch")
    if not np.array_equal(arrays["environment_offsets"], expected_offsets):
        raise ValueError("Targeted checkpoint offset mismatch")
    encoded_truth = np.asarray(
        [str(value) == positive_label for value in expected_truth], dtype=np.uint8
    )
    if not np.array_equal(arrays["y_true"], encoded_truth):
        raise ValueError("Targeted checkpoint label mismatch")
    for field in (
        "y_true",
        "y_pred",
        "canonical_converged",
        "robust_converged",
        "numerical_stable",
    ):
        if not set(np.unique(arrays[field]).tolist()).issubset({0, 1}):
            raise ValueError(f"Targeted checkpoint field is not binary: {field}")
    for field in (
        "scores",
        "metrics",
        "minimum_prediction_agreement",
        "maximum_environment_accuracy_difference",
        "maximum_environment_auroc_difference",
    ):
        if not np.isfinite(arrays[field]).all():
            raise ValueError(f"Targeted checkpoint field is nonfinite: {field}")
    expected_counts = [
        int(expected_offsets[index + 1] - expected_offsets[index])
        for index in range(environment_count)
    ]
    if [int(value) for value in summary.get("environment_counts", [])] != expected_counts:
        raise ValueError("Targeted checkpoint environment-count mismatch")
    if [str(value) for value in summary.get("evaluation_environments", [])] != list(
        environments
    ):
        raise ValueError("Targeted checkpoint summary environment mismatch")
    if [str(value) for value in summary.get("metric_names", [])] != metric_names:
        raise ValueError("Targeted checkpoint summary metric-axis mismatch")

    labels = sorted(
        {str(value) for value in train_labels.tolist()}
        | {str(value) for value in expected_truth.tolist()}
    )
    if len(labels) != 2 or positive_label not in labels:
        raise ValueError("Targeted checkpoint metric replay requires a binary target")
    negative_label = next(value for value in labels if value != positive_label)
    train_counts = Counter(str(value) for value in train_labels.tolist())
    tolerance = float(config["checkpoint_metric_recompute_atol"])
    for index in range(candidate_count):
        predicted_labels = np.where(
            arrays["y_pred"][index].astype(bool), positive_label, negative_label
        )
        recomputed = _metric_array(
            metric_names=metric_names,
            environments=environments,
            y_true=expected_truth,
            y_pred=predicted_labels,
            scores=np.asarray(arrays["scores"][index], dtype=np.float64),
            offsets=expected_offsets,
            train_counts=train_counts,
            positive_label=positive_label,
        )
        maximum_difference = float(
            np.max(
                np.abs(
                    np.asarray(arrays["metrics"][index], dtype=np.float64)
                    - np.asarray(recomputed, dtype=np.float64)
                )
            )
        )
        if maximum_difference > tolerance:
            raise ValueError(
                "Targeted checkpoint metric recomputation mismatch for "
                f"{candidate_ids[index]}: {maximum_difference} > {tolerance}"
            )

    numerical = summary.get("numerical_stability")
    if not isinstance(numerical, Mapping):
        raise ValueError("Targeted checkpoint has no numerical-stability summary")
    observed_numerical = {
        "stable_candidate_count": int(np.sum(arrays["numerical_stable"])),
        "minimum_prediction_agreement": float(
            np.min(arrays["minimum_prediction_agreement"])
        ),
        "maximum_environment_accuracy_difference": float(
            np.max(arrays["maximum_environment_accuracy_difference"])
        ),
        "maximum_environment_auroc_difference": float(
            np.max(arrays["maximum_environment_auroc_difference"])
        ),
    }
    for field, observed in observed_numerical.items():
        expected = numerical.get(field)
        if expected is None or not np.isclose(
            float(expected), float(observed), rtol=0.0, atol=1e-12
        ):
            raise ValueError(
                f"Targeted checkpoint numerical summary mismatch for {field}"
            )
    if numerical.get("policy") != dict(config["numerical_stability"]):
        raise ValueError("Targeted checkpoint numerical policy mismatch")
    enforce_numerical_stability_gate(
        arrays=arrays,
        policy=config["numerical_stability"],
    )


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
    _validate_expected_implementation_fingerprint(config)
    summary = read_json(summary_path)
    if (
        str(summary.get("protocol")) != PROTOCOL
        or int(summary.get("schema_version", -1)) != SCHEMA_VERSION
        or summary.get("status") != "complete"
    ):
        raise ValueError(f"Invalid targeted checkpoint: {summary_path}")
    if str(summary.get("model_id")) != model_id:
        raise ValueError(f"Targeted checkpoint model mismatch: {summary_path}")
    if int(summary.get("outer_test_fold", -1)) != outer_fold:
        raise ValueError(f"Targeted checkpoint fold mismatch: {summary_path}")
    if str(summary.get("output_npz_sha256")) != sha256_file(output_path):
        raise ValueError(f"Targeted checkpoint NPZ hash mismatch: {summary_path}")
    implementation = implementation_provenance(base_dir=base_dir, config=config)
    (
        factorial_config_path,
        factorial_result_path,
        convergence_path,
        factorial_config,
        factorial_result,
        convergence_result,
    ) = _load_protocol_inputs(config=config, base_dir=base_dir)
    phase42_result = _source_phase42(
        config,
        base_dir,
        factorial_result=factorial_result,
        convergence_result=convergence_result,
    )
    candidates, events = target_candidates_and_events(
        config=config,
        factorial_result=factorial_result,
        convergence_result=convergence_result,
        phase42_result=phase42_result,
        model_id=model_id,
        outer_fold=outer_fold,
    )
    expected_ids = [candidate_id(value) for value in candidates]
    if int(summary.get("candidate_count", -1)) != len(candidates):
        raise ValueError(f"Targeted checkpoint candidate-count mismatch: {summary_path}")
    _validate_ordered_candidates(summary, candidates)
    if [str(value) for value in summary.get("candidate_ids", [])] != expected_ids:
        raise ValueError(f"Targeted checkpoint candidate-ID mismatch: {summary_path}")
    if int(summary.get("selection_event_count", -1)) != len(events):
        raise ValueError(f"Targeted checkpoint event-count mismatch: {summary_path}")
    manifest_path = resolve_path(base_dir, str(factorial_config["template_manifest"]))
    validate_frozen_sources(
        config=config,
        factorial_config_path=factorial_config_path,
        factorial_result_path=factorial_result_path,
        convergence_path=convergence_path,
        manifest_path=manifest_path,
    )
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
    all_folds = [int(value) for value in config["outer_folds"]]
    train_indices = indices_for_template_folds(
        rows,
        template_id=str(config["id_environment"]),
        folds=[value for value in all_folds if value != outer_fold],
    )
    eval_indices = {
        environment: indices_for_template_folds(
            rows,
            template_id=environment,
            folds=[outer_fold],
        )
        for environment in environments
    }
    expected_indices = np.concatenate([eval_indices[value] for value in environments])
    offsets = np.asarray(
        [0]
        + list(
            np.cumsum([len(eval_indices[value]) for value in environments], dtype=np.int64)
        ),
        dtype=np.int64,
    )
    expected_labels = labels_for(rows, expected_indices, str(factorial_config["target"]))
    train_labels = labels_for(rows, train_indices, str(factorial_config["target"]))
    with np.load(output_path, allow_pickle=False) as raw:
        arrays = {field: np.asarray(raw[field]) for field in raw.files}
    _validate_checkpoint_arrays(
        config=config,
        summary=summary,
        arrays=arrays,
        candidates=candidates,
        environments=environments,
        expected_indices=expected_indices,
        expected_offsets=offsets,
        expected_truth=expected_labels,
        train_labels=train_labels,
        positive_label=str(factorial_config["positive_label"]),
    )
    provenance = summary.get("provenance", {})
    expected_provenance = {
        "config_sha256": sha256_file(config_path),
        "factorial_config_sha256": sha256_file(factorial_config_path),
        "factorial_result_sha256": sha256_file(factorial_result_path),
        "factorial_convergence_sha256": sha256_file(convergence_path),
        "phase42_selection_transport_sha256": str(
            config["expected_phase42_selection_transport_sha256"]
        ),
        "manifest_sha256": sha256_file(manifest_path),
        "implementation_fingerprint": implementation["fingerprint"],
    }
    for field, expected in expected_provenance.items():
        if str(provenance.get(field)) != expected:
            raise ValueError(f"Targeted checkpoint provenance mismatch for {field}")
    if provenance.get("implementation") != implementation:
        raise ValueError("Targeted checkpoint implementation mismatch")
    model_spec = _model_spec(factorial_config, model_id)
    activation_path = resolve_path(base_dir, str(model_spec["activations"]))
    activation_sha256 = sha256_file(activation_path)
    if activation_sha256 != str(config["expected_activation_sha256"][model_id]):
        raise ValueError(f"Targeted checkpoint activation hash mismatch: {summary_path}")
    if str(provenance.get("activation_sha256")) != activation_sha256:
        raise ValueError(f"Targeted checkpoint activation provenance mismatch: {summary_path}")
    replay_environments = [str(value) for value in config["replay_environments"]]
    replay_positions = [environments.index(value) for value in replay_environments]
    reference_candidates, missing_reference_ids = replay_reference_candidates(
        config=config,
        factorial_model=_factorial_model(factorial_result, model_id),
        model_id=model_id,
        outer_fold=outer_fold,
        candidates=candidates,
    )
    candidate_positions = {
        candidate_key(candidate): index for index, candidate in enumerate(candidates)
    }
    reference_positions = [
        candidate_positions[candidate_key(candidate)] for candidate in reference_candidates
    ]
    replay = _target_metric_replay(
        factorial_model=_factorial_model(factorial_result, model_id),
        outer_fold=outer_fold,
        candidates=reference_candidates,
        environments=replay_environments,
        metric_names=[str(value) for value in config["metric_names"]],
        metrics=arrays["metrics"][reference_positions][:, replay_positions, :],
        environment_counts=[len(eval_indices[value]) for value in replay_environments],
    )
    replay["missing_reference_candidate_ids"] = missing_reference_ids
    if replay != summary["metric_replay"]:
        raise ValueError(f"Targeted checkpoint replay mismatch: {summary_path}")
    if int(replay["max_hard_disagreement_count"]) > int(
        config["metric_replay_max_hard_disagreements_per_candidate_environment"]
    ):
        raise ValueError(f"Targeted checkpoint hard replay gate failed: {summary_path}")
    if float(replay["max_score_metric_absolute_difference"]) > float(
        config["metric_replay_max_score_metric_abs_difference"]
    ):
        raise ValueError(f"Targeted checkpoint score replay gate failed: {summary_path}")
    return summary


def _outer_events(
    *,
    config: Mapping[str, Any],
    factorial_result: Mapping[str, Any],
    convergence_result: Mapping[str, Any],
    phase42_result: Mapping[str, Any],
    checkpoints: Mapping[Tuple[str, int], Tuple[Mapping[str, Any], Path]],
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    selectors = {str(value) for value in config["selectors"]}
    for cell, (_, path) in sorted(checkpoints.items()):
        events = [
            row
            for row in phase42_result["loeo_events"]
            if str(row["model_id"]) == cell[0]
            and int(row["outer_test_fold"]) == cell[1]
            and str(row["selector"]) in selectors
        ]
        with np.load(path, allow_pickle=False) as raw:
            candidate_ids = raw["candidate_ids"].astype(str).tolist()
            candidate_positions = {value: index for index, value in enumerate(candidate_ids)}
            environment_positions = {
                value: index
                for index, value in enumerate(raw["environment_ids"].astype(str).tolist())
            }
            metric_positions = {
                value: index
                for index, value in enumerate(raw["metric_names"].astype(str).tolist())
            }
            metrics = np.asarray(raw["metrics"], dtype=np.float64)
        candidates, _ = target_candidates_and_events(
            config=config,
            factorial_result=factorial_result,
            convergence_result=convergence_result,
            phase42_result=phase42_result,
            model_id=cell[0],
            outer_fold=cell[1],
        )
        expected_ids = [candidate_id(candidate) for candidate in candidates]
        if candidate_ids != expected_ids:
            raise ValueError(f"Fresh candidate map mismatch for {cell[0]}/fold-{cell[1]}")
        identity_to_id = {
            candidate_key(candidate): candidate_id(candidate) for candidate in candidates
        }
        for event in events:
            heldout = str(event["heldout_environment"])
            scope = [str(value) for value in config["heldout_test_scopes"][heldout]]
            selected_id = identity_to_id[candidate_key(event["selected_candidate"])]
            id_event = next(
                row
                for row in events
                if str(row["heldout_environment"]) == heldout
                and str(row["selector"]) == "id_only"
            )
            id_id = identity_to_id[candidate_key(id_event["selected_candidate"])]
            environment_indices = [environment_positions[value] for value in scope]
            for metric in [str(value) for value in config["report_metrics"]]:
                metric_index = metric_positions[metric]
                selected_score = float(
                    np.mean(
                        metrics[
                            candidate_positions[selected_id],
                            environment_indices,
                            metric_index,
                        ]
                    )
                )
                id_score = float(
                    np.mean(
                        metrics[
                            candidate_positions[id_id],
                            environment_indices,
                            metric_index,
                        ]
                    )
                )
                output.append(
                    {
                        "model_id": cell[0],
                        "outer_test_fold": cell[1],
                        "heldout_development_environment": heldout,
                        "outer_test_scope": scope,
                        "selector": str(event["selector"]),
                        "metric": metric,
                        "selected_candidate_id": selected_id,
                        "id_selected_candidate_id": id_id,
                        "selected_score": selected_score,
                        "id_selected_score": id_score,
                        "delta_vs_id": selected_score - id_score,
                    }
                )
    return output


def summarize_events(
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
                deltas = [float(row["delta_vs_id"]) for row in rows]
                folds = [int(row["outer_test_fold"]) for row in rows]
                fold_means = {
                    fold: float(
                        np.mean(
                            [
                                float(row["delta_vs_id"])
                                for row in rows
                                if int(row["outer_test_fold"]) == fold
                            ]
                        )
                    )
                    for fold in sorted(set(folds))
                }
                output.append(
                    {
                        "model_id": model_id,
                        "selector": selector,
                        "metric": metric,
                        "event_count": len(rows),
                        "mean_selected_score": float(
                            np.mean([float(row["selected_score"]) for row in rows])
                        ),
                        "mean_id_selected_score": float(
                            np.mean([float(row["id_selected_score"]) for row in rows])
                        ),
                        "mean_delta_vs_id": float(np.mean(deltas)),
                        "delta_vs_id_conditional_95ci": _cluster_interval(
                            deltas,
                            folds,
                            samples=bootstrap_samples,
                            seed=seed + len(output),
                        ),
                        "positive_event_count": sum(value > 0.0 for value in deltas),
                        "positive_fold_count": sum(value > 0.0 for value in fold_means.values()),
                        "fold_count": len(fold_means),
                        "fold_mean_deltas": fold_means,
                    }
                )
    return output


def _success_gate(
    config: Mapping[str, Any],
    summary: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    selector = str(config["primary_success_gate"]["selector"])
    metric = str(config["primary_success_gate"]["metric"])
    rows = [
        row
        for row in summary
        if str(row["selector"]) == selector
        and str(row["metric"]) == metric
        and str(row["model_id"]) in {str(value) for value in config["models"]}
    ]
    checks = []
    for row in rows:
        lower = float(row["delta_vs_id_conditional_95ci"][0])
        checks.append(
            {
                "model_id": str(row["model_id"]),
                "mean_delta_vs_id": float(row["mean_delta_vs_id"]),
                "conditional_95ci_lower": lower,
                "passes": float(row["mean_delta_vs_id"]) > 0.0 and lower > 0.0,
            }
        )
    expected_models = {str(value) for value in config["models"]}
    observed_models = {str(row["model_id"]) for row in checks}
    return {
        "selector": selector,
        "metric": metric,
        "criterion": (
            "positive mean and positive fold-cluster bootstrap lower bound for every model"
        ),
        "model_checks": checks,
        "passes": observed_models == expected_models and all(row["passes"] for row in checks),
    }


def aggregate(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    base_dir: Path,
    summary_dir: Path,
    output_json: Path,
    report_md: Path,
) -> Dict[str, Any]:
    _validate_expected_implementation_fingerprint(config)
    checkpoints: Dict[Tuple[str, int], Tuple[Mapping[str, Any], Path]] = {}
    for model_id in [str(value) for value in config["models"]]:
        for fold in [int(value) for value in config["outer_folds"]]:
            summary_path = summary_dir / f"{model_id}_fold{fold}.summary.json"
            raw = read_json(summary_path)
            output_path = resolve_path(base_dir, str(raw["output_npz"]))
            summary = validate_checkpoint(
                config=config,
                config_path=config_path,
                base_dir=base_dir,
                model_id=model_id,
                outer_fold=fold,
                output_path=output_path,
                summary_path=summary_path,
            )
            checkpoints[(model_id, fold)] = (summary, output_path)
    replay_reference_count = sum(
        int(value[0]["metric_replay"]["reference_candidate_count"])
        for value in checkpoints.values()
    )
    replay_missing_count = sum(
        len(value[0]["metric_replay"]["missing_reference_candidate_ids"])
        for value in checkpoints.values()
    )
    replay_comparison_count = sum(
        int(value[0]["metric_replay"]["comparison_count"])
        for value in checkpoints.values()
    )
    expected_replay_totals = (
        int(config["expected_replay_reference_candidate_count"]),
        int(config["expected_replay_missing_candidate_count"]),
        int(config["expected_replay_comparison_count"]),
    )
    if (
        replay_reference_count,
        replay_missing_count,
        replay_comparison_count,
    ) != expected_replay_totals:
        raise ValueError("Aggregate replay-reference coverage mismatch")
    (
        _,
        _,
        _,
        _,
        factorial_result,
        convergence_result,
    ) = _load_protocol_inputs(config=config, base_dir=base_dir)
    phase42_result = _source_phase42(
        config,
        base_dir,
        factorial_result=factorial_result,
        convergence_result=convergence_result,
    )
    events = _outer_events(
        config=config,
        factorial_result=factorial_result,
        convergence_result=convergence_result,
        phase42_result=phase42_result,
        checkpoints=checkpoints,
    )
    summary = summarize_events(
        events,
        bootstrap_samples=int(config["bootstrap_samples"]),
        seed=int(config["seed"]),
    )
    gate = _success_gate(config, summary)
    result = {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "checkpoint_count": len(checkpoints),
        "candidate_refit_count": sum(
            int(value[0]["candidate_count"]) for value in checkpoints.values()
        ),
        "metric_replay_coverage": {
            "reference_candidate_count": replay_reference_count,
            "missing_reference_candidate_count": replay_missing_count,
            "comparison_count": replay_comparison_count,
        },
        "outer_events": events,
        "outer_summary": summary,
        "primary_success_gate": gate,
        "all_candidate_oracle_reported": False,
        "provenance": {
            "config": str(config_path),
            "config_sha256": sha256_file(config_path),
            "phase42_selection_transport_sha256": str(
                config["expected_phase42_selection_transport_sha256"]
            ),
        },
        "claim_boundary": str(config["claim_boundary"]),
    }
    write_json_atomic(result, output_json)
    lines = [
        "# Phase 47 FEVER Targeted Locked-Test Refit",
        "",
        f"Primary gate: **{'pass' if gate['passes'] else 'fail'}**.",
        "",
        "This audit refits only the frozen Phase 42 selector outputs. It does not estimate an ",
        "all-candidate oracle and is not prospective environment validation.",
        "",
        "| model | selector | metric | selected | ID | delta (conditional 95% CI) | +folds |",
        "| --- | --- | --- | ---: | ---: | --- | ---: |",
    ]
    for row in summary:
        if row["model_id"] == "all" or row["metric"] not in config["report_metrics"]:
            continue
        interval = row["delta_vs_id_conditional_95ci"]
        lines.append(
            f"| {row['model_id']} | {row['selector']} | {row['metric']} | "
            f"{row['mean_selected_score']:.4f} | {row['mean_id_selected_score']:.4f} | "
            f"{row['mean_delta_vs_id']:+.4f} ([{interval[0]:+.4f}, "
            f"{interval[1]:+.4f}]) | {row['positive_fold_count']}/{row['fold_count']} |"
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
        raise ValueError(f"Unexpected Phase 47 protocol: {config.get('protocol')}")
    base_dir = Path(args.base_dir)
    if args.command == "export":
        summary_path = Path(args.summary_output)
        lock_path = summary_path.with_suffix(summary_path.suffix + ".lock")
        with exclusive_fold_lock(lock_path):
            result = export_fold(
                config=config,
                config_path=config_path,
                base_dir=base_dir,
                model_id=str(args.model_id),
                outer_fold=int(args.outer_fold),
                output_path=Path(args.output_npz),
                summary_path=summary_path,
            )
    elif args.command == "validate":
        result = validate_checkpoint(
            config=config,
            config_path=config_path,
            base_dir=base_dir,
            model_id=str(args.model_id),
            outer_fold=int(args.outer_fold),
            output_path=Path(args.output_npz),
            summary_path=Path(args.summary),
        )
    else:
        result = aggregate(
            config=config,
            config_path=config_path,
            base_dir=base_dir,
            summary_dir=Path(args.summary_dir),
            output_json=Path(args.output_json),
            report_md=Path(args.report_md),
        )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
