"""Exact five-fold selection-matched permutations for three-template FEVER audits."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.activations import sha256_file
from probe_hygiene.fever_factorial_permutation import (
    apply_semantic_label_permutation,
    resolve_permutation_seeds,
    semantic_label_permutation,
    validate_semantic_claims,
)
from probe_hygiene.fever_nested_selection import (
    NESTED_PIPELINE_PROTOCOL,
    build_candidate_rows_exact,
    canonical_json_sha256,
    compact_candidate,
    nested_pipeline_fingerprint,
    resolve_path,
    write_json_atomic,
)
from probe_hygiene.probe import add_length_buckets, labels_for, read_jsonl
from probe_hygiene.robustness_controls import build_classifier, classifier_configs
from probe_hygiene.validated_config_audit import indices_for_template_folds, select_row

PROTOCOL_VERSION = "phase38_three_template_nested_semantic_permutation_v2"
SELECTION_PROTOCOLS = ("id_selected", "mixed_selected")


def checkpoint_path(checkpoint_dir: Path, model_id: str, permutation_seed: int) -> Path:
    safe_model_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(model_id)).strip("._") or "model"
    model_digest = hashlib.sha256(str(model_id).encode("utf-8")).hexdigest()[:8]
    return checkpoint_dir / (
        f"{safe_model_id}_{model_digest}_permutation_seed_{int(permutation_seed)}.json"
    )


def validate_nested_protocol(
    rows: Sequence[Mapping[str, Any]],
    *,
    target: str,
    folds: Sequence[int],
    templates: Sequence[str],
    eval_templates: Sequence[str],
) -> Tuple[Dict[str, str], Dict[str, int]]:
    if len(templates) != 3 or len(set(templates)) != 3:
        raise ValueError("Three-template nested permutation requires three unique templates")
    if len(folds) != 5 or len(set(int(item) for item in folds)) != 5:
        raise ValueError("Three-template nested permutation requires five unique folds")
    if not eval_templates or not set(eval_templates).issubset(set(templates[1:])):
        raise ValueError("Permutation endpoints must be shifted templates excluded from training")
    labels, semantic_folds = validate_semantic_claims(rows, target=target)
    if set(semantic_folds.values()) != {int(item) for item in folds}:
        raise ValueError("Manifest semantic folds do not match configured folds")
    counts: Dict[Tuple[str, str], int] = {}
    for row in rows:
        template_id = str(row.get("template_id", ""))
        if template_id not in templates:
            raise ValueError(f"Unexpected template in nested metadata: {template_id}")
        key = (str(row["semantic_id"]), template_id)
        counts[key] = counts.get(key, 0) + 1
    expected = {(semantic_id, template) for semantic_id in labels for template in templates}
    if set(counts) != expected or any(count != 1 for count in counts.values()):
        raise ValueError("Every semantic claim must have exactly one row per template")
    for template in templates:
        for fold in folds:
            indices = indices_for_template_folds(rows, template_id=template, folds=[int(fold)])
            if len(indices) == 0:
                raise ValueError(f"Template {template} has no rows in fold {fold}")
    return labels, semantic_folds


def load_model_state(
    *,
    model_spec: Mapping[str, Any],
    base_dir: Path,
    target: str,
    folds: Sequence[int],
    templates: Sequence[str],
    eval_templates: Sequence[str],
) -> Dict[str, Any]:
    model_id = str(model_spec["model_id"])
    activations_path = resolve_path(base_dir, str(model_spec["activations"]))
    metadata_path = resolve_path(base_dir, str(model_spec["metadata"]))
    metadata_sha256 = sha256_file(metadata_path)
    expected_metadata_sha256 = model_spec.get("metadata_sha256")
    if expected_metadata_sha256 is None or len(str(expected_metadata_sha256)) != 64:
        raise ValueError(f"{model_id} requires a frozen metadata SHA-256")
    if str(expected_metadata_sha256) != metadata_sha256:
        raise ValueError(f"{model_id} metadata SHA-256 mismatch")
    activations_sha256 = sha256_file(activations_path)
    expected_activations_sha256 = model_spec.get("activations_sha256")
    if expected_activations_sha256 is None or len(str(expected_activations_sha256)) != 64:
        raise ValueError(f"{model_id} requires a frozen activations SHA-256")
    if str(expected_activations_sha256) != activations_sha256:
        raise ValueError(f"{model_id} activations SHA-256 mismatch")
    rows = read_jsonl(metadata_path)
    add_length_buckets(rows)
    labels, semantic_folds = validate_nested_protocol(
        rows,
        target=target,
        folds=folds,
        templates=templates,
        eval_templates=eval_templates,
    )
    arrays = np.load(activations_path)
    activations = arrays["activations"].astype(np.float32)
    available_layers = [int(item) for item in arrays["layers"].tolist()]
    if len(rows) != int(activations.shape[0]):
        raise ValueError(
            f"{model_id} metadata/activation mismatch: {len(rows)} vs {activations.shape[0]}"
        )
    requested_layers = [int(item) for item in model_spec["layers"]]
    missing = sorted(set(requested_layers) - set(available_layers))
    if missing:
        raise ValueError(f"{model_id} is missing requested layers: {missing}")
    return {
        "model_spec": dict(model_spec),
        "model_id": model_id,
        "activations_path": str(activations_path),
        "metadata_path": str(metadata_path),
        "metadata_sha256": metadata_sha256,
        "activations_sha256": activations_sha256,
        "rows": rows,
        "labels": labels,
        "semantic_folds": semantic_folds,
        "activations": activations,
        "activation_shape": [int(item) for item in activations.shape],
        "available_layers": available_layers,
        "requested_layers": requested_layers,
        "layer_positions": {layer: position for position, layer in enumerate(available_layers)},
    }


def permutation_fingerprint(
    *,
    pipeline_fingerprint: str,
    state: Mapping[str, Any],
    classifier_grid: Sequence[Mapping[str, Any]],
    folds: Sequence[int],
    templates: Sequence[str],
    eval_templates: Sequence[str],
    target: str,
    positive_label: str,
    estimator_seed: int,
    permutation_seed: int,
    permutation_sha256: str,
    candidate_jobs: int,
) -> str:
    return canonical_json_sha256(
        {
            "protocol": PROTOCOL_VERSION,
            "pipeline_fingerprint": pipeline_fingerprint,
            "model_spec": dict(state["model_spec"]),
            "metadata_sha256": str(state["metadata_sha256"]),
            "activations_sha256": str(state["activations_sha256"]),
            "activation_shape": list(state["activation_shape"]),
            "available_layers": list(state["available_layers"]),
            "classifier_grid": [dict(item) for item in classifier_grid],
            "folds": [int(item) for item in folds],
            "templates": [str(item) for item in templates],
            "eval_templates": [str(item) for item in eval_templates],
            "target": target,
            "positive_label": positive_label,
            "estimator_seed": int(estimator_seed),
            "permutation_seed": int(permutation_seed),
            "permutation_sha256": permutation_sha256,
            "candidate_jobs": int(candidate_jobs),
        }
    )


def evaluate_refit(
    *,
    state: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    selected_by_protocol: Mapping[str, Mapping[str, Any]],
    outer_test_fold: int,
    refit_folds: Sequence[int],
    id_template: str,
    eval_templates: Sequence[str],
    target: str,
    estimator_seed: int,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    train_indices = indices_for_template_folds(rows, template_id=id_template, folds=refit_folds)
    y_train = labels_for(rows, train_indices, target)
    if len(set(y_train.tolist())) < 2:
        raise ValueError("Refit labels contain fewer than two classes")
    activations = state["activations"]
    layer_positions = state["layer_positions"]
    cache: Dict[Tuple[int, str], Any] = {}
    output: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for protocol in SELECTION_PROTOCOLS:
        selected = selected_by_protocol[protocol]
        layer = int(selected["layer"])
        config = dict(selected["config"])
        key = (layer, json.dumps(config, sort_keys=True))
        if key not in cache:
            model = build_classifier(config, estimator_seed + int(outer_test_fold))
            model.fit(activations[train_indices, layer_positions[layer], :], y_train)
            cache[key] = model
        model = cache[key]
        output[protocol] = {}
        for template in eval_templates:
            eval_indices = indices_for_template_folds(
                rows,
                template_id=str(template),
                folds=[int(outer_test_fold)],
            )
            y_eval = labels_for(rows, eval_indices, target)
            predictions = np.asarray(
                model.predict(activations[eval_indices, layer_positions[layer], :])
            )
            correct = int(np.sum(predictions == y_eval))
            output[protocol][str(template)] = {
                "fold_size": int(len(eval_indices)),
                "correct": correct,
                "accuracy": float(correct / len(eval_indices)),
            }
    return output


def run_model_permutation(
    *,
    state: Mapping[str, Any],
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    classifier_grid: Sequence[Mapping[str, Any]],
    folds: Sequence[int],
    templates: Sequence[str],
    eval_templates: Sequence[str],
    target: str,
    positive_label: str,
    permutation_seed: int,
    permutation_sha256: str,
    fingerprint: str,
    candidate_jobs: int,
) -> Dict[str, Any]:
    id_template, shift_validation_template = str(templates[0]), str(templates[1])
    model_id = str(state["model_id"])
    activations = state["activations"]
    layer_positions = state["layer_positions"]
    layers = state["requested_layers"]
    feature_cache = state.setdefault("_nested_permutation_feature_cache", {})
    estimator_seed = int(config["seed"])
    fold_rows: Dict[str, List[Dict[str, Any]]] = {protocol: [] for protocol in SELECTION_PROTOCOLS}
    for outer_index, outer_test_fold in enumerate(folds):
        inner_validation_fold = int(folds[(outer_index - 1) % len(folds)])
        inner_train_folds = [
            int(fold)
            for fold in folds
            if int(fold) not in {int(outer_test_fold), inner_validation_fold}
        ]
        refit_folds = [int(fold) for fold in folds if int(fold) != int(outer_test_fold)]
        train_indices = indices_for_template_folds(
            rows,
            template_id=id_template,
            folds=inner_train_folds,
        )
        validation_indices = {
            "id_validation": indices_for_template_folds(
                rows,
                template_id=id_template,
                folds=[inner_validation_fold],
            ),
            "cf_validation": indices_for_template_folds(
                rows,
                template_id=shift_validation_template,
                folds=[inner_validation_fold],
            ),
        }
        candidates = build_candidate_rows_exact(
            activations=activations,
            layer_positions=layer_positions,
            rows=rows,
            train_indices=train_indices,
            eval_indices_by_name=validation_indices,
            layers=layers,
            configs=classifier_grid,
            target=target,
            seed=estimator_seed + int(outer_test_fold),
            positive_label=positive_label,
            candidate_jobs=candidate_jobs,
            feature_cache=feature_cache,
            feature_cache_key=int(outer_test_fold),
        )
        selected_by_protocol = {
            protocol: select_row(candidates, protocol) for protocol in SELECTION_PROTOCOLS
        }
        metrics = evaluate_refit(
            state=state,
            rows=rows,
            selected_by_protocol=selected_by_protocol,
            outer_test_fold=int(outer_test_fold),
            refit_folds=refit_folds,
            id_template=id_template,
            eval_templates=eval_templates,
            target=target,
            estimator_seed=estimator_seed,
        )
        for protocol in SELECTION_PROTOCOLS:
            fold_rows[protocol].append(
                {
                    "outer_test_fold": int(outer_test_fold),
                    "inner_validation_fold": inner_validation_fold,
                    "inner_train_folds": inner_train_folds,
                    "refit_folds": refit_folds,
                    "candidate_count": int(len(candidates)),
                    "selected": compact_candidate(selected_by_protocol[protocol]),
                    "eval_templates": metrics[protocol],
                }
            )
    endpoints: List[Dict[str, Any]] = []
    for protocol in SELECTION_PROTOCOLS:
        for template in eval_templates:
            total_size = sum(
                int(row["eval_templates"][template]["fold_size"]) for row in fold_rows[protocol]
            )
            total_correct = sum(
                int(row["eval_templates"][template]["correct"]) for row in fold_rows[protocol]
            )
            endpoints.append(
                {
                    "selection_protocol": protocol,
                    "eval_template": str(template),
                    "outer_folds": fold_rows[protocol],
                    "total_size": int(total_size),
                    "total_correct": int(total_correct),
                    "fold_size_weighted_mean_accuracy": float(total_correct / total_size),
                }
            )
    return {
        "fingerprint": fingerprint,
        "protocol": PROTOCOL_VERSION,
        "model_id": model_id,
        "permutation_seed": int(permutation_seed),
        "permutation_sha256": str(permutation_sha256),
        "endpoints": endpoints,
    }


def flatten_checkpoint(checkpoint: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            "model_id": str(checkpoint["model_id"]),
            "permutation_seed": int(checkpoint["permutation_seed"]),
            "permutation_sha256": str(checkpoint["permutation_sha256"]),
            "selection_protocol": str(endpoint["selection_protocol"]),
            "eval_template": str(endpoint["eval_template"]),
            "outer_folds": list(endpoint["outer_folds"]),
            "total_size": int(endpoint["total_size"]),
            "total_correct": int(endpoint["total_correct"]),
            "fold_size_weighted_mean_accuracy": float(endpoint["fold_size_weighted_mean_accuracy"]),
        }
        for endpoint in checkpoint["endpoints"]
    ]


def build_nested_permutations(
    *,
    config_path: Path,
    base_dir: Path,
    checkpoint_dir: Path,
    model_ids: Optional[Sequence[str]] = None,
    permutation_seeds: Optional[Sequence[int]] = None,
    permutation_seed_start: Optional[int] = None,
    permutation_count: Optional[int] = None,
    candidate_jobs: int = 1,
    quiet: bool = False,
) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if str(config.get("protocol")) != NESTED_PIPELINE_PROTOCOL:
        raise ValueError(f"Nested null requires config protocol {NESTED_PIPELINE_PROTOCOL}")
    config_sha256 = canonical_json_sha256(config)
    seeds = resolve_permutation_seeds(
        config,
        permutation_seeds=permutation_seeds,
        permutation_seed_start=permutation_seed_start,
        permutation_count=permutation_count,
    )
    templates = [str(item) for item in config["templates"]]
    eval_templates = [str(item) for item in config.get("permutation_eval_templates", templates[1:])]
    folds = [int(item) for item in config.get("folds", [0, 1, 2, 3, 4])]
    target = str(config.get("target", "target_label"))
    positive_label = str(config.get("positive_label", "truthful"))
    classifier_grid = classifier_configs(
        ridge_alphas=[float(item) for item in config["ridge_alphas"]],
        logistic_cs=[float(item) for item in config["logistic_cs"]],
        linearsvc_cs=[float(item) for item in config["linearsvc_cs"]],
    )
    if int(candidate_jobs) <= 0:
        raise ValueError("candidate_jobs must be positive")
    configured_specs = list(config["models"])
    configured_model_ids = [str(spec["model_id"]) for spec in configured_specs]
    if len(set(configured_model_ids)) != len(configured_model_ids):
        raise ValueError("Configured model IDs must be unique")
    metadata_sha256_by_model: Dict[str, str] = {}
    activation_sha256_by_model: Dict[str, str] = {}
    model_layers: Dict[str, List[int]] = {}
    for spec in configured_specs:
        model_id = str(spec["model_id"])
        metadata_digest = str(spec.get("metadata_sha256", ""))
        activation_digest = str(spec.get("activations_sha256", ""))
        if len(metadata_digest) != 64 or len(activation_digest) != 64:
            raise ValueError(f"{model_id} requires frozen metadata and activation SHA-256")
        metadata_sha256_by_model[model_id] = metadata_digest
        activation_sha256_by_model[model_id] = activation_digest
        model_layers[model_id] = [int(item) for item in spec["layers"]]
    pipeline_fingerprint = nested_pipeline_fingerprint(
        config=config,
        metadata_sha256_by_model=metadata_sha256_by_model,
        activation_sha256_by_model=activation_sha256_by_model,
    )
    requested = set(str(item) for item in model_ids) if model_ids is not None else None
    if requested is not None:
        unknown = sorted(requested - set(configured_model_ids))
        if unknown:
            raise ValueError(f"Unknown requested model IDs: {unknown}")
    selected_specs = [
        spec for spec in configured_specs if requested is None or str(spec["model_id"]) in requested
    ]
    if not selected_specs:
        raise ValueError("At least one model must be selected")
    states = [
        load_model_state(
            model_spec=spec,
            base_dir=base_dir,
            target=target,
            folds=folds,
            templates=templates,
            eval_templates=eval_templates,
        )
        for spec in selected_specs
    ]
    reference_labels = states[0]["labels"]
    reference_folds = states[0]["semantic_folds"]
    reference_metadata_sha256 = str(states[0]["metadata_sha256"])
    for state in states[1:]:
        if state["labels"] != reference_labels or state["semantic_folds"] != reference_folds:
            raise ValueError("Model metadata semantic labels/folds do not match")
        if str(state["metadata_sha256"]) != reference_metadata_sha256:
            raise ValueError("Model metadata SHA-256 values do not match")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    permutation_results: List[Dict[str, Any]] = []
    for permutation_seed in seeds:
        label_mapping, permutation_sha256 = semantic_label_permutation(
            states[0]["rows"],
            target=target,
            permutation_seed=permutation_seed,
        )
        for state in states:
            model_id = str(state["model_id"])
            path = checkpoint_path(checkpoint_dir, model_id, permutation_seed)
            fingerprint = permutation_fingerprint(
                pipeline_fingerprint=pipeline_fingerprint,
                state=state,
                classifier_grid=classifier_grid,
                folds=folds,
                templates=templates,
                eval_templates=eval_templates,
                target=target,
                positive_label=positive_label,
                estimator_seed=int(config["seed"]),
                permutation_seed=permutation_seed,
                permutation_sha256=permutation_sha256,
                candidate_jobs=candidate_jobs,
            )
            if path.exists():
                with path.open("r", encoding="utf-8") as handle:
                    checkpoint = json.load(handle)
                if str(checkpoint.get("fingerprint")) != fingerprint:
                    raise ValueError(f"Checkpoint fingerprint mismatch: {path}")
                if str(checkpoint.get("permutation_sha256")) != permutation_sha256:
                    raise ValueError(f"Checkpoint permutation hash mismatch: {path}")
                permutation_results.extend(flatten_checkpoint(checkpoint))
                if not quiet:
                    print(
                        f"[phase38-nested-permutation] {model_id} seed {permutation_seed}: resumed",
                        file=sys.stderr,
                        flush=True,
                    )
                continue
            permuted_rows = apply_semantic_label_permutation(
                state["rows"],
                target=target,
                labels_by_semantic_id=label_mapping,
            )
            if not quiet:
                print(
                    f"[phase38-nested-permutation] {model_id} seed "
                    f"{permutation_seed}: fitting exact five-fold grid",
                    file=sys.stderr,
                    flush=True,
                )
            checkpoint = run_model_permutation(
                state=state,
                config=config,
                rows=permuted_rows,
                classifier_grid=classifier_grid,
                folds=folds,
                templates=templates,
                eval_templates=eval_templates,
                target=target,
                positive_label=positive_label,
                permutation_seed=permutation_seed,
                permutation_sha256=permutation_sha256,
                fingerprint=fingerprint,
                candidate_jobs=candidate_jobs,
            )
            write_json_atomic(checkpoint, path)
            permutation_results.extend(flatten_checkpoint(checkpoint))
            if not quiet:
                print(
                    f"[phase38-nested-permutation] {model_id} seed "
                    f"{permutation_seed}: checkpoint complete",
                    file=sys.stderr,
                    flush=True,
                )
    permutation_results.sort(
        key=lambda row: (
            int(row["permutation_seed"]),
            configured_model_ids.index(str(row["model_id"])),
            SELECTION_PROTOCOLS.index(str(row["selection_protocol"])),
            eval_templates.index(str(row["eval_template"])),
        )
    )
    return {
        "protocol": PROTOCOL_VERSION,
        "pipeline_protocol": NESTED_PIPELINE_PROTOCOL,
        "pipeline_fingerprint": pipeline_fingerprint,
        "config_sha256": config_sha256,
        "config": str(config_path),
        "semantic_metadata_sha256": reference_metadata_sha256,
        "metadata_sha256_by_model": metadata_sha256_by_model,
        "activation_sha256_by_model": activation_sha256_by_model,
        "configured_model_ids": configured_model_ids,
        "processed_model_ids": [str(state["model_id"]) for state in states],
        "permutation_unit": "semantic_id",
        "within_claim_labels_shared_across_templates": True,
        "selection_pipeline_repeated": True,
        "five_fold_nested_selection_repeated": True,
        "sampling_or_approximation": False,
        "folds": folds,
        "templates": templates,
        "id_template": templates[0],
        "shift_validation_template": templates[1],
        "eval_templates": eval_templates,
        "classifier_grid": classifier_grid,
        "model_layers": model_layers,
        "expected_candidate_count_by_model": {
            model_id: len(model_layers[model_id]) * len(classifier_grid)
            for model_id in configured_model_ids
        },
        "candidate_jobs": int(candidate_jobs),
        "target": target,
        "positive_label": positive_label,
        "estimator_seed": int(config["seed"]),
        "primary_family": str(config["permutation_primary_family"]),
        "permutation_seeds": seeds,
        "permutation_results": permutation_results,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--model-id", action="append")
    parser.add_argument("--permutation-seed", action="append", type=int)
    parser.add_argument("--permutation-seed-start", type=int)
    parser.add_argument("--permutation-count", type=int)
    parser.add_argument("--candidate-jobs", type=int, default=1)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_nested_permutations(
        config_path=Path(args.config),
        base_dir=Path(args.base_dir),
        checkpoint_dir=Path(args.checkpoint_dir),
        model_ids=args.model_id,
        permutation_seeds=args.permutation_seed,
        permutation_seed_start=args.permutation_seed_start,
        permutation_count=args.permutation_count,
        candidate_jobs=args.candidate_jobs,
        quiet=args.quiet,
    )
    write_json_atomic(result, Path(args.output_json))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
