"""Exact selection-matched permutations for the Phase 38 FEVER factorial."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from probe_hygiene.activations import sha256_file
from probe_hygiene.fever_factorial_audit import (
    fit_candidate_grid,
    load_factorial_activations,
    read_json,
    resolve_path,
    select_candidate,
    selected_summary,
    validate_template_protocol,
)
from probe_hygiene.fever_nested_selection import write_json_atomic
from probe_hygiene.probe import labels_for, read_jsonl
from probe_hygiene.robustness_controls import build_classifier, classifier_configs
from probe_hygiene.validated_config_audit import fold_value, indices_for_template_folds

PROTOCOL_VERSION = "phase38_factorial_semantic_permutation_v1"
SELECTION_PROTOCOLS = ("id_selected", "mixed_selected")


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_semantic_claims(
    rows: Sequence[Mapping[str, Any]],
    *,
    target: str,
) -> Tuple[Dict[str, str], Dict[str, int]]:
    """Validate and return the single label and fold assigned to every semantic claim."""
    labels: Dict[str, str] = {}
    folds: Dict[str, int] = {}
    seen_templates: Set[Tuple[str, str]] = set()
    for row_index, row in enumerate(rows):
        semantic_id = str(row.get("semantic_id", ""))
        if not semantic_id:
            raise ValueError(f"Row {row_index} is missing semantic_id")
        label = str(row.get(target, ""))
        if not label:
            raise ValueError(f"Row {row_index} is missing target {target}")
        if semantic_id in labels and labels[semantic_id] != label:
            raise ValueError(f"Semantic item {semantic_id} has multiple labels")
        labels[semantic_id] = label

        fold = fold_value(row)
        if fold is None:
            raise ValueError(f"Semantic item {semantic_id} is missing a valid fold")
        if semantic_id in folds and folds[semantic_id] != int(fold):
            raise ValueError(f"Semantic item {semantic_id} spans multiple folds")
        folds[semantic_id] = int(fold)

        template_id = str(row.get("template_id", ""))
        if not template_id:
            raise ValueError(f"Row {row_index} is missing template_id")
        semantic_template = (semantic_id, template_id)
        if semantic_template in seen_templates:
            raise ValueError(
                f"Duplicate template row for semantic item {semantic_id}: {template_id}"
            )
        seen_templates.add(semantic_template)
    if not labels:
        raise ValueError("Factorial manifest is empty")
    if len(set(labels.values())) < 2:
        raise ValueError("Permutation requires at least two target labels")
    return labels, folds


def semantic_label_permutation(
    rows: Sequence[Mapping[str, Any]],
    *,
    target: str,
    permutation_seed: int,
) -> Tuple[Dict[str, str], str]:
    """Permute complete semantic claims and hash the resulting canonical mapping."""
    if int(permutation_seed) < 0:
        raise ValueError("Permutation seeds must be non-negative")
    labels, _ = validate_semantic_claims(rows, target=target)
    semantic_ids = sorted(labels)
    original = np.asarray([labels[item] for item in semantic_ids], dtype=object)
    shuffled = np.random.default_rng(int(permutation_seed)).permutation(original)
    mapping = {
        semantic_id: str(label) for semantic_id, label in zip(semantic_ids, shuffled.tolist())
    }
    payload = [[semantic_id, mapping[semantic_id]] for semantic_id in semantic_ids]
    return mapping, canonical_sha256(payload)


def apply_semantic_label_permutation(
    rows: Sequence[Mapping[str, Any]],
    *,
    target: str,
    labels_by_semantic_id: Mapping[str, str],
) -> List[Dict[str, Any]]:
    """Copy rows while assigning one shared permuted label to all claim templates."""
    observed, _ = validate_semantic_claims(rows, target=target)
    expected_ids = set(observed)
    provided_ids = {str(item) for item in labels_by_semantic_id}
    if provided_ids != expected_ids:
        missing = sorted(expected_ids - provided_ids)
        extra = sorted(provided_ids - expected_ids)
        raise ValueError(
            "Permutation semantic IDs do not match manifest: "
            f"missing={missing[:5]} extra={extra[:5]}"
        )
    output: List[Dict[str, Any]] = []
    for row in rows:
        copied = dict(row)
        copied[target] = str(labels_by_semantic_id[str(row["semantic_id"])])
        output.append(copied)
    permuted_labels, _ = validate_semantic_claims(output, target=target)
    if permuted_labels != {
        semantic_id: str(label) for semantic_id, label in labels_by_semantic_id.items()
    }:
        raise ValueError("Within-claim permutation consistency check failed")
    return output


def resolve_permutation_seeds(
    config: Mapping[str, Any],
    *,
    permutation_seeds: Optional[Sequence[int]] = None,
    permutation_seed_start: Optional[int] = None,
    permutation_count: Optional[int] = None,
) -> List[int]:
    explicit_modes = sum(
        [
            permutation_seeds is not None,
            permutation_seed_start is not None or permutation_count is not None,
        ]
    )
    if explicit_modes > 1:
        raise ValueError("Use explicit permutation seeds or a seed range, not both")
    if permutation_seeds is not None:
        seeds = [int(item) for item in permutation_seeds]
    elif permutation_seed_start is not None or permutation_count is not None:
        if permutation_seed_start is None or permutation_count is None:
            raise ValueError("Permutation seed ranges require both start and count")
        if int(permutation_count) <= 0:
            raise ValueError("Permutation count must be positive")
        seeds = list(
            range(
                int(permutation_seed_start),
                int(permutation_seed_start) + int(permutation_count),
            )
        )
    elif "permutation_seeds" in config:
        seeds = [int(item) for item in config["permutation_seeds"]]
    else:
        if "permutation_seed_start" not in config or "permutation_count" not in config:
            raise ValueError(
                "Provide permutation_seeds or permutation_seed_start and permutation_count"
            )
        start = int(config["permutation_seed_start"])
        count = int(config["permutation_count"])
        if count <= 0:
            raise ValueError("Permutation count must be positive")
        seeds = list(range(start, start + count))
    if not seeds:
        raise ValueError("At least one permutation seed is required")
    if any(seed < 0 for seed in seeds):
        raise ValueError("Permutation seeds must be non-negative")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Permutation seeds must be unique")
    return seeds


def validate_factorial_permutation_protocol(
    rows: Sequence[Mapping[str, Any]],
    *,
    target: str,
    folds: Sequence[int],
    id_template: str,
    shift_validation_templates: Sequence[str],
    primary_test_template: str,
) -> Tuple[List[str], Dict[str, Dict[str, str]]]:
    templates, template_metadata = validate_template_protocol(
        rows,
        id_template=id_template,
        shift_validation_templates=shift_validation_templates,
    )
    _, semantic_folds = validate_semantic_claims(rows, target=target)
    resolved_folds = [int(item) for item in folds]
    if len(resolved_folds) != 5 or len(set(resolved_folds)) != 5:
        raise ValueError("Phase 38 permutation requires exactly five unique outer folds")
    if set(semantic_folds.values()) != set(resolved_folds):
        raise ValueError("Manifest semantic folds do not match the five configured folds")
    selection_templates = {id_template, *[str(item) for item in shift_validation_templates]}
    if primary_test_template not in template_metadata:
        raise ValueError(f"Missing primary test template: {primary_test_template}")
    if primary_test_template in selection_templates:
        raise ValueError("Primary test template must be frozen outside configuration selection")
    for template_id in [*selection_templates, primary_test_template]:
        for fold in resolved_folds:
            indices = indices_for_template_folds(
                rows,
                template_id=str(template_id),
                folds=[fold],
            )
            if len(indices) == 0:
                raise ValueError(f"Template {template_id} has no rows in fold {fold}")
    return templates, template_metadata


def select_protocol_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    id_template: str,
    shift_validation_templates: Sequence[str],
    representation_order: Sequence[str],
) -> Dict[str, Mapping[str, Any]]:
    return {
        protocol: select_candidate(
            candidates,
            protocol=protocol,
            id_template=id_template,
            shift_validation_templates=shift_validation_templates,
            representation_order=representation_order,
        )
        for protocol in SELECTION_PROTOCOLS
    }


def deterministic_estimator_seed(*parts: Any) -> int:
    digest = canonical_sha256([str(item) for item in parts])
    return int(digest[:8], 16) % 2_000_000_000


def permutation_checkpoint_fingerprint(
    *,
    config: Mapping[str, Any],
    model_spec: Mapping[str, Any],
    extraction_fingerprint: str,
    manifest_sha256: str,
    classifier_grid: Sequence[Mapping[str, Any]],
    folds: Sequence[int],
    id_template: str,
    shift_validation_templates: Sequence[str],
    primary_test_template: str,
    target: str,
    positive_label: str,
    permutation_seed: int,
    permutation_sha256: str,
) -> str:
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "source_protocol": str(config.get("protocol", "")),
        "model_spec": dict(model_spec),
        "extraction_fingerprint": str(extraction_fingerprint),
        "manifest_sha256": str(manifest_sha256),
        "classifier_grid": [dict(item) for item in classifier_grid],
        "folds": [int(item) for item in folds],
        "id_template": str(id_template),
        "shift_validation_templates": [str(item) for item in shift_validation_templates],
        "primary_test_template": str(primary_test_template),
        "target": str(target),
        "positive_label": str(positive_label),
        "estimator_seed": int(config["seed"]),
        "permutation_seed": int(permutation_seed),
        "permutation_sha256": str(permutation_sha256),
    }
    return canonical_sha256(payload)


def checkpoint_path(checkpoint_dir: Path, model_id: str, permutation_seed: int) -> Path:
    safe_model_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(model_id)).strip("._") or "model"
    model_digest = hashlib.sha256(str(model_id).encode("utf-8")).hexdigest()[:8]
    return checkpoint_dir / (
        f"{safe_model_id}_{model_digest}_permutation_seed_{int(permutation_seed)}.json"
    )


def evaluate_selected_protocols(
    *,
    model_id: str,
    permutation_seed: int,
    outer_test_fold: int,
    rows: Sequence[Mapping[str, Any]],
    activations: np.ndarray,
    representation_positions: Mapping[str, int],
    layer_positions: Mapping[int, int],
    id_template: str,
    primary_test_template: str,
    refit_folds: Sequence[int],
    selected_by_protocol: Mapping[str, Mapping[str, Any]],
    target: str,
    estimator_seed: int,
) -> Dict[str, Dict[str, Any]]:
    train_indices = indices_for_template_folds(
        rows,
        template_id=id_template,
        folds=refit_folds,
    )
    eval_indices = indices_for_template_folds(
        rows,
        template_id=primary_test_template,
        folds=[outer_test_fold],
    )
    y_train = labels_for(rows, train_indices, target)
    y_eval = labels_for(rows, eval_indices, target)
    if len(set(y_train.tolist())) < 2:
        raise ValueError(
            f"Permutation {permutation_seed} outer fold {outer_test_fold} "
            "has fewer than two refit labels"
        )
    cache: Dict[Tuple[str, int, str], Any] = {}
    output: Dict[str, Dict[str, Any]] = {}
    for protocol in SELECTION_PROTOCOLS:
        selected = selected_by_protocol[protocol]
        representation = str(selected["representation"])
        layer = int(selected["layer"])
        classifier_config = dict(selected["config"])
        key = (representation, layer, json.dumps(classifier_config, sort_keys=True))
        if key not in cache:
            model = build_classifier(
                classifier_config,
                deterministic_estimator_seed(
                    estimator_seed,
                    model_id,
                    permutation_seed,
                    outer_test_fold,
                    "refit",
                    *key,
                ),
            )
            x_train = np.asarray(
                activations[
                    train_indices,
                    representation_positions[representation],
                    layer_positions[layer],
                    :,
                ],
                dtype=np.float32,
            )
            model.fit(x_train, y_train)
            cache[key] = model
        x_eval = np.asarray(
            activations[
                eval_indices,
                representation_positions[representation],
                layer_positions[layer],
                :,
            ],
            dtype=np.float32,
        )
        predictions = np.asarray(cache[key].predict(x_eval))
        correct = int(np.sum(predictions == y_eval))
        output[protocol] = {
            "fold_size": int(len(eval_indices)),
            "correct": correct,
            "accuracy": float(correct / len(eval_indices)),
        }
    return output


def run_model_permutation(
    *,
    model_spec: Mapping[str, Any],
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    activations: np.ndarray,
    representation_positions: Mapping[str, int],
    layer_positions: Mapping[int, int],
    classifier_grid: Sequence[Mapping[str, Any]],
    folds: Sequence[int],
    id_template: str,
    shift_validation_templates: Sequence[str],
    primary_test_template: str,
    target: str,
    permutation_seed: int,
    permutation_sha256: str,
    fingerprint: str,
) -> Dict[str, Any]:
    model_id = str(model_spec["model_id"])
    estimator_seed = int(config["seed"])
    protocol_folds: Dict[str, List[Dict[str, Any]]] = {
        protocol: [] for protocol in SELECTION_PROTOCOLS
    }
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
            template_id: indices_for_template_folds(
                rows,
                template_id=template_id,
                folds=[inner_validation_fold],
            )
            for template_id in [id_template, *shift_validation_templates]
        }
        candidates = fit_candidate_grid(
            activations=activations,
            rows=rows,
            train_indices=train_indices,
            validation_indices=validation_indices,
            representation_positions=representation_positions,
            layer_positions=layer_positions,
            configs=classifier_grid,
            target=target,
            seed=deterministic_estimator_seed(
                estimator_seed,
                model_id,
                permutation_seed,
                outer_test_fold,
                "candidate_grid",
            ),
        )
        selected_by_protocol = select_protocol_candidates(
            candidates,
            id_template=id_template,
            shift_validation_templates=shift_validation_templates,
            representation_order=list(representation_positions),
        )
        fold_metrics = evaluate_selected_protocols(
            model_id=model_id,
            permutation_seed=permutation_seed,
            outer_test_fold=int(outer_test_fold),
            rows=rows,
            activations=activations,
            representation_positions=representation_positions,
            layer_positions=layer_positions,
            id_template=id_template,
            primary_test_template=primary_test_template,
            refit_folds=refit_folds,
            selected_by_protocol=selected_by_protocol,
            target=target,
            estimator_seed=estimator_seed,
        )
        for protocol in SELECTION_PROTOCOLS:
            protocol_folds[protocol].append(
                {
                    "outer_test_fold": int(outer_test_fold),
                    "inner_validation_fold": inner_validation_fold,
                    "inner_train_folds": inner_train_folds,
                    "refit_folds": refit_folds,
                    "candidate_count": int(len(candidates)),
                    "selected": selected_summary(
                        selected_by_protocol[protocol],
                        protocol=protocol,
                        id_template=id_template,
                        shift_validation_templates=shift_validation_templates,
                    ),
                    **fold_metrics[protocol],
                }
            )
    protocols: List[Dict[str, Any]] = []
    for protocol in SELECTION_PROTOCOLS:
        fold_rows = protocol_folds[protocol]
        total_size = sum(int(row["fold_size"]) for row in fold_rows)
        total_correct = sum(int(row["correct"]) for row in fold_rows)
        protocols.append(
            {
                "selection_protocol": protocol,
                "outer_folds": fold_rows,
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
        "primary_test_template": primary_test_template,
        "protocols": protocols,
    }


def flatten_checkpoint(checkpoint: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            "model_id": str(checkpoint["model_id"]),
            "permutation_seed": int(checkpoint["permutation_seed"]),
            "permutation_sha256": str(checkpoint["permutation_sha256"]),
            "primary_test_template": str(checkpoint["primary_test_template"]),
            "selection_protocol": str(protocol["selection_protocol"]),
            "outer_folds": list(protocol["outer_folds"]),
            "fold_size_weighted_mean_accuracy": float(protocol["fold_size_weighted_mean_accuracy"]),
            "total_size": int(protocol["total_size"]),
            "total_correct": int(protocol["total_correct"]),
        }
        for protocol in checkpoint["protocols"]
    ]


def build_factorial_permutations(
    *,
    config_path: Path,
    base_dir: Path,
    checkpoint_dir: Path,
    permutation_seeds: Optional[Sequence[int]] = None,
    permutation_seed_start: Optional[int] = None,
    permutation_count: Optional[int] = None,
    primary_test_template: Optional[str] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    config = read_json(config_path)
    seeds = resolve_permutation_seeds(
        config,
        permutation_seeds=permutation_seeds,
        permutation_seed_start=permutation_seed_start,
        permutation_count=permutation_count,
    )
    resolved_primary_template = str(
        primary_test_template
        if primary_test_template is not None
        else config.get("primary_test_template", "")
    )
    if not resolved_primary_template:
        raise ValueError("A frozen primary_test_template is required")
    manifest_path = resolve_path(base_dir, str(config["template_manifest"]))
    manifest_sha256 = sha256_file(manifest_path)
    rows = read_jsonl(manifest_path)
    folds = [int(item) for item in config["folds"]]
    id_template = str(config["id_template"])
    shift_templates = [str(item) for item in config["shift_validation_templates"]]
    target = str(config["target"])
    positive_label = str(config["positive_label"])
    templates, template_metadata = validate_factorial_permutation_protocol(
        rows,
        target=target,
        folds=folds,
        id_template=id_template,
        shift_validation_templates=shift_templates,
        primary_test_template=resolved_primary_template,
    )
    classifier_grid = classifier_configs(
        ridge_alphas=[float(item) for item in config["ridge_alphas"]],
        logistic_cs=[float(item) for item in config["logistic_cs"]],
        linearsvc_cs=[float(item) for item in config["linearsvc_cs"]],
    )
    classifier_grid.extend(
        {"classifier": str(classifier)} for classifier in config.get("direction_baselines", [])
    )
    if not classifier_grid:
        raise ValueError("Factorial classifier grid is empty")
    model_specs = list(config["models"])
    model_ids = [str(item["model_id"]) for item in model_specs]
    if len(set(model_ids)) != len(model_ids):
        raise ValueError("Factorial model IDs must be unique")

    model_states: List[Dict[str, Any]] = []
    for model_spec in model_specs:
        activations, representation_positions, layer_positions, _, extraction_fingerprint = (
            load_factorial_activations(
                model_spec=model_spec,
                base_dir=base_dir,
                expected_rows=len(rows),
                expected_manifest_sha256=manifest_sha256,
            )
        )
        model_states.append(
            {
                "model_spec": model_spec,
                "activations": activations,
                "representation_positions": representation_positions,
                "layer_positions": layer_positions,
                "extraction_fingerprint": extraction_fingerprint,
            }
        )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    permutation_results: List[Dict[str, Any]] = []
    for permutation_seed in seeds:
        label_mapping, permutation_hash = semantic_label_permutation(
            rows,
            target=target,
            permutation_seed=permutation_seed,
        )
        pending: List[Tuple[Dict[str, Any], Path, str]] = []
        for state in model_states:
            model_spec = state["model_spec"]
            model_id = str(model_spec["model_id"])
            path = checkpoint_path(checkpoint_dir, model_id, permutation_seed)
            fingerprint = permutation_checkpoint_fingerprint(
                config=config,
                model_spec=model_spec,
                extraction_fingerprint=str(state["extraction_fingerprint"]),
                manifest_sha256=manifest_sha256,
                classifier_grid=classifier_grid,
                folds=folds,
                id_template=id_template,
                shift_validation_templates=shift_templates,
                primary_test_template=resolved_primary_template,
                target=target,
                positive_label=positive_label,
                permutation_seed=permutation_seed,
                permutation_sha256=permutation_hash,
            )
            if path.exists():
                checkpoint = read_json(path)
                if str(checkpoint.get("fingerprint")) != fingerprint:
                    raise ValueError(f"Checkpoint fingerprint mismatch: {path}")
                if str(checkpoint.get("permutation_sha256")) != permutation_hash:
                    raise ValueError(f"Checkpoint permutation hash mismatch: {path}")
                permutation_results.extend(flatten_checkpoint(checkpoint))
                if not quiet:
                    print(
                        f"[phase38-factorial-permutation] {model_id} seed "
                        f"{permutation_seed}: resumed",
                        file=sys.stderr,
                        flush=True,
                    )
            else:
                pending.append((state, path, fingerprint))
        if not pending:
            continue
        permuted_rows = apply_semantic_label_permutation(
            rows,
            target=target,
            labels_by_semantic_id=label_mapping,
        )
        for state, path, fingerprint in pending:
            model_spec = state["model_spec"]
            model_id = str(model_spec["model_id"])
            if not quiet:
                print(
                    f"[phase38-factorial-permutation] {model_id} seed "
                    f"{permutation_seed}: fitting exact nested grid",
                    file=sys.stderr,
                    flush=True,
                )
            checkpoint = run_model_permutation(
                model_spec=model_spec,
                config=config,
                rows=permuted_rows,
                activations=state["activations"],
                representation_positions=state["representation_positions"],
                layer_positions=state["layer_positions"],
                classifier_grid=classifier_grid,
                folds=folds,
                id_template=id_template,
                shift_validation_templates=shift_templates,
                primary_test_template=resolved_primary_template,
                target=target,
                permutation_seed=permutation_seed,
                permutation_sha256=permutation_hash,
                fingerprint=fingerprint,
            )
            write_json_atomic(checkpoint, path)
            permutation_results.extend(flatten_checkpoint(checkpoint))
            if not quiet:
                print(
                    f"[phase38-factorial-permutation] {model_id} seed "
                    f"{permutation_seed}: checkpoint complete",
                    file=sys.stderr,
                    flush=True,
                )
    permutation_results.sort(
        key=lambda row: (
            int(row["permutation_seed"]),
            model_ids.index(str(row["model_id"])),
            SELECTION_PROTOCOLS.index(str(row["selection_protocol"])),
        )
    )
    return {
        "protocol": PROTOCOL_VERSION,
        "config": str(config_path),
        "template_manifest": str(config["template_manifest"]),
        "template_manifest_sha256": manifest_sha256,
        "permutation_unit": "semantic_id",
        "within_claim_labels_shared_across_templates": True,
        "selection_pipeline_repeated": True,
        "sampling_or_approximation": False,
        "folds": folds,
        "id_template": id_template,
        "shift_validation_templates": shift_templates,
        "primary_test_template": resolved_primary_template,
        "templates": template_metadata,
        "template_order": templates,
        "classifier_grid": classifier_grid,
        "permutation_seeds": seeds,
        "permutation_results": permutation_results,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--primary-test-template")
    parser.add_argument("--permutation-seed", action="append", type=int)
    parser.add_argument("--permutation-seed-start", type=int)
    parser.add_argument("--permutation-count", type=int)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_factorial_permutations(
        config_path=Path(args.config),
        base_dir=Path(args.base_dir),
        checkpoint_dir=Path(args.checkpoint_dir),
        permutation_seeds=args.permutation_seed,
        permutation_seed_start=args.permutation_seed_start,
        permutation_count=args.permutation_count,
        primary_test_template=args.primary_test_template,
        quiet=args.quiet,
    )
    write_json_atomic(result, Path(args.output_json))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
