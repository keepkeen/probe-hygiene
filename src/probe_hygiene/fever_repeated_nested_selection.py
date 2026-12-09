"""Prepare and aggregate seeded repeated nested-selection FEVER runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.fever_nested_selection import (
    NESTED_PIPELINE_PROTOCOL,
    NESTED_SELECTION_IMPLEMENTATION,
    nested_pipeline_fingerprint,
)
from probe_hygiene.fever_page_folds import (
    DETERMINISTIC_FOLD_PROTOCOL,
    SEEDED_FOLD_PROTOCOL,
    assign_groups_to_folds,
    hashlib_sha256,
)
from probe_hygiene.manifest import write_jsonl
from probe_hygiene.probe import read_jsonl
from probe_hygiene.validated_config_audit import select_row, selection_score

REPEAT_SEEDS = (40001, 40002, 40003, 40004, 40005)
PREPARE_PROTOCOL = "phase40_seeded_repeated_nested_selection_manifests_v1"
AGGREGATE_PROTOCOL = "phase40_seeded_repeated_nested_selection_aggregate_v1"
PRIMARY_PROTOCOLS = ("id_selected", "mixed_selected")
UPDATED_MANIFEST_FIELDS = ("semantic_fold", "page_fold", "fold_protocol")
FROZEN_TEMPLATES = ("claim_plain", "fact_check", "verification_question")
FROZEN_FOLDS = (0, 1, 2, 3, 4)
FROZEN_TARGET = "target_label"
FROZEN_POSITIVE_LABEL = "truthful"
FROZEN_CLASSIFIER_SEED = 3803
FROZEN_CURRENT_TEST_FOLD = 4
FROZEN_CLASSIFIER_GRID = tuple(
    [{"classifier": "ridge", "alpha": value} for value in (0.1, 1.0, 10.0, 100.0, 1000.0)]
    + [{"classifier": "logistic", "C": value} for value in (0.01, 0.1, 1.0)]
    + [{"classifier": "linearsvc", "C": value} for value in (0.01, 0.1, 1.0)]
)
FROZEN_MODELS = {
    "qwen25_7b": {
        "layers": [0, 14, 28],
        "activations_sha256": "a2409aa6b65c8959dbef7f30569f1f0836541f7d353259be2e1bd6ca0162f837",
    },
    "llama31_8b": {
        "layers": [0, 14, 28, 32],
        "activations_sha256": "0dba20a5713dd433c3daceb5c5432992b3a245cb5406326a4c8637c4aef4809d",
    },
}
FROZEN_MODEL_ORDER = tuple(FROZEN_MODELS)
FROZEN_FIXED_BASELINE = {"layer": 28, "config": {"classifier": "ridge", "alpha": 1.0}}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def write_json(value: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _canonical_components(
    rows: Sequence[Mapping[str, Any]],
    *,
    primary_template: str,
) -> Tuple[Dict[str, str], Dict[str, Counter[str]], Dict[str, List[str]]]:
    if not rows:
        raise ValueError("Canonical manifest is empty")
    invalid_protocols = sorted(
        {
            str(row.get("fold_protocol", ""))
            for row in rows
            if str(row.get("fold_protocol", "")) != DETERMINISTIC_FOLD_PROTOCOL
        }
    )
    if invalid_protocols:
        raise ValueError(
            f"Source is not the canonical all-evidence-page V2 manifest: {invalid_protocols}"
        )

    component_by_semantic: Dict[str, str] = {}
    labels_by_component: Dict[str, Counter[str]] = defaultdict(Counter)
    pages_by_semantic: Dict[str, List[str]] = {}
    primary_semantics: set[str] = set()
    for row in rows:
        semantic_id = str(row["semantic_id"])
        component = str(row.get("page_component", "")).strip()
        if not component:
            raise ValueError(f"Missing page_component for {semantic_id}")
        previous = component_by_semantic.setdefault(semantic_id, component)
        if previous != component:
            raise ValueError(f"Variants disagree on page_component for {semantic_id}")
        pages = sorted({str(page) for page in row.get("evidence_wiki_urls", []) if str(page)})
        previous_pages = pages_by_semantic.setdefault(semantic_id, pages)
        if previous_pages != pages:
            raise ValueError(f"Variants disagree on evidence pages for {semantic_id}")
        if str(row.get("template_id")) == primary_template:
            if semantic_id in primary_semantics:
                raise ValueError(f"Duplicate primary row for {semantic_id}")
            primary_semantics.add(semantic_id)
            labels_by_component[component][str(row["target_label"])] += 1
    if set(component_by_semantic) != primary_semantics:
        missing = sorted(set(component_by_semantic) - primary_semantics)
        raise ValueError(f"Missing primary row for semantic items: {missing[:5]}")
    return component_by_semantic, labels_by_component, pages_by_semantic


def _assignment_summary(
    *,
    rows: Sequence[Mapping[str, Any]],
    assignments: Mapping[str, int],
    component_by_semantic: Mapping[str, str],
    pages_by_semantic: Mapping[str, Sequence[str]],
    primary_template: str,
    num_folds: int,
) -> Dict[str, Any]:
    component_folds: Dict[str, set[int]] = defaultdict(set)
    page_folds: Dict[str, set[int]] = defaultdict(set)
    fold_label_counts: Dict[int, Counter[str]] = defaultdict(Counter)
    seen_semantics: set[str] = set()
    for row in rows:
        if str(row.get("template_id")) != primary_template:
            continue
        semantic_id = str(row["semantic_id"])
        if semantic_id in seen_semantics:
            raise ValueError(f"Duplicate primary row for {semantic_id}")
        seen_semantics.add(semantic_id)
        component = component_by_semantic[semantic_id]
        fold = int(assignments[component])
        component_folds[component].add(fold)
        fold_label_counts[fold][str(row["target_label"])] += 1
        for page in pages_by_semantic[semantic_id]:
            page_folds[str(page)].add(fold)
    cross_components = sorted(
        component for component, folds in component_folds.items() if len(folds) > 1
    )
    cross_pages = sorted(page for page, folds in page_folds.items() if len(folds) > 1)
    return {
        "cross_fold_component_overlap": len(cross_components),
        "cross_fold_components": cross_components,
        "cross_fold_page_overlap": len(cross_pages),
        "cross_fold_pages": cross_pages,
        "fold_label_counts": {
            str(fold): dict(sorted(fold_label_counts[fold].items())) for fold in range(num_folds)
        },
    }


def prepare_repeated_manifests(
    *,
    source: Path,
    output_dir: Path,
    primary_template: str = "claim_plain",
    num_folds: int = 5,
    seeds: Sequence[int] = REPEAT_SEEDS,
    filename_template: str = "fever_phase40_page_folds_seed_{seed}_v1.jsonl",
) -> Dict[str, Any]:
    resolved_seeds = tuple(int(seed) for seed in seeds)
    if resolved_seeds != REPEAT_SEEDS:
        raise ValueError(f"Phase 40 requires repeat seeds {list(REPEAT_SEEDS)}")
    if num_folds != 5:
        raise ValueError("Phase 40 requires exactly five folds")
    rows = list(read_jsonl(source))
    component_by_semantic, labels_by_component, pages_by_semantic = _canonical_components(
        rows,
        primary_template=primary_template,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifests: List[Dict[str, Any]] = []
    for seed in resolved_seeds:
        assignments = assign_groups_to_folds(
            labels_by_component,
            num_folds=num_folds,
            assignment_seed=seed,
        )
        output_rows: List[Dict[str, Any]] = []
        for source_row in rows:
            semantic_id = str(source_row["semantic_id"])
            fold = int(assignments[component_by_semantic[semantic_id]])
            row = dict(source_row)
            row["semantic_fold"] = fold
            row["page_fold"] = fold
            row["fold_protocol"] = SEEDED_FOLD_PROTOCOL
            changed = {
                key for key in set(source_row).union(row) if source_row.get(key) != row.get(key)
            }
            if not changed.issubset(UPDATED_MANIFEST_FIELDS):
                raise AssertionError(f"Unexpected manifest fields changed: {sorted(changed)}")
            output_rows.append(row)
        output_path = output_dir / filename_template.format(seed=seed)
        write_jsonl(output_rows, output_path)
        leakage = _assignment_summary(
            rows=output_rows,
            assignments=assignments,
            component_by_semantic=component_by_semantic,
            pages_by_semantic=pages_by_semantic,
            primary_template=primary_template,
            num_folds=num_folds,
        )
        if leakage["cross_fold_component_overlap"] or leakage["cross_fold_page_overlap"]:
            raise AssertionError(f"Seed {seed} produced cross-fold leakage")
        manifests.append(
            {
                "assignment_seed": seed,
                "manifest": str(output_path.resolve()),
                "manifest_sha256": file_sha256(output_path),
                "assignment_sha256": hashlib_sha256(assignments),
                **leakage,
            }
        )
    return {
        "protocol": PREPARE_PROTOCOL,
        "source_protocol": DETERMINISTIC_FOLD_PROTOCOL,
        "manifest_fold_protocol": SEEDED_FOLD_PROTOCOL,
        "source": str(source.resolve()),
        "source_sha256": file_sha256(source),
        "primary_template": primary_template,
        "num_folds": num_folds,
        "num_rows": len(rows),
        "num_semantic_items": len(component_by_semantic),
        "num_components": len(labels_by_component),
        "repeat_seeds": list(resolved_seeds),
        "updated_fields_only": list(UPDATED_MANIFEST_FIELDS),
        "unique_assignment_count": len({record["assignment_sha256"] for record in manifests}),
        "manifests": manifests,
    }


def _manifest_records(index: Mapping[str, Any]) -> Dict[int, Mapping[str, Any]]:
    if str(index.get("protocol")) != PREPARE_PROTOCOL:
        raise ValueError("Prepare provenance mismatch: protocol")
    if str(index.get("source_protocol")) != DETERMINISTIC_FOLD_PROTOCOL:
        raise ValueError("Prepare provenance mismatch: source_protocol")
    seeds = tuple(int(seed) for seed in index.get("repeat_seeds", []))
    if seeds != REPEAT_SEEDS:
        raise ValueError(f"Prepare provenance mismatch: repeat seeds {list(seeds)}")
    records = {int(row["assignment_seed"]): row for row in index.get("manifests", [])}
    if set(records) != set(REPEAT_SEEDS) or len(records) != len(index.get("manifests", [])):
        raise ValueError("Prepare provenance mismatch: manifest seed records")
    assignment_hashes: set[str] = set()
    for seed, record in records.items():
        if int(record.get("assignment_seed", -1)) != seed:
            raise ValueError(f"Repeat {seed} assignment seed provenance mismatch")
        manifest_path = Path(str(record["manifest"]))
        expected_hash = str(record.get("manifest_sha256", ""))
        if len(expected_hash) != 64 or not manifest_path.is_file():
            raise ValueError(f"Repeat {seed} manifest provenance is unavailable")
        if file_sha256(manifest_path) != expected_hash:
            raise ValueError(f"Repeat {seed} manifest hash provenance mismatch")
        assignment_hash = str(record.get("assignment_sha256", ""))
        if len(assignment_hash) != 64:
            raise ValueError(f"Repeat {seed} assignment hash provenance mismatch")
        assignment_hashes.add(assignment_hash)
        if int(record.get("cross_fold_component_overlap", -1)) != 0:
            raise ValueError(f"Repeat {seed} component overlap is nonzero")
        if int(record.get("cross_fold_page_overlap", -1)) != 0:
            raise ValueError(f"Repeat {seed} page overlap is nonzero")
    if len(assignment_hashes) != len(REPEAT_SEEDS):
        raise ValueError(
            "Prepare provenance mismatch: assignment hashes are not five distinct values"
        )
    if int(index.get("unique_assignment_count", -1)) != len(REPEAT_SEEDS):
        raise ValueError("Prepare provenance mismatch: unique_assignment_count")
    return records


def _result_identity(result: Mapping[str, Any]) -> Dict[str, Any]:
    models = []
    for model in result.get("models", []):
        models.append(
            {
                "model_id": str(model["model_id"]),
                "layers": [int(layer) for layer in model["layers"]],
                "available_layers": [int(layer) for layer in model["available_layers"]],
                "activations_sha256": str(model["activations_sha256"]),
            }
        )
    return {
        "pipeline_protocol": str(result.get("pipeline_protocol", "")),
        "selection_implementation": result.get("selection_implementation"),
        "templates": [str(item) for item in result.get("templates", [])],
        "folds": [int(item) for item in result.get("folds", [])],
        "current_test_fold": int(result.get("current_test_fold", -1)),
        "target": str(result.get("target", "")),
        "positive_label": str(result.get("positive_label", "")),
        "classifier_seed": int(result.get("seed", -1)),
        "classifier_grid": result.get("classifier_grid", []),
        "selection_definition": result.get("selection_definition"),
        "models": models,
        "activation_sha256_by_model": result.get("activation_sha256_by_model", {}),
    }


def _config_sha256(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def _declared_config(result: Mapping[str, Any], result_path: Path, seed: int) -> Dict[str, Any]:
    declared = str(result.get("config", "")).strip()
    if not declared:
        raise ValueError(f"Repeat {seed} provenance mismatch: declared config is missing")
    raw_path = Path(declared)
    candidates = [raw_path] if raw_path.is_absolute() else [raw_path, result_path.parent / raw_path]
    config_path = next((path for path in candidates if path.is_file()), None)
    if config_path is None:
        raise ValueError(f"Repeat {seed} provenance mismatch: declared config is unavailable")
    config = read_json(config_path)
    if _config_sha256(config) != str(result.get("config_sha256", "")):
        raise ValueError(f"Repeat {seed} provenance mismatch: config_sha256")
    expected_fingerprint = nested_pipeline_fingerprint(
        config=config,
        metadata_sha256_by_model=result.get("metadata_sha256_by_model", {}),
        activation_sha256_by_model=result.get("activation_sha256_by_model", {}),
    )
    if expected_fingerprint != str(result.get("pipeline_fingerprint", "")):
        raise ValueError(f"Repeat {seed} provenance mismatch: pipeline_fingerprint")
    return config


def _validate_frozen_config(
    config: Mapping[str, Any], *, seed: int, manifest_sha256: str
) -> Dict[str, Any]:
    if int(config.get("assignment_seed", -1)) != seed:
        raise ValueError(f"Repeat {seed} provenance mismatch: config assignment seed")
    expected_fields = {
        "protocol": NESTED_PIPELINE_PROTOCOL,
        "templates": list(FROZEN_TEMPLATES),
        "folds": list(FROZEN_FOLDS),
        "current_test_fold": FROZEN_CURRENT_TEST_FOLD,
        "target": FROZEN_TARGET,
        "positive_label": FROZEN_POSITIVE_LABEL,
        "seed": FROZEN_CLASSIFIER_SEED,
        "ridge_alphas": [0.1, 1.0, 10.0, 100.0, 1000.0],
        "logistic_cs": [0.01, 0.1, 1.0],
        "linearsvc_cs": [0.01, 0.1, 1.0],
    }
    changed = [
        field for field, expected in expected_fields.items() if config.get(field) != expected
    ]
    if changed:
        raise ValueError(
            f"Repeat {seed} provenance mismatch: frozen config fields {', '.join(changed)}"
        )
    model_specs = config.get("models")
    if not isinstance(model_specs, list):
        raise ValueError(f"Repeat {seed} provenance mismatch: config models")
    by_id = {str(model.get("model_id", "")): model for model in model_specs}
    if set(by_id) != set(FROZEN_MODEL_ORDER) or len(by_id) != len(model_specs):
        raise ValueError(f"Repeat {seed} provenance mismatch: config models")
    normalized_models = []
    for model_id in FROZEN_MODEL_ORDER:
        model = by_id[model_id]
        frozen = FROZEN_MODELS[model_id]
        if [int(layer) for layer in model.get("layers", [])] != frozen["layers"]:
            raise ValueError(f"Repeat {seed} provenance mismatch: {model_id} layers")
        if str(model.get("activations_sha256", "")) != frozen["activations_sha256"]:
            raise ValueError(f"Repeat {seed} provenance mismatch: {model_id} activation hash")
        if str(model.get("metadata_sha256", "")) != manifest_sha256:
            raise ValueError(f"Repeat {seed} manifest hash provenance mismatch in config")
        if model.get("fixed_baseline") != FROZEN_FIXED_BASELINE:
            raise ValueError(f"Repeat {seed} provenance mismatch: {model_id} fixed baseline")
        normalized_models.append(
            {
                "model_id": model_id,
                "layers": frozen["layers"],
                "activations_sha256": frozen["activations_sha256"],
                "fixed_baseline": FROZEN_FIXED_BASELINE,
            }
        )
    return {"models": normalized_models, **expected_fields}


def _validate_result_provenance(
    result: Mapping[str, Any],
    *,
    seed: int,
    result_path: Path,
    manifest_sha256: str,
    reference_identity: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    config = _declared_config(result, result_path, seed)
    config_identity = _validate_frozen_config(
        config, seed=seed, manifest_sha256=manifest_sha256
    )
    identity = _result_identity(result)
    if identity["pipeline_protocol"] != NESTED_PIPELINE_PROTOCOL:
        raise ValueError(f"Repeat {seed} provenance mismatch: pipeline protocol")
    if identity["selection_implementation"] != NESTED_SELECTION_IMPLEMENTATION:
        raise ValueError(f"Repeat {seed} provenance mismatch: selection implementation")
    if identity["folds"] != list(FROZEN_FOLDS):
        raise ValueError(f"Repeat {seed} provenance mismatch: outer folds")
    if identity["templates"] != list(FROZEN_TEMPLATES):
        raise ValueError(f"Repeat {seed} provenance mismatch: templates")
    if identity["current_test_fold"] != FROZEN_CURRENT_TEST_FOLD:
        raise ValueError(f"Repeat {seed} provenance mismatch: current test fold")
    if identity["target"] != FROZEN_TARGET or identity["positive_label"] != FROZEN_POSITIVE_LABEL:
        raise ValueError(f"Repeat {seed} provenance mismatch: labels")
    if identity["classifier_seed"] != FROZEN_CLASSIFIER_SEED:
        raise ValueError(f"Repeat {seed} provenance mismatch: classifier seed")
    if identity["classifier_grid"] != list(FROZEN_CLASSIFIER_GRID):
        raise ValueError(f"Repeat {seed} provenance mismatch: classifier grid")
    outer_metrics_used = result.get("selection_definition", {}).get(
        "outer_test_metrics_used_for_selection"
    )
    if outer_metrics_used is not False:
        raise ValueError(f"Repeat {seed} provenance permits outer-test selection")
    declared_seed = result.get("assignment_seed")
    if declared_seed is None or int(declared_seed) != seed:
        raise ValueError(f"Repeat {seed} provenance mismatch: assignment seed")
    model_ids = [str(model["model_id"]) for model in identity["models"]]
    if set(model_ids) != set(FROZEN_MODEL_ORDER) or len(model_ids) != len(FROZEN_MODEL_ORDER):
        raise ValueError(f"Repeat {seed} provenance mismatch: exact frozen models")
    models_by_id = {str(model["model_id"]): model for model in identity["models"]}
    for model_id in FROZEN_MODEL_ORDER:
        model = models_by_id[model_id]
        frozen = FROZEN_MODELS[model_id]
        if model["layers"] != frozen["layers"]:
            raise ValueError(f"Repeat {seed} provenance mismatch: {model_id} layers")
        if not set(model["layers"]).issubset(set(model["available_layers"])):
            raise ValueError(f"Repeat {seed} provenance mismatch: {model_id} available layers")
        if model["activations_sha256"] != frozen["activations_sha256"]:
            raise ValueError(f"Repeat {seed} provenance mismatch: {model_id} activation hash")
    expected_activation_hashes = {
        model_id: str(FROZEN_MODELS[model_id]["activations_sha256"])
        for model_id in FROZEN_MODEL_ORDER
    }
    if identity["activation_sha256_by_model"] != expected_activation_hashes:
        raise ValueError(f"Repeat {seed} provenance mismatch: activation hashes")
    metadata_hashes = {
        str(key): str(value) for key, value in result.get("metadata_sha256_by_model", {}).items()
    }
    expected_metadata = {model_id: manifest_sha256 for model_id in model_ids}
    if metadata_hashes != expected_metadata:
        raise ValueError(f"Repeat {seed} manifest hash provenance mismatch")
    for model in result["models"]:
        if str(model.get("metadata_sha256", "")) != manifest_sha256:
            raise ValueError(f"Repeat {seed} model manifest hash provenance mismatch")
    identity["declared_config_identity"] = config_identity
    if reference_identity is not None and identity != reference_identity:
        differing = sorted(key for key in identity if identity[key] != reference_identity.get(key))
        raise ValueError(
            f"Repeat {seed} provenance mismatch across repeats: {', '.join(differing)}"
        )
    return identity


def _repeat_endpoints(
    result: Mapping[str, Any],
    *,
    seed: int,
    model_ids: Sequence[str],
    templates: Sequence[str],
) -> List[Dict[str, Any]]:
    expected = {(model_id, template) for model_id in model_ids for template in templates}
    endpoints: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in result.get("paired_comparisons", []):
        if str(row.get("run_id")) != "nested":
            continue
        key = (str(row["model_id"]), str(row["eval_template"]))
        if key not in expected:
            raise ValueError(f"Repeat {seed} has unexpected nested endpoint {key}")
        if key in endpoints:
            raise ValueError(f"Repeat {seed} has duplicate nested endpoint {key}")
        id_accuracy = float(row["id_accuracy"])
        mixed_accuracy = float(row["mixed_accuracy"])
        delta = float(row["mixed_minus_id"])
        if not all(math.isfinite(value) for value in (id_accuracy, mixed_accuracy, delta)):
            raise ValueError(f"Repeat {seed} has non-finite endpoint {key}")
        if not math.isclose(delta, mixed_accuracy - id_accuracy, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Repeat {seed} endpoint arithmetic mismatch {key}")
        endpoints[key] = {
            "assignment_seed": seed,
            "model_id": key[0],
            "eval_template": key[1],
            "paired_n": int(row["paired_n"]),
            "id_accuracy": id_accuracy,
            "mixed_accuracy": mixed_accuracy,
            "mixed_minus_id": delta,
        }
    if set(endpoints) != expected:
        raise ValueError(
            f"Repeat {seed} nested endpoints incomplete: "
            f"expected={sorted(expected)} observed={sorted(endpoints)}"
        )
    return [endpoints[key] for key in sorted(endpoints)]


def _outer_selections(
    result: Mapping[str, Any],
    *,
    seed: int,
    identity: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    folds = identity["folds"]
    grid = {canonical_json(config) for config in identity["classifier_grid"]}
    output: List[Dict[str, Any]] = []
    for model in result["models"]:
        model_id = str(model["model_id"])
        allowed_layers = {int(layer) for layer in model["layers"]}
        expected_candidates = {
            (layer, canonical_json(config))
            for layer in allowed_layers
            for config in identity["classifier_grid"]
        }
        candidate_folds: set[int] = set()
        candidates_by_fold: Dict[int, List[Dict[str, Any]]] = {}
        for summary in model.get("candidate_summaries", []):
            fold = int(summary["outer_test_fold"])
            if fold not in folds or fold in candidate_folds:
                raise ValueError(f"Repeat {seed} malformed candidate summary for {model_id}")
            candidate_folds.add(fold)
            outer_index = folds.index(fold)
            validation_fold = folds[(outer_index - 1) % len(folds)]
            expected_train = [item for item in folds if item not in {fold, validation_fold}]
            if int(summary["inner_validation_fold"]) != validation_fold:
                raise ValueError(f"Repeat {seed} candidate validation rotation changed")
            if [int(item) for item in summary["inner_train_folds"]] != expected_train:
                raise ValueError(f"Repeat {seed} candidate training folds changed")
            replay_candidates: List[Dict[str, Any]] = []
            for candidate in summary["candidates"]:
                try:
                    id_accuracy = float(candidate["id_validation_accuracy"])
                    cf_accuracy = float(candidate["cf_validation_accuracy"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Repeat {seed} candidate metrics changed for {model_id}/fold-{fold}"
                    ) from exc
                if not math.isfinite(id_accuracy) or not math.isfinite(cf_accuracy):
                    raise ValueError(
                        f"Repeat {seed} candidate metrics changed for {model_id}/fold-{fold}"
                    )
                replay_candidates.append(
                    {
                        "layer": int(candidate["layer"]),
                        "config": dict(candidate["config"]),
                        "metrics": {
                            "id_validation": {"accuracy": id_accuracy},
                            "cf_validation": {"accuracy": cf_accuracy},
                        },
                    }
                )
            observed_candidates = {
                (candidate["layer"], canonical_json(candidate["config"]))
                for candidate in replay_candidates
            }
            if observed_candidates != expected_candidates or len(summary["candidates"]) != len(
                expected_candidates
            ):
                raise ValueError(f"Repeat {seed} candidate grid changed for {model_id}")
            candidates_by_fold[fold] = replay_candidates
        if candidate_folds != set(folds):
            raise ValueError(f"Repeat {seed} candidate summaries incomplete for {model_id}")
        observed: set[Tuple[str, int]] = set()
        for row in model.get("selections", []):
            if str(row.get("run_id")) != "nested":
                continue
            if str(row.get("model_id", "")) != model_id:
                raise ValueError(f"Repeat {seed} selection model mismatch for {model_id}")
            protocol = str(row["selection_protocol"])
            fold = int(row["outer_test_fold"])
            key = (protocol, fold)
            if protocol not in PRIMARY_PROTOCOLS or fold not in folds or key in observed:
                raise ValueError(f"Repeat {seed} malformed outer selection for {model_id}: {key}")
            observed.add(key)
            outer_index = folds.index(fold)
            validation_fold = folds[(outer_index - 1) % len(folds)]
            expected_train = [item for item in folds if item not in {fold, validation_fold}]
            expected_refit = [item for item in folds if item != fold]
            if int(row["inner_validation_fold"]) != validation_fold:
                raise ValueError(f"Repeat {seed} inner-validation rotation changed")
            if [int(item) for item in row["inner_train_folds"]] != expected_train:
                raise ValueError(f"Repeat {seed} inner-training folds changed")
            if [int(item) for item in row["refit_folds"]] != expected_refit:
                raise ValueError(f"Repeat {seed} refit folds changed")
            layer = int(row["layer"])
            config = dict(row["config"])
            if layer not in allowed_layers or canonical_json(config) not in grid:
                raise ValueError(f"Repeat {seed} selected config is outside the frozen grid")
            winner = select_row(candidates_by_fold[fold], protocol)
            winner_identity = (int(winner["layer"]), canonical_json(winner["config"]))
            if (layer, canonical_json(config)) != winner_identity:
                raise ValueError(
                    f"Repeat {seed} selection is not replay winner for "
                    f"{model_id}/{protocol}/fold-{fold}"
                )
            expected_id = float(winner["metrics"]["id_validation"]["accuracy"])
            expected_cf = float(winner["metrics"]["cf_validation"]["accuracy"])
            expected_score = float(selection_score(winner["metrics"], protocol))
            reported = (
                float(row["id_validation_accuracy"]),
                float(row["cf_validation_accuracy"]),
                float(row["selection_score"]),
            )
            expected_metrics = (expected_id, expected_cf, expected_score)
            if not all(
                math.isfinite(value)
                and math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-12)
                for value, expected in zip(reported, expected_metrics)
            ):
                raise ValueError(
                    f"Repeat {seed} replay objective mismatch for "
                    f"{model_id}/{protocol}/fold-{fold}"
                )
            output.append(
                {
                    "assignment_seed": seed,
                    "model_id": model_id,
                    "selection_protocol": protocol,
                    "outer_test_fold": fold,
                    "inner_validation_fold": validation_fold,
                    "layer": layer,
                    "config": config,
                    "selection_score": expected_score,
                    "id_validation_accuracy": expected_id,
                    "cf_validation_accuracy": expected_cf,
                }
            )
        expected = {(protocol, fold) for protocol in PRIMARY_PROTOCOLS for fold in folds}
        if observed != expected:
            raise ValueError(f"Repeat {seed} outer selections incomplete for {model_id}")
    return sorted(
        output,
        key=lambda row: (
            row["assignment_seed"],
            row["model_id"],
            row["selection_protocol"],
            row["outer_test_fold"],
        ),
    )


def _endpoint_summaries(repeats: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for row in repeats:
        grouped[(str(row["model_id"]), str(row["eval_template"]))].append(row)
    output = []
    for (model_id, template), rows in sorted(grouped.items()):
        ordered = sorted(rows, key=lambda row: int(row["assignment_seed"]))
        values = np.asarray([float(row["mixed_minus_id"]) for row in ordered], dtype=np.float64)
        if len(values) != len(REPEAT_SEEDS):
            raise ValueError(f"Endpoint {(model_id, template)} does not have R=5 repeats")
        q025, q975 = np.quantile(values, [0.025, 0.975])
        output.append(
            {
                "model_id": model_id,
                "eval_template": template,
                "repeat_count": len(values),
                "mixed_minus_id_by_repeat": [
                    {
                        "assignment_seed": int(row["assignment_seed"]),
                        "value": float(row["mixed_minus_id"]),
                    }
                    for row in ordered
                ],
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "empirical_percentiles": {
                    "q025": float(q025),
                    "q975": float(q975),
                    "method": "linear",
                    "descriptive_only": True,
                },
                "protocol_win_rate": {
                    "mixed_selected": float(np.mean(values > 0.0)),
                    "id_selected": float(np.mean(values < 0.0)),
                    "tie": float(np.mean(values == 0.0)),
                },
            }
        )
    return output


def _configuration_frequencies(
    selections: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, int, str], List[Mapping[str, Any]]] = defaultdict(list)
    for row in selections:
        key = (
            str(row["model_id"]),
            str(row["selection_protocol"]),
            int(row["layer"]),
            canonical_json(row["config"]),
        )
        grouped[key].append(row)
    denominator = len(REPEAT_SEEDS) * 5
    return [
        {
            "model_id": key[0],
            "selection_protocol": key[1],
            "layer": key[2],
            "config": json.loads(key[3]),
            "selection_count": len(rows),
            "selection_frequency": float(len(rows) / denominator),
            "repeat_count": len({int(row["assignment_seed"]) for row in rows}),
            "repeat_frequency": float(
                len({int(row["assignment_seed"]) for row in rows}) / len(REPEAT_SEEDS)
            ),
        }
        for key, rows in sorted(grouped.items())
    ]


def aggregate_repeated_nested_selection(
    *,
    prepare_summary_path: Path,
    result_paths: Mapping[int, Path],
) -> Dict[str, Any]:
    index = read_json(prepare_summary_path)
    manifest_records = _manifest_records(index)
    normalized_paths = {int(seed): Path(path) for seed, path in result_paths.items()}
    if set(normalized_paths) != set(REPEAT_SEEDS):
        raise ValueError(f"Aggregate requires result seeds {list(REPEAT_SEEDS)}")

    reference_identity: Optional[Dict[str, Any]] = None
    repeat_records: List[Dict[str, Any]] = []
    endpoints: List[Dict[str, Any]] = []
    selections: List[Dict[str, Any]] = []
    for seed in REPEAT_SEEDS:
        result_path = normalized_paths[seed]
        result = read_json(result_path)
        manifest_hash = str(manifest_records[seed]["manifest_sha256"])
        identity = _validate_result_provenance(
            result,
            seed=seed,
            result_path=result_path,
            manifest_sha256=manifest_hash,
            reference_identity=reference_identity,
        )
        if reference_identity is None:
            reference_identity = identity
        model_ids = [str(model["model_id"]) for model in identity["models"]]
        repeat_endpoints = _repeat_endpoints(
            result,
            seed=seed,
            model_ids=model_ids,
            templates=identity["templates"],
        )
        repeat_selections = _outer_selections(
            result,
            seed=seed,
            identity=identity,
        )
        endpoints.extend(repeat_endpoints)
        selections.extend(repeat_selections)
        repeat_records.append(
            {
                "assignment_seed": seed,
                "manifest": str(manifest_records[seed]["manifest"]),
                "manifest_sha256": manifest_hash,
                "assignment_sha256": str(manifest_records[seed]["assignment_sha256"]),
                "nested_result": str(result_path.resolve()),
                "nested_result_sha256": file_sha256(result_path),
                "endpoints": repeat_endpoints,
            }
        )
    assert reference_identity is not None
    return {
        "protocol": AGGREGATE_PROTOCOL,
        "source_prepare_protocol": PREPARE_PROTOCOL,
        "nested_pipeline_protocol": NESTED_PIPELINE_PROTOCOL,
        "repeat_count": len(REPEAT_SEEDS),
        "repeat_seeds": list(REPEAT_SEEDS),
        "interval_interpretation": (
            "R=5 empirical 2.5th-97.5th percentile intervals are descriptive only; "
            "they are not inferential confidence intervals."
        ),
        "outer_test_metrics_used_for_selection": False,
        "aggregation_is_read_only": True,
        "templates": reference_identity["templates"],
        "folds": reference_identity["folds"],
        "classifier_grid": reference_identity["classifier_grid"],
        "models": reference_identity["models"],
        "repeats": repeat_records,
        "mixed_minus_id_summaries": _endpoint_summaries(endpoints),
        "outer_fold_selected_configs": selections,
        "cross_repeat_configuration_frequencies": _configuration_frequencies(selections),
    }


def _report_config(layer: int, config: Mapping[str, Any]) -> str:
    classifier = str(config["classifier"])
    if classifier == "ridge":
        parameter = f"alpha={float(config['alpha']):g}"
    else:
        parameter = f"C={float(config['C']):g}"
    return f"L{int(layer)} {classifier} {parameter}"


def render_repeated_nested_report(result: Mapping[str, Any]) -> str:
    if result.get("protocol") != AGGREGATE_PROTOCOL:
        raise ValueError("Repeated report requires the canonical aggregate protocol")
    lines = [
        "# Phase 40 FEVER Repeated Nested Selection",
        "",
        "Five component-fold assignments rerun the complete frozen nested-selection pipeline.",
        "The R=5 empirical percentiles below are descriptive only; they are not confidence intervals.",
        "No outer-test metric was used for selection.",
        "",
        "## Mixed Minus ID by Assignment",
        "",
        "| model | template | mean | median | min | max | q2.5 | q97.5 | mixed wins | ID wins | ties |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["mixed_minus_id_summaries"]:
        percentiles = row["empirical_percentiles"]
        wins = row["protocol_win_rate"]
        lines.append(
            "| {model} | {template} | {mean:.4f} | {median:.4f} | {minimum:.4f} | "
            "{maximum:.4f} | {q025:.4f} | {q975:.4f} | {mixed:.2f} | {id_rate:.2f} | "
            "{tie:.2f} |".format(
                model=row["model_id"],
                template=row["eval_template"],
                mean=float(row["mean"]),
                median=float(row["median"]),
                minimum=float(row["min"]),
                maximum=float(row["max"]),
                q025=float(percentiles["q025"]),
                q975=float(percentiles["q975"]),
                mixed=float(wins["mixed_selected"]),
                id_rate=float(wins["id_selected"]),
                tie=float(wins["tie"]),
            )
        )

    lines.extend(
        [
            "",
            "## Cross-Repeat Configuration Frequencies",
            "",
            "| model | protocol | selected configuration | folds | frequency | repeats |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    frequencies = sorted(
        result["cross_repeat_configuration_frequencies"],
        key=lambda row: (
            str(row["model_id"]),
            str(row["selection_protocol"]),
            -int(row["selection_count"]),
            int(row["layer"]),
            canonical_json(row["config"]),
        ),
    )
    for row in frequencies:
        lines.append(
            f"| {row['model_id']} | {row['selection_protocol']} | "
            f"`{_report_config(row['layer'], row['config'])}` | "
            f"{int(row['selection_count'])}/25 | {float(row['selection_frequency']):.2f} | "
            f"{int(row['repeat_count'])}/5 |"
        )

    lines.extend(
        [
            "",
            "## Every Outer-Fold Selection",
            "",
            "| assignment | model | protocol | fold | selected configuration | selection score | ID dev | shift dev |",
            "|---:|---|---|---:|---|---:|---:|---:|",
        ]
    )
    for row in result["outer_fold_selected_configs"]:
        lines.append(
            f"| {int(row['assignment_seed'])} | {row['model_id']} | "
            f"{row['selection_protocol']} | {int(row['outer_test_fold'])} | "
            f"`{_report_config(row['layer'], row['config'])}` | "
            f"{float(row['selection_score']):.4f} | "
            f"{float(row['id_validation_accuracy']):.4f} | "
            f"{float(row['cf_validation_accuracy']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- Repeat seeds: `{result['repeat_seeds']}`.",
            f"- Nested pipeline protocol: `{result['nested_pipeline_protocol']}`.",
            f"- Aggregation is read-only: `{str(result['aggregation_is_read_only']).lower()}`.",
            f"- Outer-test metrics used for selection: `{str(result['outer_test_metrics_used_for_selection']).lower()}`.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_seed_path(value: str) -> Tuple[int, Path]:
    seed_text, separator, path_text = value.partition("=")
    if not separator or not path_text:
        raise argparse.ArgumentTypeError("Expected SEED=PATH")
    try:
        seed = int(seed_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected integer SEED in SEED=PATH") from exc
    return seed, Path(path_text)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="write five seeded manifests")
    prepare.add_argument("--source", required=True)
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--summary-output", required=True)
    prepare.add_argument("--primary-template", default="claim_plain")
    prepare.add_argument(
        "--filename-template",
        default="fever_phase40_page_folds_seed_{seed}_v1.jsonl",
    )
    prepare.add_argument("--quiet", action="store_true")

    aggregate = subparsers.add_parser("aggregate", help="aggregate five nested results")
    aggregate.add_argument("--prepare-summary", required=True)
    aggregate.add_argument("--result", action="append", type=parse_seed_path, required=True)
    aggregate.add_argument("--output-json", required=True)
    aggregate.add_argument("--report-md")
    aggregate.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.command == "prepare":
        result = prepare_repeated_manifests(
            source=Path(args.source),
            output_dir=Path(args.output_dir),
            primary_template=args.primary_template,
            filename_template=args.filename_template,
        )
        write_json(result, Path(args.summary_output))
    else:
        result_paths: Dict[int, Path] = {}
        for seed, path in args.result:
            if seed in result_paths:
                raise ValueError(f"Duplicate --result seed {seed}")
            result_paths[seed] = path
        result = aggregate_repeated_nested_selection(
            prepare_summary_path=Path(args.prepare_summary),
            result_paths=result_paths,
        )
        write_json(result, Path(args.output_json))
        if args.report_md:
            report_path = Path(args.report_md)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(render_repeated_nested_report(result), encoding="utf-8")
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
