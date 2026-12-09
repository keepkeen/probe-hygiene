"""Fixed FEVER regularization paths on untouched page-component outer folds."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)

from probe_hygiene.activations import sha256_file
from probe_hygiene.robustness_controls import build_classifier
from probe_hygiene.threshold_margin_audit import decision_scores

AUDIT_PROTOCOL = "phase40_fever_nested_regularization_path_v1"
FOLD_PROTOCOL = "phase38_all_evidence_page_component_disjoint_v2"
FOLDS = (0, 1, 2, 3, 4)
LAYERS = (14, 28)
TEMPLATES = ("claim_plain", "fact_check", "verification_question")
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
LOGISTIC_CS = (0.01, 0.1, 1.0)
MARGIN_QUANTILES = (
    ("q00", 0.0),
    ("q01", 0.01),
    ("q05", 0.05),
    ("q25", 0.25),
    ("q50", 0.5),
    ("q75", 0.75),
    ("q95", 0.95),
    ("q99", 0.99),
    ("q100", 1.0),
)
SCALAR_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "auroc",
    "auprc",
    "predicted_positive_rate",
    "false_positive_rate",
    "false_negative_rate",
    "score_mean",
    "score_std",
    "pr_absolute_margin_lt_1e-3",
    "pr_absolute_margin_lt_1e-2",
)
FROZEN_MODEL_IDS = ("qwen25_7b", "llama31_8b")
MAX_CANDIDATE_WORKERS = 2


def canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def write_json_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def classifier_grid() -> List[Dict[str, Any]]:
    return [
        *[{"classifier": "ridge", "alpha": float(alpha)} for alpha in RIDGE_ALPHAS],
        *[{"classifier": "logistic", "C": float(c_value)} for c_value in LOGISTIC_CS],
    ]


def config_id(config: Mapping[str, Any]) -> str:
    classifier = str(config["classifier"])
    if classifier == "ridge":
        return f"ridge_alpha_{float(config['alpha']):g}"
    return f"logistic_C_{float(config['C']):g}"


def row_fold(row: Mapping[str, Any]) -> int:
    value = row.get("semantic_fold", row.get("fold"))
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid or missing semantic fold: {value!r}") from error


def evidence_pages(row: Mapping[str, Any]) -> List[str]:
    pages = row.get("evidence_wiki_urls", [])
    if isinstance(pages, str):
        pages = [pages]
    output = {str(item) for item in pages if item is not None and str(item).strip()}
    single_value = row.get("evidence_wiki_url")
    if single_value is not None and str(single_value).strip():
        output.add(str(single_value))
    return sorted(output)


def validate_config(config: Mapping[str, Any]) -> None:
    if tuple(int(item) for item in config.get("folds", FOLDS)) != FOLDS:
        raise ValueError(f"Phase 40 requires folds {list(FOLDS)} in order")
    if tuple(str(item) for item in config.get("templates", TEMPLATES)) != TEMPLATES:
        raise ValueError(f"Phase 40 requires templates {list(TEMPLATES)} in order")
    if str(config.get("fold_protocol", "")) != FOLD_PROTOCOL:
        raise ValueError(f"Phase 40 requires fold_protocol={FOLD_PROTOCOL}")
    ridge = tuple(float(item) for item in config.get("ridge_alphas", RIDGE_ALPHAS))
    logistic = tuple(float(item) for item in config.get("logistic_cs", LOGISTIC_CS))
    if ridge != RIDGE_ALPHAS or logistic != LOGISTIC_CS:
        raise ValueError("Phase 40 regularization grid does not match the frozen design")
    models = config.get("models")
    if not isinstance(models, list) or any(not isinstance(item, Mapping) for item in models):
        raise ValueError("models must be a list of model specifications")
    model_ids = [str(item.get("model_id", "")) for item in models]
    if len(model_ids) != len(FROZEN_MODEL_IDS) or set(model_ids) != set(FROZEN_MODEL_IDS):
        raise ValueError(f"Phase 40 requires exactly the frozen model set {list(FROZEN_MODEL_IDS)}")
    for model_spec in models:
        model_id = str(model_spec["model_id"])
        for field in ("activations_sha256", "metadata_sha256"):
            expected_hash = model_spec.get(field)
            if (
                not isinstance(expected_hash, str)
                or len(expected_hash) != 64
                or any(character not in "0123456789abcdefABCDEF" for character in expected_hash)
            ):
                raise ValueError(f"{model_id} requires a valid 64-character {field} SHA-256")


def validate_manifest(
    rows: Sequence[Mapping[str, Any]],
    *,
    target: str,
    positive_label: str,
) -> Dict[str, Any]:
    if not rows:
        raise ValueError("Metadata manifest is empty")
    by_semantic: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    rows_by_template: Counter[str] = Counter()
    rows_by_fold_template: Dict[int, Counter[str]] = defaultdict(Counter)
    seen_pairs = set()
    component_folds: Dict[str, set[int]] = defaultdict(set)
    page_folds: Dict[str, set[int]] = defaultdict(set)
    labels = set()
    for row in rows:
        semantic_id = str(row.get("semantic_id", ""))
        template = str(row.get("template_id", ""))
        component = str(row.get("page_component", ""))
        label = str(row.get(target, ""))
        fold = row_fold(row)
        if not semantic_id or not component or not label:
            raise ValueError("Every metadata row needs semantic_id, page_component, and target")
        if str(row.get("fold_protocol", "")) != FOLD_PROTOCOL:
            raise ValueError(f"Every metadata row must use {FOLD_PROTOCOL}")
        if template not in TEMPLATES or fold not in FOLDS:
            raise ValueError(f"Unexpected template/fold pair: {template}/{fold}")
        pair = (semantic_id, template)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate semantic/template row: {pair}")
        seen_pairs.add(pair)
        labels.add(label)
        by_semantic[semantic_id].append(row)
        rows_by_template[template] += 1
        rows_by_fold_template[fold][template] += 1
        component_folds[component].add(fold)
        for page in evidence_pages(row):
            page_folds[page].add(fold)

    if len(labels) != 2 or positive_label not in labels:
        raise ValueError("The audit requires binary targets including positive_label")
    for semantic_id, group in by_semantic.items():
        templates = {str(row["template_id"]) for row in group}
        folds = {row_fold(row) for row in group}
        group_labels = {str(row[target]) for row in group}
        components = {str(row["page_component"]) for row in group}
        if templates != set(TEMPLATES):
            raise ValueError(f"Semantic item {semantic_id} does not have all three templates")
        if len(folds) != 1 or len(group_labels) != 1 or len(components) != 1:
            raise ValueError(f"Semantic item {semantic_id} is inconsistent across templates")
    overlapping_components = sorted(
        component for component, folds in component_folds.items() if len(folds) != 1
    )
    overlapping_pages = sorted(page for page, folds in page_folds.items() if len(folds) != 1)
    if overlapping_components or overlapping_pages:
        raise ValueError("Page components or evidence pages cross outer folds")

    fold_label_counts: Dict[str, Dict[str, Dict[str, int]]] = {}
    for fold in FOLDS:
        fold_label_counts[str(fold)] = {}
        for template in TEMPLATES:
            counts = Counter(
                str(row[target])
                for row in rows
                if row_fold(row) == fold and str(row["template_id"]) == template
            )
            if set(counts) != labels:
                raise ValueError(f"Fold {fold}/{template} does not contain both target labels")
            fold_label_counts[str(fold)][template] = dict(sorted(counts.items()))

    return {
        "metadata_row_count": int(len(rows)),
        "semantic_item_count": int(len(by_semantic)),
        "page_component_count": int(len(component_folds)),
        "evidence_page_count": int(len(page_folds)),
        "rows_by_template": {template: int(rows_by_template[template]) for template in TEMPLATES},
        "rows_by_fold_and_template": {
            str(fold): {
                template: int(rows_by_fold_template[fold][template]) for template in TEMPLATES
            }
            for fold in FOLDS
        },
        "label_counts_by_fold_and_template": fold_label_counts,
        "every_semantic_has_exactly_three_templates": True,
        "semantic_fold_label_component_consistent": True,
        "cross_fold_page_component_overlap": 0,
        "cross_fold_evidence_page_overlap": 0,
    }


def indices_for(
    rows: Sequence[Mapping[str, Any]],
    *,
    template: str,
    folds: Sequence[int],
) -> np.ndarray:
    fold_set = {int(item) for item in folds}
    return np.asarray(
        [
            index
            for index, row in enumerate(rows)
            if str(row["template_id"]) == template and row_fold(row) in fold_set
        ],
        dtype=np.int64,
    )


def split_values(rows: Sequence[Mapping[str, Any]], indices: np.ndarray, field: str) -> set[str]:
    return {str(rows[int(index)].get(field, "")) for index in indices.tolist()}


def split_pages(rows: Sequence[Mapping[str, Any]], indices: np.ndarray) -> set[str]:
    return {page for index in indices.tolist() for page in evidence_pages(rows[int(index)])}


def build_outer_splits(
    rows: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[int, Any], List[Dict[str, Any]]]:
    splits: Dict[int, Any] = {}
    invariant_rows: List[Dict[str, Any]] = []
    for outer_fold in FOLDS:
        train_folds = [fold for fold in FOLDS if fold != outer_fold]
        train = indices_for(rows, template=TEMPLATES[0], folds=train_folds)
        evaluation = {
            template: indices_for(rows, template=template, folds=[outer_fold])
            for template in TEMPLATES
        }
        eval_union = np.concatenate([evaluation[template] for template in TEMPLATES])
        train_rows = set(train.tolist())
        eval_rows = set(eval_union.tolist())
        semantic_overlap = split_values(rows, train, "semantic_id") & split_values(
            rows, eval_union, "semantic_id"
        )
        component_overlap = split_values(rows, train, "page_component") & split_values(
            rows, eval_union, "page_component"
        )
        page_overlap = split_pages(rows, train) & split_pages(rows, eval_union)
        if train_rows & eval_rows or semantic_overlap or component_overlap or page_overlap:
            raise ValueError(f"Outer fold {outer_fold} leaks into training")
        if not len(train) or any(not len(value) for value in evaluation.values()):
            raise ValueError(f"Outer fold {outer_fold} has an empty train/evaluation slice")
        splits[outer_fold] = {"train": train, "evaluation": evaluation}
        invariant_rows.append(
            {
                "outer_fold": int(outer_fold),
                "train_folds": train_folds,
                "train_template": TEMPLATES[0],
                "train_row_count": int(len(train)),
                "eval_row_count_by_template": {
                    template: int(len(evaluation[template])) for template in TEMPLATES
                },
                "train_row_indices_sha256": canonical_json_sha256(train.tolist()),
                "eval_row_indices_sha256_by_template": {
                    template: canonical_json_sha256(evaluation[template].tolist())
                    for template in TEMPLATES
                },
                "outer_fold_absent_from_train": all(
                    row_fold(rows[int(index)]) != outer_fold for index in train.tolist()
                ),
                "train_eval_row_overlap": 0,
                "train_eval_semantic_overlap": 0,
                "train_eval_page_component_overlap": 0,
                "train_eval_evidence_page_overlap": 0,
            }
        )
    return splits, invariant_rows


def optional_rate(numerator: int, denominator: int) -> Optional[float]:
    return float(numerator / denominator) if denominator else None


def prediction_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    *,
    positive_label: str,
) -> Dict[str, Any]:
    binary_true = np.asarray(
        [str(item) == positive_label for item in y_true.tolist()], dtype=np.int64
    )
    binary_pred = np.asarray(
        [str(item) == positive_label for item in y_pred.tolist()], dtype=np.int64
    )
    tp = int(np.sum((binary_true == 1) & (binary_pred == 1)))
    fp = int(np.sum((binary_true == 0) & (binary_pred == 1)))
    tn = int(np.sum((binary_true == 0) & (binary_pred == 0)))
    fn = int(np.sum((binary_true == 1) & (binary_pred == 0)))
    margins = np.abs(np.asarray(scores, dtype=np.float64))
    quantile_values = np.quantile(margins, [probability for _, probability in MARGIN_QUANTILES])
    ranking_available = len(set(binary_true.tolist())) == 2
    return {
        "n": int(len(y_true)),
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "auroc": float(roc_auc_score(binary_true, scores)) if ranking_available else None,
        "auprc": (
            float(average_precision_score(binary_true, scores)) if ranking_available else None
        ),
        "predicted_positive_rate": float(np.mean(binary_pred)),
        "false_positive_rate": optional_rate(fp, fp + tn),
        "false_negative_rate": optional_rate(fn, fn + tp),
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores, ddof=0)),
        "absolute_margin_quantiles": {
            name: float(value)
            for (name, _), value in zip(MARGIN_QUANTILES, quantile_values.tolist())
        },
        "pr_absolute_margin_lt_1e-3": float(np.mean(margins < 1e-3)),
        "pr_absolute_margin_lt_1e-2": float(np.mean(margins < 1e-2)),
    }


def run_candidate_group(
    task: Tuple[int, int],
    *,
    configurations: Sequence[Mapping[str, Any]],
    activations: np.ndarray,
    layer_positions: Mapping[int, int],
    rows: Sequence[Mapping[str, Any]],
    splits: Mapping[int, Any],
    target: str,
    positive_label: str,
    seed: int,
    model_id: str,
) -> List[Dict[str, Any]]:
    outer_fold, layer = task
    train = splits[outer_fold]["train"]
    x_train = activations[train, layer_positions[layer], :]
    y_train = np.asarray([str(rows[int(index)][target]) for index in train.tolist()])
    trained_models = []
    for config in configurations:
        model = build_classifier(config, seed + outer_fold)
        model.fit(x_train, y_train)
        trained_models.append((config, model))

    metrics_by_config_template: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for template in TEMPLATES:
        evaluation = splits[outer_fold]["evaluation"][template]
        x_eval = activations[evaluation, layer_positions[layer], :]
        y_true = np.asarray([str(rows[int(index)][target]) for index in evaluation.tolist()])
        for config, model in trained_models:
            y_pred = np.asarray(model.predict(x_eval))
            scores = decision_scores(model, x_eval, positive_label)
            metrics_by_config_template[(config_id(config), template)] = prediction_metrics(
                y_true,
                y_pred,
                scores,
                positive_label=positive_label,
            )

    output: List[Dict[str, Any]] = []
    for config in configurations:
        for template in TEMPLATES:
            output.append(
                {
                    "model_id": model_id,
                    "outer_fold": int(outer_fold),
                    "train_folds": [fold for fold in FOLDS if fold != outer_fold],
                    "train_template": TEMPLATES[0],
                    "eval_template": template,
                    "layer": int(layer),
                    "config_id": config_id(config),
                    "config": dict(config),
                    **metrics_by_config_template[(config_id(config), template)],
                }
            )
    return output


def weighted_metric(rows: Sequence[Mapping[str, Any]], metric: str) -> Optional[float]:
    available = [row for row in rows if row[metric] is not None]
    denominator = sum(int(row["n"]) for row in available)
    if not denominator:
        return None
    return float(sum(int(row["n"]) * float(row[metric]) for row in available) / denominator)


def aggregate_metrics(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, int, str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row["model_id"]),
            int(row["layer"]),
            str(row["config_id"]),
            str(row["eval_template"]),
        )
        grouped[key].append(row)
    output: List[Dict[str, Any]] = []
    for key in sorted(grouped):
        group = sorted(grouped[key], key=lambda row: int(row["outer_fold"]))
        first = group[0]
        weighted_mean_of_fold_quantiles = {
            name: float(
                sum(int(row["n"]) * float(row["absolute_margin_quantiles"][name]) for row in group)
                / sum(int(row["n"]) for row in group)
            )
            for name, _ in MARGIN_QUANTILES
        }
        output.append(
            {
                "model_id": key[0],
                "layer": key[1],
                "config_id": key[2],
                "config": dict(first["config"]),
                "eval_template": key[3],
                "fold_count": int(len(group)),
                "outer_folds": [int(row["outer_fold"]) for row in group],
                "n": int(sum(int(row["n"]) for row in group)),
                "aggregation": "outer_fold_size_weighted_mean",
                **{metric: weighted_metric(group, metric) for metric in SCALAR_METRICS},
                "weighted_mean_of_fold_quantiles": weighted_mean_of_fold_quantiles,
                "true_positive": int(sum(int(row["true_positive"]) for row in group)),
                "false_positive": int(sum(int(row["false_positive"]) for row in group)),
                "true_negative": int(sum(int(row["true_negative"]) for row in group)),
                "false_negative": int(sum(int(row["false_negative"]) for row in group)),
            }
        )
    return output


def load_model_state(
    model_spec: Mapping[str, Any],
    *,
    base_dir: Path,
    target: str,
    positive_label: str,
) -> Dict[str, Any]:
    model_id = str(model_spec.get("model_id", ""))
    if not model_id:
        raise ValueError("Every model needs model_id")
    activation_path = resolve_path(base_dir, str(model_spec["activations"]))
    metadata_path = resolve_path(base_dir, str(model_spec["metadata"]))
    activation_sha256 = sha256_file(activation_path)
    metadata_sha256 = sha256_file(metadata_path)
    expected_activation = str(model_spec["activations_sha256"]).lower()
    if expected_activation != activation_sha256:
        raise ValueError(f"{model_id} activations SHA-256 mismatch")
    expected_metadata = str(model_spec["metadata_sha256"]).lower()
    if expected_metadata != metadata_sha256:
        raise ValueError(f"{model_id} metadata SHA-256 mismatch")
    rows = read_jsonl(metadata_path)
    manifest_invariants = validate_manifest(
        rows,
        target=target,
        positive_label=positive_label,
    )
    with np.load(activation_path, allow_pickle=False) as arrays:
        if "activations" not in arrays or "layers" not in arrays:
            raise ValueError(f"{model_id} NPZ needs activations and layers arrays")
        activations = np.asarray(arrays["activations"], dtype=np.float32)
        available_layers = [int(item) for item in arrays["layers"].tolist()]
    if activations.ndim != 3:
        raise ValueError(f"{model_id} activations must have shape [rows,layers,hidden]")
    if activations.shape[0] != len(rows):
        raise ValueError(
            f"{model_id} metadata/activation mismatch: {len(rows)} vs {activations.shape[0]}"
        )
    if activations.shape[1] != len(available_layers) or len(set(available_layers)) != len(
        available_layers
    ):
        raise ValueError(f"{model_id} layer metadata does not match activation shape")
    missing_layers = sorted(set(LAYERS) - set(available_layers))
    if missing_layers:
        raise ValueError(f"{model_id} is missing requested layers: {missing_layers}")
    if not np.all(np.isfinite(activations[:, [available_layers.index(x) for x in LAYERS], :])):
        raise ValueError(f"{model_id} requested activations contain non-finite values")
    splits, outer_invariants = build_outer_splits(rows)
    manifest_invariants.update(
        {
            "activation_row_count": int(activations.shape[0]),
            "activation_shape": [int(item) for item in activations.shape],
            "metadata_activation_row_count_match": True,
        }
    )
    return {
        "model_id": model_id,
        "activation_path": activation_path,
        "metadata_path": metadata_path,
        "activation_sha256": activation_sha256,
        "metadata_sha256": metadata_sha256,
        "activations": activations,
        "available_layers": available_layers,
        "layer_positions": {layer: available_layers.index(layer) for layer in LAYERS},
        "rows": rows,
        "splits": splits,
        "manifest_invariants": manifest_invariants,
        "outer_split_invariants": outer_invariants,
    }


def build_fever_regularization_path_audit(
    *,
    config_path: Path,
    base_dir: Path,
    candidate_jobs: int = 1,
) -> Dict[str, Any]:
    if int(candidate_jobs) <= 0:
        raise ValueError("candidate_jobs must be positive")
    config_sha256 = sha256_file(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("Config must be a JSON object")
    validate_config(config)
    target = str(config.get("target", "target_label"))
    positive_label = str(config.get("positive_label", "truthful"))
    seed = int(config.get("seed", 3803))
    grid = classifier_grid()
    fold_metrics: List[Dict[str, Any]] = []
    provenance: List[Dict[str, Any]] = []
    split_invariants: List[Dict[str, Any]] = []
    seen_models = set()
    for model_spec in config["models"]:
        state = load_model_state(
            model_spec,
            base_dir=base_dir,
            target=target,
            positive_label=positive_label,
        )
        model_id = str(state["model_id"])
        if model_id in seen_models:
            raise ValueError(f"Duplicate model_id: {model_id}")
        seen_models.add(model_id)
        tasks = [(outer_fold, layer) for outer_fold in FOLDS for layer in LAYERS]

        activations = state["activations"]
        layer_positions = state["layer_positions"]
        rows = state["rows"]
        splits = state["splits"]

        def execute(
            task: Tuple[int, int],
            activations: np.ndarray = activations,
            layer_positions: Mapping[int, int] = layer_positions,
            rows: Sequence[Mapping[str, Any]] = rows,
            splits: Mapping[int, Any] = splits,
            model_id: str = model_id,
        ) -> List[Dict[str, Any]]:
            return run_candidate_group(
                task,
                configurations=grid,
                activations=activations,
                layer_positions=layer_positions,
                rows=rows,
                splits=splits,
                target=target,
                positive_label=positive_label,
                seed=seed,
                model_id=model_id,
            )

        candidate_workers_used = min(int(candidate_jobs), MAX_CANDIDATE_WORKERS, len(tasks))
        if candidate_workers_used == 1:
            task_results = [execute(task) for task in tasks]
        else:
            with ThreadPoolExecutor(max_workers=candidate_workers_used) as executor:
                task_results = list(executor.map(execute, tasks))
        for task_result in task_results:
            fold_metrics.extend(task_result)
        provenance.append(
            {
                "model_id": model_id,
                "activations": str(state["activation_path"]),
                "activations_sha256": state["activation_sha256"],
                "metadata": str(state["metadata_path"]),
                "metadata_sha256": state["metadata_sha256"],
                "available_layers": state["available_layers"],
                **state["manifest_invariants"],
            }
        )
        split_invariants.append(
            {
                "model_id": model_id,
                "folds": state["outer_split_invariants"],
                "all_outer_folds_untouched": True,
            }
        )

    return {
        "audit_protocol": AUDIT_PROTOCOL,
        "config": str(config_path),
        "config_sha256": config_sha256,
        "config_canonical_sha256": canonical_json_sha256(config),
        "fold_protocol": FOLD_PROTOCOL,
        "folds": list(FOLDS),
        "layers": list(LAYERS),
        "templates": list(TEMPLATES),
        "target": target,
        "positive_label": positive_label,
        "seed": seed,
        "classifier_grid": grid,
        "runtime": {
            "candidate_jobs_requested": int(candidate_jobs),
            "candidate_concurrency_cap": MAX_CANDIDATE_WORKERS,
            "candidate_workers_used": min(
                int(candidate_jobs), MAX_CANDIDATE_WORKERS, len(FOLDS) * len(LAYERS)
            ),
            "work_unit": "one outer-fold/layer slice with all configurations evaluated",
        },
        "fixed_design": {
            "training_template": TEMPLATES[0],
            "training_folds": "the four folds other than the untouched outer fold",
            "outer_test_metrics_used_for_configuration_selection": False,
            "configuration_selection_performed": False,
            "all_configurations_reported": True,
            "activation_extraction_performed": False,
            "native_classifier_thresholds": True,
            "feature_scaling": "StandardScaler fit within each outer training split",
            "score_function": "probe_hygiene.threshold_margin_audit.decision_scores",
            "aggregate_definition": (
                "outer-fold-size-weighted mean of scalar fold metrics; margin quantiles "
                "are explicitly weighted means of fold quantiles, not pooled quantiles"
            ),
        },
        "provenance": provenance,
        "split_invariants": split_invariants,
        "fold_metrics": fold_metrics,
        "size_weighted_aggregate": aggregate_metrics(fold_metrics),
    }


def fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{float(value):.4f}"


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 40 FEVER Regularization-Path Audit",
        "",
        "Every listed configuration is fixed before evaluation and is reported; untouched",
        "outer-fold metrics are never used to select a configuration.",
        "",
        "## Provenance and completeness",
        "",
        "| model | activation SHA-256 | metadata SHA-256 | rows | shape |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for row in result["provenance"]:
        lines.append(
            f"| {row['model_id']} | `{row['activations_sha256']}` | "
            f"`{row['metadata_sha256']}` | {row['metadata_row_count']} | "
            f"`{row['activation_shape']}` |"
        )
    lines.extend(
        [
            "",
            f"Config SHA-256: `{result['config_sha256']}`.",
            "",
            "All semantic items have exactly three templates; metadata and activation row",
            "counts match; cross-fold semantic, page-component, and evidence-page overlaps",
            "are zero.",
            "",
            "## Size-weighted outer-fold metric means",
            "",
            "The margin column is the fold-size-weighted mean of fold q50 values; it is",
            "not a quantile computed from pooled out-of-fold margins.",
            "",
            (
                "| model | layer | config | template | n | Acc | BAcc | AUROC | AUPRC | "
                "Pred+ | FPR | FNR | score mean | score std | weighted mean fold "
                "|margin| q50 | "
                "Pr(<1e-3) | Pr(<1e-2) |"
            ),
            (
                "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
                "---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            ),
        ]
    )
    for row in result["size_weighted_aggregate"]:
        lines.append(
            f"| {row['model_id']} | {row['layer']} | {row['config_id']} | "
            f"{row['eval_template']} | {row['n']} | {fmt(row['accuracy'])} | "
            f"{fmt(row['balanced_accuracy'])} | {fmt(row['auroc'])} | "
            f"{fmt(row['auprc'])} | {fmt(row['predicted_positive_rate'])} | "
            f"{fmt(row['false_positive_rate'])} | {fmt(row['false_negative_rate'])} | "
            f"{fmt(row['score_mean'])} | {fmt(row['score_std'])} | "
            f"{fmt(row['weighted_mean_of_fold_quantiles']['q50'])} | "
            f"{fmt(row['pr_absolute_margin_lt_1e-3'])} | "
            f"{fmt(row['pr_absolute_margin_lt_1e-2'])} |"
        )
    lines.extend(
        [
            "",
            "## Raw outer-fold metrics",
            "",
            "| model | fold | layer | config | template | n | Acc | BAcc | AUROC | AUPRC |",
            "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["fold_metrics"]:
        lines.append(
            f"| {row['model_id']} | {row['outer_fold']} | {row['layer']} | "
            f"{row['config_id']} | {row['eval_template']} | {row['n']} | "
            f"{fmt(row['accuracy'])} | {fmt(row['balanced_accuracy'])} | "
            f"{fmt(row['auroc'])} | {fmt(row['auprc'])} |"
        )
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--json-output", required=True)
    parser.add_argument("--markdown-output", required=True)
    parser.add_argument(
        "--candidate-jobs",
        type=int,
        default=int(os.environ.get("PHASE40_CANDIDATE_JOBS", "1")),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_fever_regularization_path_audit(
        config_path=Path(args.config),
        base_dir=Path(args.base_dir),
        candidate_jobs=args.candidate_jobs,
    )
    write_json_report(result, Path(args.json_output))
    write_markdown_report(result, Path(args.markdown_output))


if __name__ == "__main__":
    main()
