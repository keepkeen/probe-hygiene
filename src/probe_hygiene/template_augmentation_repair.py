"""Template-augmentation repair audits for three-template FEVER probes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from probe_hygiene.probe import add_length_buckets, labels_for, read_jsonl, score_predictions
from probe_hygiene.robustness_controls import build_classifier
from probe_hygiene.threshold_margin_audit import decision_scores, parse_config
from probe_hygiene.validated_config_audit import prediction_entropy, tv_distance


def parse_int_csv(value: str) -> List[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_template_csv(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def write_jsonl(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def indices_for_templates_folds(
    rows: Sequence[Mapping[str, Any]], *, templates: Sequence[str], folds: Sequence[int]
) -> np.ndarray:
    template_set = {str(item) for item in templates}
    fold_set = {int(item) for item in folds}
    indices = [
        idx
        for idx, row in enumerate(rows)
        if str(row.get("template_id")) in template_set
        and int(row.get("semantic_fold", row.get("fold", -1))) in fold_set
    ]
    return np.asarray(indices, dtype=np.int64)


def distribution_counts(labels: Sequence[str]) -> Dict[str, int]:
    return dict(Counter(str(item) for item in labels))


def training_composition(
    rows: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    *,
    target: str,
) -> Dict[str, Any]:
    template_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    semantic_ids = set()
    for row_index in indices.tolist():
        row = rows[int(row_index)]
        template_counts[str(row.get("template_id", "unknown"))] += 1
        label_counts[str(row.get(target))] += 1
        semantic_ids.add(
            str(
                row.get("semantic_id")
                or row.get("base_example_id")
                or row.get("example_id")
                or row_index
            )
        )
    return {
        "n_train": int(len(indices)),
        "n_unique_semantic_ids": int(len(semantic_ids)),
        "rows_per_template": dict(sorted(template_counts.items())),
        "label_counts": dict(sorted(label_counts.items())),
    }


def reconstruct_training_composition(
    result: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    train_folds = [int(item) for item in result.get("train_folds", [])]
    target = str(result.get("target", "target_label"))
    compositions: List[Dict[str, Any]] = []
    seen_scenarios = set()
    for result_row in result.get("rows", []):
        scenario_id = str(result_row.get("scenario_id"))
        if scenario_id == "size_matched_all_three" or scenario_id in seen_scenarios:
            continue
        seen_scenarios.add(scenario_id)
        train_templates = [str(item) for item in result_row.get("train_templates", [])]
        train_indices = indices_for_templates_folds(
            rows, templates=train_templates, folds=train_folds
        )
        compositions.append(
            {
                "scenario_id": scenario_id,
                "subsample_seed": None,
                "train_templates": train_templates,
                **training_composition(rows, train_indices, target=target),
            }
        )

    size_config = result.get("size_matched", {})
    if size_config.get("enabled"):
        templates = [str(item) for item in result.get("templates", [])]
        configured_rows = size_config.get("rows_per_template")
        rows_per_template = None if configured_rows == "auto" else int(configured_rows)
        for subsample_seed in size_config.get("subsample_seeds", []):
            train_indices, _ = sample_size_matched_train_indices(
                rows,
                templates=templates,
                train_folds=train_folds,
                reference_template=str(size_config["reference_template"]),
                subsample_seed=int(subsample_seed),
                rows_per_template=rows_per_template,
            )
            compositions.append(
                {
                    "scenario_id": "size_matched_all_three",
                    "subsample_seed": int(subsample_seed),
                    "train_templates": templates,
                    **training_composition(rows, train_indices, target=target),
                }
            )
    return compositions


def bootstrap_mean_ci(values: Sequence[float], *, seed: int, samples: int = 5000) -> List[float]:
    array = np.asarray([float(item) for item in values], dtype=np.float64)
    if len(array) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(array), size=(samples, len(array)))
    means = array[draws].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return [float(low), float(high)]


def discriminative_metrics(
    *, y_true: np.ndarray, scores: np.ndarray, positive_label: str
) -> Dict[str, Optional[float]]:
    binary_true = np.asarray([1 if str(item) == str(positive_label) else 0 for item in y_true])
    if len(set(binary_true.tolist())) < 2:
        return {"auroc": None, "auprc": None}
    return {
        "auroc": float(roc_auc_score(binary_true, scores)),
        "auprc": float(average_precision_score(binary_true, scores)),
    }


def evaluate_predictions(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_counts: Mapping[str, int],
    positive_label: str,
) -> Dict[str, Any]:
    y_true_list = [str(item) for item in y_true.tolist()]
    y_pred_list = [str(item) for item in y_pred.tolist()]
    predicted_counts = distribution_counts(y_pred_list)
    majority = Counter(y_pred_list).most_common(1)[0] if y_pred_list else (None, 0)
    positive_true = sum(1 for item in y_true_list if item == str(positive_label))
    positive_pred = sum(1 for item in y_pred_list if item == str(positive_label))
    return {
        **score_predictions(y_true, y_pred),
        "n": int(len(y_true_list)),
        "true_counts": distribution_counts(y_true_list),
        "predicted_counts": predicted_counts,
        "predicted_majority_class": majority[0],
        "predicted_majority_rate": float(majority[1] / len(y_pred_list)) if y_pred_list else None,
        "prediction_entropy": prediction_entropy(y_pred_list),
        "prior_shift_tv_from_train": tv_distance(train_counts, predicted_counts),
        "positive_true_rate": float(positive_true / len(y_true_list)) if y_true_list else None,
        "positive_pred_rate": float(positive_pred / len(y_pred_list)) if y_pred_list else None,
    }


def prediction_rows(
    *,
    rows: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    scenario_id: str,
    config_id: str,
    layer: int,
    split: str,
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for row_index, true_label, pred_label, score in zip(
        indices.tolist(), y_true.tolist(), y_pred.tolist(), scores.tolist()
    ):
        row = rows[int(row_index)]
        output.append(
            {
                "scenario_id": scenario_id,
                "config_id": config_id,
                "layer": int(layer),
                "split": split,
                "row_index": int(row_index),
                "example_id": row.get("example_id"),
                "semantic_id": row.get("semantic_id"),
                "template_id": row.get("template_id"),
                "fold": row.get("semantic_fold", row.get("fold")),
                "y_true": str(true_label),
                "y_pred": str(pred_label),
                "score": float(score),
                "correct": bool(str(true_label) == str(pred_label)),
            }
        )
    return output


def default_scenarios(templates: Sequence[str]) -> List[Dict[str, Any]]:
    if len(templates) != 3:
        raise ValueError("Default scenarios require exactly three templates")
    first, second, third = [str(item) for item in templates]
    return [
        {
            "id": "single_claim_plain",
            "train_templates": [first],
            "eval_templates": [first, second, third],
        },
        {
            "id": "claim_plain_plus_fact_check",
            "train_templates": [first, second],
            "eval_templates": [first, second, third],
        },
        {
            "id": "claim_plain_plus_verification",
            "train_templates": [first, third],
            "eval_templates": [first, second, third],
        },
        {
            "id": "fact_check_plus_verification",
            "train_templates": [second, third],
            "eval_templates": [first, second, third],
        },
        {
            "id": "all_three_templates",
            "train_templates": [first, second, third],
            "eval_templates": [first, second, third],
        },
    ]


def parse_rows_per_template(value: str) -> Optional[int]:
    if str(value).strip().lower() == "auto":
        return None
    rows = int(value)
    if rows <= 0:
        raise ValueError("--rows-per-template must be positive or 'auto'")
    return rows


def sample_size_matched_train_indices(
    rows: Sequence[Mapping[str, Any]],
    *,
    templates: Sequence[str],
    train_folds: Sequence[int],
    reference_template: str,
    subsample_seed: int,
    rows_per_template: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, int]]:
    reference_indices = indices_for_templates_folds(
        rows, templates=[reference_template], folds=train_folds
    )
    if len(reference_indices) == 0:
        raise ValueError(f"Reference template {reference_template} has no train rows")
    template_indices = {
        str(template): indices_for_templates_folds(rows, templates=[template], folds=train_folds)
        for template in templates
    }
    if rows_per_template is None:
        base = len(reference_indices) // len(templates)
        remainder = len(reference_indices) % len(templates)
        per_template = {
            str(template): base + (1 if offset < remainder else 0)
            for offset, template in enumerate(templates)
        }
    else:
        per_template = {str(template): int(rows_per_template) for template in templates}

    rng = np.random.default_rng(int(subsample_seed))
    sampled: List[np.ndarray] = []
    for template in templates:
        template = str(template)
        available = template_indices[template]
        required = per_template[template]
        if len(available) < required:
            raise ValueError(
                f"Template {template} has {len(available)} train rows, "
                f"but {required} are required for size matching"
            )
        sampled.append(rng.choice(available, size=required, replace=False))
    combined = np.concatenate(sampled).astype(np.int64)
    rng.shuffle(combined)
    return combined, per_template


def size_matched_summaries(rows: Sequence[Mapping[str, Any]], *, seed: int) -> List[Dict[str, Any]]:
    metrics = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "auroc",
        "auprc",
        "positive_pred_rate",
        "predicted_majority_rate",
        "prior_shift_tv_from_train",
    ]
    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        if row.get("scenario_id") != "size_matched_all_three":
            continue
        grouped.setdefault(str(row.get("eval_template")), []).append(row)

    summaries: List[Dict[str, Any]] = []
    for eval_template, group_rows in sorted(grouped.items()):
        summary: Dict[str, Any] = {
            "scenario_id": "size_matched_all_three_summary",
            "eval_template": eval_template,
            "n_seeds": len(group_rows),
            "subsample_seeds": [int(row["subsample_seed"]) for row in group_rows],
            "n_train_mean": float(np.mean([float(row["n_train"]) for row in group_rows])),
        }
        for metric in metrics:
            values = [
                float(row[metric])
                for row in group_rows
                if row.get(metric) is not None and not np.isnan(float(row[metric]))
            ]
            if not values:
                continue
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            summary[f"{metric}_bootstrap_95"] = bootstrap_mean_ci(
                values, seed=seed + len(summaries)
            )
        summaries.append(summary)
    return summaries


def build_template_augmentation_repair(
    *,
    activations_path: Path,
    metadata_path: Path,
    layer: int,
    config: Mapping[str, Any],
    templates: Sequence[str],
    train_folds: Sequence[int],
    test_folds: Sequence[int],
    seed: int,
    target: str = "target_label",
    positive_label: str = "truthful",
    scenarios: Optional[Sequence[Mapping[str, Any]]] = None,
    size_matched: bool = False,
    size_match_reference_template: Optional[str] = None,
    subsample_seeds: Optional[Sequence[int]] = None,
    rows_per_template: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    arrays = np.load(activations_path)
    activations = arrays["activations"].astype(np.float32)
    available_layers = [int(item) for item in arrays["layers"].tolist()]
    if int(layer) not in available_layers:
        raise ValueError(f"Requested layer {layer} is missing from activations: {available_layers}")
    layer_pos = available_layers.index(int(layer))
    rows = read_jsonl(metadata_path)
    add_length_buckets(rows)

    scenario_specs = list(scenarios or default_scenarios(templates))
    model_config = {key: value for key, value in dict(config).items() if key != "id"}
    default_config_id = f"{config.get('classifier')}_{config.get('alpha', config.get('C'))}"
    config_id = str(config.get("id") or default_config_id)

    result_rows: List[Dict[str, Any]] = []
    all_predictions: List[Dict[str, Any]] = []
    for scenario in scenario_specs:
        scenario_id = str(scenario["id"])
        train_templates = [str(item) for item in scenario["train_templates"]]
        eval_templates = [str(item) for item in scenario.get("eval_templates", templates)]
        train_indices = indices_for_templates_folds(
            rows, templates=train_templates, folds=train_folds
        )
        if len(train_indices) == 0:
            raise ValueError(f"Scenario {scenario_id} has an empty train slice")
        x_train = activations[train_indices, layer_pos, :]
        y_train = labels_for(rows, train_indices, target)
        train_counts = distribution_counts([str(item) for item in y_train.tolist()])
        train_composition = training_composition(rows, train_indices, target=target)
        model = build_classifier(model_config, seed)
        model.fit(x_train, y_train)

        for template in eval_templates:
            eval_indices = indices_for_templates_folds(rows, templates=[template], folds=test_folds)
            if len(eval_indices) == 0:
                raise ValueError(f"Scenario {scenario_id}/{template} has an empty eval slice")
            x_eval = activations[eval_indices, layer_pos, :]
            y_eval = labels_for(rows, eval_indices, target)
            y_pred = np.asarray(model.predict(x_eval))
            scores = decision_scores(model, x_eval, positive_label)
            metrics = evaluate_predictions(
                y_true=y_eval,
                y_pred=y_pred,
                train_counts=train_counts,
                positive_label=positive_label,
            )
            result_rows.append(
                {
                    "scenario_id": scenario_id,
                    "train_templates": train_templates,
                    "eval_template": str(template),
                    "eval_folds": [int(item) for item in test_folds],
                    **train_composition,
                    "layer": int(layer),
                    "config_id": config_id,
                    "config": model_config,
                    **metrics,
                    **discriminative_metrics(
                        y_true=y_eval, scores=scores, positive_label=positive_label
                    ),
                }
            )
            all_predictions.extend(
                prediction_rows(
                    rows=rows,
                    indices=eval_indices,
                    y_true=y_eval,
                    y_pred=y_pred,
                    scores=scores,
                    scenario_id=scenario_id,
                    config_id=config_id,
                    layer=layer,
                    split=f"test_{template}",
                )
            )

    size_matched_config: Optional[Dict[str, Any]] = None
    if size_matched:
        reference_template = str(size_match_reference_template or templates[0])
        seeds = [int(item) for item in (subsample_seeds or [0])]
        for subsample_seed in seeds:
            train_indices, per_template = sample_size_matched_train_indices(
                rows,
                templates=templates,
                train_folds=train_folds,
                reference_template=reference_template,
                subsample_seed=subsample_seed,
                rows_per_template=rows_per_template,
            )
            x_train = activations[train_indices, layer_pos, :]
            y_train = labels_for(rows, train_indices, target)
            train_counts = distribution_counts([str(item) for item in y_train.tolist()])
            train_composition = training_composition(rows, train_indices, target=target)
            model = build_classifier(model_config, seed + int(subsample_seed))
            model.fit(x_train, y_train)
            for template in templates:
                eval_indices = indices_for_templates_folds(
                    rows, templates=[template], folds=test_folds
                )
                if len(eval_indices) == 0:
                    raise ValueError(f"size_matched_all_three/{template} has an empty eval slice")
                x_eval = activations[eval_indices, layer_pos, :]
                y_eval = labels_for(rows, eval_indices, target)
                y_pred = np.asarray(model.predict(x_eval))
                scores = decision_scores(model, x_eval, positive_label)
                metrics = evaluate_predictions(
                    y_true=y_eval,
                    y_pred=y_pred,
                    train_counts=train_counts,
                    positive_label=positive_label,
                )
                result_rows.append(
                    {
                        "scenario_id": "size_matched_all_three",
                        "subsample_seed": int(subsample_seed),
                        "train_templates": [str(item) for item in templates],
                        "sampled_rows_per_template": per_template,
                        "size_match_reference_template": reference_template,
                        "eval_template": str(template),
                        "eval_folds": [int(item) for item in test_folds],
                        **train_composition,
                        "layer": int(layer),
                        "config_id": config_id,
                        "config": model_config,
                        **metrics,
                        **discriminative_metrics(
                            y_true=y_eval, scores=scores, positive_label=positive_label
                        ),
                    }
                )
                all_predictions.extend(
                    prediction_rows(
                        rows=rows,
                        indices=eval_indices,
                        y_true=y_eval,
                        y_pred=y_pred,
                        scores=scores,
                        scenario_id="size_matched_all_three",
                        config_id=config_id,
                        layer=layer,
                        split=f"test_{template}",
                    )
                )
                all_predictions[-len(eval_indices) :] = [
                    {
                        **row,
                        "subsample_seed": int(subsample_seed),
                        "sampled_rows_per_template": per_template,
                    }
                    for row in all_predictions[-len(eval_indices) :]
                ]
        size_matched_config = {
            "enabled": True,
            "reference_template": reference_template,
            "subsample_seeds": seeds,
            "rows_per_template": rows_per_template if rows_per_template is not None else "auto",
        }

    training_compositions: List[Dict[str, Any]] = []
    seen_compositions = set()
    for row in result_rows:
        key = (str(row.get("scenario_id")), row.get("subsample_seed"))
        if key in seen_compositions:
            continue
        seen_compositions.add(key)
        training_compositions.append(
            {
                "scenario_id": row.get("scenario_id"),
                "subsample_seed": row.get("subsample_seed"),
                "train_templates": row.get("train_templates", []),
                "n_train": row.get("n_train"),
                "n_unique_semantic_ids": row.get("n_unique_semantic_ids"),
                "rows_per_template": row.get("rows_per_template", {}),
                "label_counts": row.get("label_counts", {}),
            }
        )

    result = {
        "activations": str(activations_path),
        "metadata": str(metadata_path),
        "available_layers": available_layers,
        "layer": int(layer),
        "target": target,
        "positive_label": positive_label,
        "templates": [str(item) for item in templates],
        "train_folds": [int(item) for item in train_folds],
        "test_folds": [int(item) for item in test_folds],
        "seed": int(seed),
        "config_id": config_id,
        "config": model_config,
        "rows": result_rows,
        "training_composition": training_compositions,
        "size_matched": size_matched_config or {"enabled": False},
        "size_matched_summary": size_matched_summaries(result_rows, seed=seed)
        if size_matched
        else [],
    }
    return result, all_predictions


def fmt_number(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def config_label(config: Mapping[str, Any]) -> str:
    if str(config.get("classifier")) == "ridge":
        return f"ridge alpha={config.get('alpha')}"
    return f"{config.get('classifier')} C={config.get('C')}"


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Template-Augmentation Repair Audit",
        "",
        f"- Activations: `{result.get('activations')}`",
        f"- Metadata: `{result.get('metadata')}`",
        f"- Layer: {result.get('layer')}",
        f"- Config: {config_label(result.get('config', {}))}",
        f"- Templates: {result.get('templates')}",
        f"- Train folds: {result.get('train_folds')}",
        f"- Test folds: {result.get('test_folds')}",
        f"- Size-matched control: {result.get('size_matched')}",
        "",
        (
            "| scenario | seed | n train | train templates | eval template | accuracy | "
            "balanced acc | AUROC | AUPRC | pred majority | prior-TV |"
        ),
        "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in result.get("rows", []):
        majority = row.get("predicted_majority_class")
        majority_text = (
            f"{majority} ({fmt_number(row.get('predicted_majority_rate'))})"
            if majority is not None
            else "n/a"
        )
        lines.append(
            (
                "| {scenario} | {seed} | {n_train} | {train_templates} | "
                "{eval_template} | {acc} | {bal} | {auroc} | {auprc} | "
                "{majority} | {tv} |"
            ).format(
                scenario=row.get("scenario_id"),
                seed=row.get("subsample_seed", ""),
                n_train=row.get("n_train"),
                train_templates=",".join(row.get("train_templates", [])),
                eval_template=row.get("eval_template"),
                acc=fmt_number(row.get("accuracy")),
                bal=fmt_number(row.get("balanced_accuracy")),
                auroc=fmt_number(row.get("auroc")),
                auprc=fmt_number(row.get("auprc")),
                majority=majority_text,
                tv=fmt_number(row.get("prior_shift_tv_from_train")),
            )
        )
    if result.get("training_composition"):
        lines.extend(
            [
                "",
                "## Training Composition",
                "",
                (
                    "| scenario | seed | training rows | unique semantic IDs | "
                    "rows per template | label counts |"
                ),
                "| --- | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for row in result["training_composition"]:
            lines.append(
                "| {scenario} | {seed} | {n_train} | {n_semantic} | `{templates}` | "
                "`{labels}` |".format(
                    scenario=row.get("scenario_id"),
                    seed=row.get("subsample_seed", ""),
                    n_train=row.get("n_train"),
                    n_semantic=row.get("n_unique_semantic_ids"),
                    templates=json.dumps(row.get("rows_per_template", {}), sort_keys=True),
                    labels=json.dumps(row.get("label_counts", {}), sort_keys=True),
                )
            )
    if result.get("size_matched_summary"):
        lines.extend(
            [
                "",
                "## Size-Matched Aggregate",
                "",
                (
                    "| eval template | seeds | acc mean | acc std | acc 95% | "
                    "AUROC mean | prior-TV mean |"
                ),
                "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for row in result["size_matched_summary"]:
            ci = row.get("accuracy_bootstrap_95") or []
            ci_text = f"[{fmt_number(ci[0])}, {fmt_number(ci[1])}]" if len(ci) == 2 else "n/a"
            lines.append(
                "| {template} | {seeds} | {acc} | {std} | {ci} | {auroc} | {tv} |".format(
                    template=row.get("eval_template"),
                    seeds=row.get("n_seeds"),
                    acc=fmt_number(row.get("accuracy_mean")),
                    std=fmt_number(row.get("accuracy_std")),
                    ci=ci_text,
                    auroc=fmt_number(row.get("auroc_mean")),
                    tv=fmt_number(row.get("prior_shift_tv_from_train_mean")),
                )
            )
    lines.extend(
        [
            "",
            "Notes:",
            (
                "- Rows train on the listed templates using train folds only and "
                "evaluate each template on held-out test folds."
            ),
            (
                "- Size-matched rows repeat equal-per-template subsampling over "
                "train folds only; aggregate intervals bootstrap the seed-level means."
            ),
            (
                "- `prior-TV` compares the predicted-label prior on the evaluation "
                "slice against the training-label prior."
            ),
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--prediction-output-jsonl")
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--config", type=parse_config, required=True)
    parser.add_argument("--templates", default="claim_plain,fact_check,verification_question")
    parser.add_argument("--train-folds", default="0,1,2")
    parser.add_argument("--test-folds", default="4")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--target", default="target_label")
    parser.add_argument("--positive-label", default="truthful")
    parser.add_argument("--size-matched", action="store_true")
    parser.add_argument("--size-match-reference-template", default=None)
    parser.add_argument("--subsample-seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--rows-per-template", default="auto")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result, predictions = build_template_augmentation_repair(
        activations_path=Path(args.activations),
        metadata_path=Path(args.metadata),
        layer=args.layer,
        config=dict(args.config),
        templates=parse_template_csv(args.templates),
        train_folds=parse_int_csv(args.train_folds),
        test_folds=parse_int_csv(args.test_folds),
        seed=args.seed,
        target=args.target,
        positive_label=args.positive_label,
        size_matched=args.size_matched,
        size_match_reference_template=args.size_match_reference_template,
        subsample_seeds=parse_int_csv(args.subsample_seeds),
        rows_per_template=parse_rows_per_template(args.rows_per_template),
    )
    write_json(result, Path(args.output))
    if args.report_md:
        write_markdown_report(result, Path(args.report_md))
    if args.prediction_output_jsonl:
        write_jsonl(predictions, Path(args.prediction_output_jsonl))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
