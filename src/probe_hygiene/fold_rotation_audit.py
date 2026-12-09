"""Confirmatory FEVER fold-rotation audits for fixed probe configurations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.probe import add_length_buckets, labels_for, read_jsonl
from probe_hygiene.robustness_controls import build_classifier
from probe_hygiene.template_augmentation_repair import (
    discriminative_metrics,
    evaluate_predictions,
    indices_for_templates_folds,
)
from probe_hygiene.threshold_margin_audit import decision_scores


def parse_int_csv(value: str) -> List[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_template_csv(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def parse_config_spec(value: str) -> Dict[str, Any]:
    parts = [part.strip() for part in value.split(":") if part.strip()]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            "--configs entries must have form config_id:layer:classifier:value"
        )
    config_id, layer, classifier, raw_value = parts
    config: Dict[str, Any] = {
        "config_id": config_id,
        "layer": int(layer),
        "classifier": classifier,
    }
    if classifier == "ridge":
        config["alpha"] = float(raw_value)
    elif classifier in {"logistic", "linearsvc"}:
        config["C"] = float(raw_value)
    else:
        raise argparse.ArgumentTypeError(f"Unsupported classifier: {classifier}")
    return config


def parse_configs_csv(value: str) -> List[Dict[str, Any]]:
    return [parse_config_spec(part) for part in value.split(",") if part.strip()]


def parse_compare(value: Optional[str]) -> Optional[Tuple[str, str]]:
    if value is None:
        return None
    parts = [part.strip() for part in value.split(":") if part.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--compare must have form right_config:left_config")
    return parts[0], parts[1]


def train_counts(labels: Sequence[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for label in labels:
        counts[str(label)] = counts.get(str(label), 0) + 1
    return counts


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    metrics = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "auroc",
        "auprc",
        "predicted_majority_rate",
        "prior_shift_tv_from_train",
    ]
    grouped: Dict[Tuple[str, str], List[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["config_id"]), str(row["eval_template"])), []).append(row)

    summaries: List[Dict[str, Any]] = []
    for (config_id, eval_template), group in sorted(grouped.items()):
        summary: Dict[str, Any] = {
            "config_id": config_id,
            "eval_template": eval_template,
            "n_folds": len(group),
            "test_folds": [int(row["test_fold"]) for row in group],
        }
        for metric in metrics:
            values = [
                float(row[metric])
                for row in group
                if row.get(metric) is not None and not np.isnan(float(row[metric]))
            ]
            if not values:
                continue
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summaries.append(summary)
    return summaries


def comparison_rows(
    rows: Sequence[Mapping[str, Any]], *, compare: Optional[Tuple[str, str]]
) -> List[Dict[str, Any]]:
    if compare is None:
        return []
    right_config, left_config = compare
    keyed = {
        (str(row["config_id"]), int(row["test_fold"]), str(row["eval_template"])): row
        for row in rows
    }
    output: List[Dict[str, Any]] = []
    eval_keys = sorted(
        {
            (int(row["test_fold"]), str(row["eval_template"]))
            for row in rows
            if row["config_id"] in {right_config, left_config}
        }
    )
    for test_fold, eval_template in eval_keys:
        left = keyed.get((left_config, test_fold, eval_template))
        right = keyed.get((right_config, test_fold, eval_template))
        if left is None or right is None:
            continue
        output.append(
            {
                "left_config_id": left_config,
                "right_config_id": right_config,
                "test_fold": int(test_fold),
                "eval_template": eval_template,
                "right_minus_left_accuracy": float(right["accuracy"]) - float(left["accuracy"]),
                "right_minus_left_balanced_accuracy": float(right["balanced_accuracy"])
                - float(left["balanced_accuracy"]),
                "right_minus_left_auroc": (
                    float(right["auroc"]) - float(left["auroc"])
                    if right.get("auroc") is not None and left.get("auroc") is not None
                    else None
                ),
                "left_accuracy": float(left["accuracy"]),
                "right_accuracy": float(right["accuracy"]),
            }
        )
    return output


def summarize_comparisons(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["eval_template"]), []).append(row)
    summaries: List[Dict[str, Any]] = []
    for eval_template, group in sorted(grouped.items()):
        deltas = [float(row["right_minus_left_accuracy"]) for row in group]
        summaries.append(
            {
                "eval_template": eval_template,
                "n_folds": len(group),
                "accuracy_delta_mean": float(np.mean(deltas)),
                "accuracy_delta_std": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
                "folds_positive": int(sum(delta > 0 for delta in deltas)),
                "folds_negative": int(sum(delta < 0 for delta in deltas)),
                "folds_tied": int(sum(delta == 0 for delta in deltas)),
            }
        )
    return summaries


def build_fold_rotation_audit(
    *,
    activations_path: Path,
    metadata_path: Path,
    configs: Sequence[Mapping[str, Any]],
    templates: Sequence[str],
    folds: Sequence[int],
    compare: Optional[Tuple[str, str]] = None,
    seed: int = 13,
    target: str = "target_label",
    positive_label: str = "truthful",
) -> Dict[str, Any]:
    if len(templates) != 3:
        raise ValueError("Fold rotation audit expects exactly three templates")
    arrays = np.load(activations_path)
    activations = arrays["activations"].astype(np.float32)
    available_layers = [int(item) for item in arrays["layers"].tolist()]
    layer_positions = {layer: position for position, layer in enumerate(available_layers)}
    missing_layers = sorted({int(config["layer"]) for config in configs} - set(layer_positions))
    if missing_layers:
        raise ValueError(f"Requested layers are missing from activations: {missing_layers}")
    rows = read_jsonl(metadata_path)
    add_length_buckets(rows)

    all_folds = [int(item) for item in folds]
    result_rows: List[Dict[str, Any]] = []
    train_template = str(templates[0])
    for test_fold in all_folds:
        val_fold = all_folds[(all_folds.index(test_fold) - 1) % len(all_folds)]
        train_folds = [fold for fold in all_folds if fold not in {test_fold, val_fold}]
        train_indices = indices_for_templates_folds(
            rows, templates=[train_template], folds=train_folds
        )
        if len(train_indices) == 0:
            raise ValueError(f"Empty train slice for test fold {test_fold}")
        y_train = labels_for(rows, train_indices, target)
        label_counts = train_counts([str(item) for item in y_train.tolist()])
        for config in configs:
            layer = int(config["layer"])
            model_config = {
                key: value
                for key, value in dict(config).items()
                if key not in {"config_id", "layer"}
            }
            model = build_classifier(model_config, seed + int(test_fold))
            model.fit(activations[train_indices, layer_positions[layer], :], y_train)
            for template in templates:
                eval_indices = indices_for_templates_folds(
                    rows, templates=[template], folds=[test_fold]
                )
                if len(eval_indices) == 0:
                    raise ValueError(f"Empty eval slice for fold {test_fold}/{template}")
                x_eval = activations[eval_indices, layer_positions[layer], :]
                y_eval = labels_for(rows, eval_indices, target)
                y_pred = np.asarray(model.predict(x_eval))
                scores = decision_scores(model, x_eval, positive_label)
                result_rows.append(
                    {
                        "config_id": str(config["config_id"]),
                        "config": model_config,
                        "layer": int(layer),
                        "train_template": train_template,
                        "train_folds": train_folds,
                        "validation_fold": int(val_fold),
                        "test_fold": int(test_fold),
                        "eval_template": str(template),
                        "n_train": int(len(train_indices)),
                        **evaluate_predictions(
                            y_true=y_eval,
                            y_pred=y_pred,
                            train_counts=label_counts,
                            positive_label=positive_label,
                        ),
                        **discriminative_metrics(
                            y_true=y_eval,
                            scores=scores,
                            positive_label=positive_label,
                        ),
                    }
                )

    comparisons = comparison_rows(result_rows, compare=compare)
    return {
        "activations": str(activations_path),
        "metadata": str(metadata_path),
        "available_layers": available_layers,
        "templates": [str(item) for item in templates],
        "folds": all_folds,
        "target": target,
        "positive_label": positive_label,
        "seed": int(seed),
        "configs": [dict(config) for config in configs],
        "compare": list(compare) if compare else None,
        "rows": result_rows,
        "summary": summarize_rows(result_rows),
        "comparisons": comparisons,
        "comparison_summary": summarize_comparisons(comparisons),
    }


def fmt_number(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# FEVER Fold-Rotation Audit",
        "",
        f"- Activations: `{result.get('activations')}`",
        f"- Metadata: `{result.get('metadata')}`",
        f"- Templates: {result.get('templates')}",
        f"- Folds: {result.get('folds')}",
        f"- Compare: {result.get('compare')}",
        "",
        "## Aggregate",
        "",
        "| config | eval template | folds | acc mean | acc std | AUROC mean | prior-TV mean |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result.get("summary", []):
        lines.append(
            "| {config} | {template} | {folds} | {acc} | {acc_std} | {auroc} | {tv} |".format(
                config=row.get("config_id"),
                template=row.get("eval_template"),
                folds=row.get("n_folds"),
                acc=fmt_number(row.get("accuracy_mean")),
                acc_std=fmt_number(row.get("accuracy_std")),
                auroc=fmt_number(row.get("auroc_mean")),
                tv=fmt_number(row.get("prior_shift_tv_from_train_mean")),
            )
        )
    if result.get("comparison_summary"):
        lines.extend(
            [
                "",
                "## Selected Minus Default",
                "",
                "| eval template | folds | acc delta mean | acc delta std | + / - / = folds |",
                "| --- | ---: | ---: | ---: | --- |",
            ]
        )
        for row in result["comparison_summary"]:
            signs = f"{row['folds_positive']} / {row['folds_negative']} / {row['folds_tied']}"
            lines.append(
                "| {template} | {folds} | {delta} | {std} | {signs} |".format(
                    template=row.get("eval_template"),
                    folds=row.get("n_folds"),
                    delta=fmt_number(row.get("accuracy_delta_mean")),
                    std=fmt_number(row.get("accuracy_delta_std")),
                    signs=signs,
                )
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--configs", type=parse_configs_csv, required=True)
    parser.add_argument("--templates", default="claim_plain,fact_check,verification_question")
    parser.add_argument("--target", default="target_label")
    parser.add_argument("--positive-label", default="truthful")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--compare", type=parse_compare)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_fold_rotation_audit(
        activations_path=Path(args.activations),
        metadata_path=Path(args.metadata),
        configs=args.configs,
        templates=parse_template_csv(args.templates),
        folds=parse_int_csv(args.folds),
        compare=args.compare,
        seed=args.seed,
        target=args.target,
        positive_label=args.positive_label,
    )
    write_json(result, Path(args.output_json))
    if args.report_md:
        write_markdown_report(result, Path(args.report_md))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
