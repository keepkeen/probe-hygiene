"""Threshold and margin diagnostics for validated probe configurations."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from probe_hygiene.probe import add_length_buckets, labels_for, read_jsonl, score_predictions
from probe_hygiene.robustness_controls import build_classifier, parse_float_csv
from probe_hygiene.validated_config_audit import (
    binary_confusion,
    indices_for_template_folds,
    prediction_entropy,
    tv_distance,
    valid_indices,
)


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


def parse_int_csv(value: str) -> List[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def decision_scores(model: Any, x_eval: np.ndarray, positive_label: str) -> np.ndarray:
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    classes = [str(item) for item in getattr(estimator, "classes_", [])]
    raw_scores = np.asarray(model.decision_function(x_eval), dtype=np.float64)
    if raw_scores.ndim == 1:
        if len(classes) == 2 and classes[1] == str(positive_label):
            return raw_scores
        if len(classes) == 2 and classes[0] == str(positive_label):
            return -raw_scores
        return raw_scores
    if str(positive_label) in classes:
        return raw_scores[:, classes.index(str(positive_label))]
    return raw_scores[:, -1]


def infer_negative_label(labels: Sequence[str], positive_label: str) -> str:
    for label in sorted({str(item) for item in labels}):
        if label != str(positive_label):
            return label
    raise ValueError("Need at least one non-positive label")


def predictions_at_threshold(
    scores: np.ndarray,
    *,
    threshold: float,
    positive_label: str,
    negative_label: str,
) -> np.ndarray:
    return np.where(scores >= float(threshold), str(positive_label), str(negative_label))


def distribution_counts(labels: Sequence[str]) -> Dict[str, int]:
    return dict(Counter(str(item) for item in labels))


def threshold_metrics(
    *,
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    train_counts: Mapping[str, int],
    positive_label: str,
    negative_label: str,
) -> Dict[str, Any]:
    y_pred = predictions_at_threshold(
        scores,
        threshold=threshold,
        positive_label=positive_label,
        negative_label=negative_label,
    )
    y_true_list = [str(item) for item in y_true.tolist()]
    y_pred_list = [str(item) for item in y_pred.tolist()]
    predicted_counts = distribution_counts(y_pred_list)
    majority = Counter(y_pred_list).most_common(1)[0] if y_pred_list else (None, 0)
    return {
        **score_predictions(y_true, y_pred),
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "true_counts": distribution_counts(y_true_list),
        "predicted_counts": predicted_counts,
        "predicted_majority_class": majority[0],
        "predicted_majority_rate": float(majority[1] / len(y_pred_list)) if y_pred_list else None,
        "prediction_entropy": prediction_entropy(y_pred_list),
        "prior_shift_tv_from_train": tv_distance(train_counts, predicted_counts),
        **binary_confusion(y_true_list, y_pred_list, positive_label),
    }


def candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    unique = np.unique(np.asarray(scores, dtype=np.float64))
    if len(unique) == 0:
        return np.array([0.0], dtype=np.float64)
    thresholds = [float(unique[0] - 1.0), float(unique[-1] + 1.0), 0.0]
    thresholds.extend(float(item) for item in unique)
    if len(unique) > 1:
        thresholds.extend(float(item) for item in ((unique[:-1] + unique[1:]) / 2.0))
    return np.array(sorted(set(thresholds)), dtype=np.float64)


def choose_threshold_single(
    *,
    y_true: np.ndarray,
    scores: np.ndarray,
    positive_label: str,
    negative_label: str,
) -> Dict[str, Any]:
    train_counts = distribution_counts([str(item) for item in y_true.tolist()])
    best: Optional[Tuple[Tuple[float, float, float], float, Dict[str, Any]]] = None
    for threshold in candidate_thresholds(scores):
        metrics = threshold_metrics(
            y_true=y_true,
            scores=scores,
            threshold=float(threshold),
            train_counts=train_counts,
            positive_label=positive_label,
            negative_label=negative_label,
        )
        key = (
            float(metrics["accuracy"]),
            float(metrics["balanced_accuracy"]),
            -abs(float(threshold)),
        )
        if best is None or key > best[0]:
            best = (key, float(threshold), metrics)
    assert best is not None
    return {"threshold": best[1], "validation_metrics": best[2]}


def choose_threshold_mixed(
    *,
    left_true: np.ndarray,
    left_scores: np.ndarray,
    right_true: np.ndarray,
    right_scores: np.ndarray,
    train_counts: Mapping[str, int],
    positive_label: str,
    negative_label: str,
) -> Dict[str, Any]:
    thresholds = np.array(
        sorted(set(candidate_thresholds(left_scores).tolist() + candidate_thresholds(right_scores).tolist())),
        dtype=np.float64,
    )
    best: Optional[Tuple[Tuple[float, float, float], float, Dict[str, Any], Dict[str, Any]]] = None
    for threshold in thresholds:
        left_metrics = threshold_metrics(
            y_true=left_true,
            scores=left_scores,
            threshold=float(threshold),
            train_counts=train_counts,
            positive_label=positive_label,
            negative_label=negative_label,
        )
        right_metrics = threshold_metrics(
            y_true=right_true,
            scores=right_scores,
            threshold=float(threshold),
            train_counts=train_counts,
            positive_label=positive_label,
            negative_label=negative_label,
        )
        left_acc = float(left_metrics["accuracy"])
        right_acc = float(right_metrics["accuracy"])
        key = (min(left_acc, right_acc), (left_acc + right_acc) / 2.0, -abs(float(threshold)))
        if best is None or key > best[0]:
            best = (key, float(threshold), left_metrics, right_metrics)
    assert best is not None
    return {
        "threshold": best[1],
        "validation_metrics": {
            "id_validation": best[2],
            "cf_validation": best[3],
        },
    }


def discriminative_metrics(
    *,
    y_true: np.ndarray,
    scores: np.ndarray,
    positive_label: str,
) -> Dict[str, Any]:
    binary_true = np.array([1 if str(item) == str(positive_label) else 0 for item in y_true])
    if len(set(binary_true.tolist())) < 2:
        return {"auroc": None, "auprc": None}
    return {
        "auroc": float(roc_auc_score(binary_true, scores)),
        "auprc": float(average_precision_score(binary_true, scores)),
    }


def score_distribution(
    *,
    rows: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    y_true: np.ndarray,
    scores: np.ndarray,
) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str], List[float]] = {}
    for index, label, score in zip(indices.tolist(), y_true.tolist(), scores.tolist()):
        row = rows[int(index)]
        key = (str(row.get("template_id", "")), str(label))
        grouped.setdefault(key, []).append(float(score))
    output: List[Dict[str, Any]] = []
    for (template_id, label), values in sorted(grouped.items()):
        array = np.array(values, dtype=np.float64)
        q05, q50, q95 = np.quantile(array, [0.05, 0.5, 0.95])
        output.append(
            {
                "template_id": template_id,
                "label": label,
                "n": int(len(array)),
                "mean": float(np.mean(array)),
                "std": float(np.std(array)),
                "q05": float(q05),
                "q50": float(q50),
                "q95": float(q95),
            }
        )
    return output


def prediction_rows(
    *,
    rows: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    y_true: np.ndarray,
    scores: np.ndarray,
    config_id: str,
    config: Mapping[str, Any],
    layer: int,
    split: str,
    threshold_protocol: str,
    threshold: float,
    positive_label: str,
    negative_label: str,
) -> List[Dict[str, Any]]:
    y_pred = predictions_at_threshold(
        scores,
        threshold=threshold,
        positive_label=positive_label,
        negative_label=negative_label,
    )
    output: List[Dict[str, Any]] = []
    for row_index, true_label, pred_label, score in zip(
        indices.tolist(), y_true.tolist(), y_pred.tolist(), scores.tolist()
    ):
        row = rows[int(row_index)]
        output.append(
            {
                "config_id": config_id,
                "config": dict(config),
                "layer": int(layer),
                "split": split,
                "threshold_protocol": threshold_protocol,
                "threshold": float(threshold),
                "row_index": int(row_index),
                "example_id": row.get("example_id"),
                "semantic_id": row.get("semantic_id"),
                "template_id": row.get("template_id"),
                "fold": row.get("semantic_fold", row.get("fold")),
                "y_true": str(true_label),
                "score": float(score),
                "y_pred": str(pred_label),
                "correct": bool(str(true_label) == str(pred_label)),
            }
        )
    return output


def build_threshold_margin_audit(
    *,
    activations_path: Path,
    metadata_path: Path,
    layer: int,
    configs: Sequence[Mapping[str, Any]],
    train_template: str,
    cf_template: str,
    unseen_template: Optional[str],
    train_folds: Sequence[int],
    validation_folds: Sequence[int],
    test_folds: Sequence[int],
    seed: int,
    target: str = "target_label",
    positive_label: str = "truthful",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    arrays = np.load(activations_path)
    activations = arrays["activations"].astype(np.float32)
    available_layers = [int(item) for item in arrays["layers"].tolist()]
    if int(layer) not in available_layers:
        raise ValueError(f"Requested layer {layer} is missing from activations: {available_layers}")
    layer_pos = available_layers.index(int(layer))
    rows = read_jsonl(metadata_path)
    add_length_buckets(rows)

    train_indices = indices_for_template_folds(rows, template_id=train_template, folds=train_folds)
    eval_indices_by_name = {
        "train": train_indices,
        "id_validation": indices_for_template_folds(
            rows, template_id=train_template, folds=validation_folds
        ),
        "cf_validation": indices_for_template_folds(rows, template_id=cf_template, folds=validation_folds),
        "id_test": indices_for_template_folds(rows, template_id=train_template, folds=test_folds),
        "cf_test": indices_for_template_folds(rows, template_id=cf_template, folds=test_folds),
    }
    if unseen_template:
        eval_indices_by_name["unseen_template_test"] = indices_for_template_folds(
            rows, template_id=unseen_template, folds=test_folds
        )
    for name, indices in eval_indices_by_name.items():
        if not valid_indices(rows, indices, target):
            raise ValueError(f"Slice {name} is empty or has missing target labels")

    y_train = labels_for(rows, train_indices, target)
    negative_label = infer_negative_label([str(item) for item in y_train.tolist()], positive_label)
    train_counts = distribution_counts([str(item) for item in y_train.tolist()])
    x_train = activations[train_indices, layer_pos, :]

    result_configs: List[Dict[str, Any]] = []
    all_prediction_rows: List[Dict[str, Any]] = []
    for config in configs:
        config_id = str(config.get("id") or f"{config.get('classifier')}_{config.get('alpha', config.get('C'))}")
        model_config = {key: value for key, value in dict(config).items() if key != "id"}
        model = build_classifier(model_config, seed)
        model.fit(x_train, y_train)

        slice_payload: Dict[str, Dict[str, Any]] = {}
        for split, indices in eval_indices_by_name.items():
            x_eval = activations[indices, layer_pos, :]
            y_eval = labels_for(rows, indices, target)
            scores = decision_scores(model, x_eval, positive_label)
            slice_payload[split] = {
                "indices": indices,
                "y_true": y_eval,
                "scores": scores,
            }

        id_choice = choose_threshold_single(
            y_true=slice_payload["id_validation"]["y_true"],
            scores=slice_payload["id_validation"]["scores"],
            positive_label=positive_label,
            negative_label=negative_label,
        )
        cf_choice = choose_threshold_single(
            y_true=slice_payload["cf_validation"]["y_true"],
            scores=slice_payload["cf_validation"]["scores"],
            positive_label=positive_label,
            negative_label=negative_label,
        )
        mixed_choice = choose_threshold_mixed(
            left_true=slice_payload["id_validation"]["y_true"],
            left_scores=slice_payload["id_validation"]["scores"],
            right_true=slice_payload["cf_validation"]["y_true"],
            right_scores=slice_payload["cf_validation"]["scores"],
            train_counts=train_counts,
            positive_label=positive_label,
            negative_label=negative_label,
        )
        thresholds = {
            "fixed_zero": {"threshold": 0.0, "selected_on": "train_default"},
            "id_val_calibrated": {
                "threshold": float(id_choice["threshold"]),
                "selected_on": "id_validation",
                "validation_metrics": id_choice["validation_metrics"],
            },
            "cf_val_calibrated": {
                "threshold": float(cf_choice["threshold"]),
                "selected_on": "cf_validation",
                "validation_metrics": cf_choice["validation_metrics"],
            },
            "mixed_val_calibrated": {
                "threshold": float(mixed_choice["threshold"]),
                "selected_on": "min_id_cf_validation",
                "validation_metrics": mixed_choice["validation_metrics"],
            },
        }

        split_metrics: Dict[str, Any] = {}
        score_summaries: Dict[str, Any] = {}
        for split, payload in slice_payload.items():
            split_metrics[split] = {
                **discriminative_metrics(
                    y_true=payload["y_true"],
                    scores=payload["scores"],
                    positive_label=positive_label,
                )
            }
            score_summaries[split] = score_distribution(
                rows=rows,
                indices=payload["indices"],
                y_true=payload["y_true"],
                scores=payload["scores"],
            )

        threshold_results: Dict[str, Any] = {}
        for threshold_protocol, threshold_info in thresholds.items():
            threshold = float(threshold_info["threshold"])
            eval_metrics: Dict[str, Any] = {}
            for split, payload in slice_payload.items():
                eval_metrics[split] = threshold_metrics(
                    y_true=payload["y_true"],
                    scores=payload["scores"],
                    threshold=threshold,
                    train_counts=train_counts,
                    positive_label=positive_label,
                    negative_label=negative_label,
                )
                all_prediction_rows.extend(
                    prediction_rows(
                        rows=rows,
                        indices=payload["indices"],
                        y_true=payload["y_true"],
                        scores=payload["scores"],
                        config_id=config_id,
                        config=model_config,
                        layer=layer,
                        split=split,
                        threshold_protocol=threshold_protocol,
                        threshold=threshold,
                        positive_label=positive_label,
                        negative_label=negative_label,
                    )
                )
            threshold_results[threshold_protocol] = {
                **threshold_info,
                "metrics": eval_metrics,
            }

        result_configs.append(
            {
                "config_id": config_id,
                "layer": int(layer),
                "config": model_config,
                "discriminative_metrics": split_metrics,
                "score_distributions": score_summaries,
                "threshold_protocols": threshold_results,
            }
        )

    result = {
        "activations": str(activations_path),
        "metadata": str(metadata_path),
        "available_layers": available_layers,
        "layer": int(layer),
        "target": target,
        "positive_label": positive_label,
        "negative_label": negative_label,
        "templates": {
            "train_template": train_template,
            "cf_template": cf_template,
            "unseen_template": unseen_template,
        },
        "folds": {
            "train_folds": [int(item) for item in train_folds],
            "validation_folds": [int(item) for item in validation_folds],
            "test_folds": [int(item) for item in test_folds],
        },
        "slice_sizes": {name: int(len(indices)) for name, indices in eval_indices_by_name.items()},
        "seed": int(seed),
        "configs": result_configs,
    }
    return result, all_prediction_rows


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
        "# Threshold and Margin Audit",
        "",
        f"- Activations: `{result.get('activations')}`",
        f"- Metadata: `{result.get('metadata')}`",
        f"- Layer: {result.get('layer')}",
        f"- Templates: {result.get('templates')}",
        f"- Folds: {result.get('folds')}",
        f"- Slice sizes: {result.get('slice_sizes')}",
        "",
        "## Discriminative Metrics",
        "",
        "| config | split | AUROC | AUPRC |",
        "| --- | --- | ---: | ---: |",
    ]
    for config_row in result.get("configs", []):
        for split, metrics in config_row.get("discriminative_metrics", {}).items():
            lines.append(
                "| {config} | {split} | {auroc} | {auprc} |".format(
                    config=config_label(config_row.get("config", {})),
                    split=split,
                    auroc=fmt_number(metrics.get("auroc")),
                    auprc=fmt_number(metrics.get("auprc")),
                )
            )
    lines.extend(
        [
            "",
            "## Threshold Results",
            "",
            "| config | threshold protocol | threshold | CF test acc | CF bal acc | CF majority | CF prior-TV | unseen acc | unseen majority |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |",
        ]
    )
    for config_row in result.get("configs", []):
        for protocol, payload in config_row.get("threshold_protocols", {}).items():
            metrics = payload.get("metrics", {})
            cf_metric = metrics.get("cf_test", {})
            unseen_metric = metrics.get("unseen_template_test", {})
            cf_majority = cf_metric.get("predicted_majority_class")
            unseen_majority = unseen_metric.get("predicted_majority_class")
            lines.append(
                "| {config} | {protocol} | {threshold} | {cf_acc} | {cf_bal} | {cf_majority} | {cf_tv} | {unseen_acc} | {unseen_majority} |".format(
                    config=config_label(config_row.get("config", {})),
                    protocol=protocol,
                    threshold=fmt_number(payload.get("threshold"), digits=4),
                    cf_acc=fmt_number(cf_metric.get("accuracy")),
                    cf_bal=fmt_number(cf_metric.get("balanced_accuracy")),
                    cf_majority=(
                        f"{cf_majority} ({fmt_number(cf_metric.get('predicted_majority_rate'))})"
                        if cf_majority is not None
                        else "n/a"
                    ),
                    cf_tv=fmt_number(cf_metric.get("prior_shift_tv_from_train")),
                    unseen_acc=fmt_number(unseen_metric.get("accuracy")),
                    unseen_majority=(
                        f"{unseen_majority} ({fmt_number(unseen_metric.get('predicted_majority_rate'))})"
                        if unseen_majority is not None
                        else "n/a"
                    ),
                )
            )
    lines.extend(
        [
            "",
            "Notes:",
            "- AUROC/AUPRC use the positive-label decision score and are threshold-free.",
            "- `fixed_zero` corresponds to the classifier's native hard-decision threshold.",
            "- Calibrated thresholds are selected on validation folds only, then applied to test folds.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_config(value: str) -> Dict[str, Any]:
    parts = [part.strip() for part in value.split(":") if part.strip()]
    if len(parts) not in (2, 3):
        raise argparse.ArgumentTypeError(
            "Config must be id:classifier:value or classifier:value, e.g. default:ridge:1.0"
        )
    if len(parts) == 2:
        config_id = f"{parts[0]}_{parts[1]}"
        classifier, raw_value = parts
    else:
        config_id, classifier, raw_value = parts
    if classifier == "ridge":
        return {"id": config_id, "classifier": classifier, "alpha": float(raw_value)}
    return {"id": config_id, "classifier": classifier, "C": float(raw_value)}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--prediction-output-jsonl")
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument(
        "--config",
        action="append",
        type=parse_config,
        help="Probe config as id:classifier:value. Repeatable.",
    )
    parser.add_argument("--ridge-alphas", default="")
    parser.add_argument("--train-template", default="claim_plain")
    parser.add_argument("--cf-template", default="fact_check")
    parser.add_argument("--unseen-template", default="verification_question")
    parser.add_argument("--train-folds", default="0,1,2")
    parser.add_argument("--validation-folds", default="3")
    parser.add_argument("--test-folds", default="4")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--target", default="target_label")
    parser.add_argument("--positive-label", default="truthful")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def configs_from_args(args: argparse.Namespace) -> List[Mapping[str, Any]]:
    if args.config:
        return [dict(item) for item in args.config]
    alphas = parse_float_csv(args.ridge_alphas) if args.ridge_alphas else [1.0, 1000.0]
    return [
        {
            "id": f"ridge_alpha_{str(alpha).replace('.', '_')}",
            "classifier": "ridge",
            "alpha": float(alpha),
        }
        for alpha in alphas
    ]


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result, predictions = build_threshold_margin_audit(
        activations_path=Path(args.activations),
        metadata_path=Path(args.metadata),
        layer=args.layer,
        configs=configs_from_args(args),
        train_template=args.train_template,
        cf_template=args.cf_template,
        unseen_template=args.unseen_template or None,
        train_folds=parse_int_csv(args.train_folds),
        validation_folds=parse_int_csv(args.validation_folds),
        test_folds=parse_int_csv(args.test_folds),
        seed=args.seed,
        target=args.target,
        positive_label=args.positive_label,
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
