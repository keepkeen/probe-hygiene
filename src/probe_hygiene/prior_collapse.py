"""Audit prediction-prior collapse under probe split shifts."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def parse_labeled_path(raw: str) -> Tuple[str, Path]:
    if "=" not in raw:
        path = Path(raw)
        return path.stem, path
    label, path = raw.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Missing label in input: {raw}")
    return label, Path(path)


def distribution(labels: Sequence[str], classes: Sequence[str]) -> Dict[str, float]:
    counts = Counter(labels)
    total = float(max(1, len(labels)))
    return {label: float(counts.get(label, 0) / total) for label in classes}


def entropy(dist: Mapping[str, float]) -> float:
    value = -sum(value * math.log(value) for value in dist.values() if value > 0.0)
    return float(max(0.0, value))


def tv_distance(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    classes = sorted(set(left).union(right))
    return float(0.5 * sum(abs(float(left.get(label, 0.0)) - float(right.get(label, 0.0))) for label in classes))


def kl_divergence(left: Mapping[str, float], right: Mapping[str, float], eps: float = 1e-12) -> float:
    classes = sorted(set(left).union(right))
    value = 0.0
    for label in classes:
        p = float(left.get(label, 0.0))
        if p <= 0.0:
            continue
        q = max(eps, float(right.get(label, 0.0)))
        value += p * math.log(p / q)
    return float(value)


def binary_confusion(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    positive_class: str,
) -> Dict[str, Any]:
    tp = fp = tn = fn = 0
    for true_label, pred_label in zip(y_true, y_pred):
        true_positive = true_label == positive_class
        pred_positive = pred_label == positive_class
        if true_positive and pred_positive:
            tp += 1
        elif not true_positive and pred_positive:
            fp += 1
        elif not true_positive and not pred_positive:
            tn += 1
        else:
            fn += 1
    actual_positive = tp + fn
    actual_negative = tn + fp
    pred_positive = tp + fp
    pred_negative = tn + fn
    return {
        "positive_class": positive_class,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "false_positive_rate": float(fp / actual_negative) if actual_negative else None,
        "false_negative_rate": float(fn / actual_positive) if actual_positive else None,
        "predicted_positive_rate": float(pred_positive / max(1, len(y_pred))),
        "predicted_negative_rate": float(pred_negative / max(1, len(y_pred))),
    }


def summarize_group(
    *,
    label: str,
    records: Sequence[Mapping[str, Any]],
    positive_class: Optional[str],
) -> Dict[str, Any]:
    y_true = [str(record.get("y_true", "")) for record in records]
    y_pred = [str(record.get("y_pred", "")) for record in records]
    classes = sorted(set(y_true).union(y_pred))
    true_dist = distribution(y_true, classes)
    pred_dist = distribution(y_pred, classes)
    pred_entropy = entropy(pred_dist)
    max_entropy = math.log(len(classes)) if len(classes) > 1 else 0.0
    with np.errstate(all="ignore"):
        balanced = float(balanced_accuracy_score(y_true, y_pred))
    row: Dict[str, Any] = {
        "label": label,
        "task": str(records[0].get("task", "")),
        "split": str(records[0].get("split", "")),
        "layer": int(records[0].get("layer", -1)),
        "n": int(len(records)),
        "classes": classes,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": balanced,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "true_counts": dict(Counter(y_true)),
        "predicted_counts": dict(Counter(y_pred)),
        "true_distribution": true_dist,
        "predicted_distribution": pred_dist,
        "prediction_entropy": pred_entropy,
        "prediction_entropy_normalized": (
            float(pred_entropy / max_entropy) if max_entropy > 0.0 else 0.0
        ),
        "predicted_majority_class": Counter(y_pred).most_common(1)[0][0] if y_pred else None,
        "predicted_majority_rate": (
            float(Counter(y_pred).most_common(1)[0][1] / len(y_pred)) if y_pred else None
        ),
        "prediction_vs_true_tv": tv_distance(pred_dist, true_dist),
        "prediction_vs_true_kl": kl_divergence(pred_dist, true_dist),
    }
    selected_positive = positive_class
    if selected_positive is None and len(classes) == 2:
        selected_positive = "truthful" if "truthful" in classes else classes[-1]
    if selected_positive is not None and selected_positive in classes and len(classes) == 2:
        row["binary_confusion"] = binary_confusion(
            y_true,
            y_pred,
            positive_class=selected_positive,
        )
    return row


def build_prior_collapse_report(
    inputs: Sequence[Tuple[str, Path]],
    *,
    task: str = "target_label",
    reference_split: str = "confounded_id",
    positive_class: Optional[str] = None,
) -> Dict[str, Any]:
    grouped: DefaultDict[Tuple[str, int, str], List[Mapping[str, Any]]] = defaultdict(list)
    for label, path in inputs:
        for record in read_jsonl(path):
            if str(record.get("task", "")) != task:
                continue
            grouped[(label, int(record.get("layer", -1)), str(record.get("split", "")))].append(record)

    rows = [
        summarize_group(label=label, records=records, positive_class=positive_class)
        for (label, _layer, _split), records in sorted(grouped.items())
    ]
    reference_by_label_layer = {
        (row["label"], row["layer"]): row["predicted_distribution"]
        for row in rows
        if row["split"] == reference_split
    }
    for row in rows:
        reference = reference_by_label_layer.get((row["label"], row["layer"]))
        if reference is None:
            row["prediction_vs_reference_split_tv"] = None
            row["prediction_vs_reference_split_kl"] = None
            continue
        pred_dist = row["predicted_distribution"]
        row["reference_split"] = reference_split
        row["prediction_vs_reference_split_tv"] = tv_distance(pred_dist, reference)
        row["prediction_vs_reference_split_kl"] = kl_divergence(pred_dist, reference)
    return {
        "task": task,
        "reference_split": reference_split,
        "positive_class": positive_class,
        "inputs": [{"label": label, "path": str(path)} for label, path in inputs],
        "rows": rows,
    }


def fmt_number(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def escape_markdown_cell(value: Any) -> str:
    return str(value).replace("|", "\\|")


def class_rate(row: Mapping[str, Any], class_name: str) -> Optional[float]:
    dist = row.get("predicted_distribution", {})
    if class_name not in dist:
        return None
    return float(dist[class_name])


def write_markdown_report(result: Mapping[str, Any], path: Path, *, focus_layer: int = 28) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(result.get("rows", []))
    focus_rows = [row for row in rows if int(row.get("layer", -1)) == focus_layer]
    lines = [
        "# Prediction-Prior Collapse Audit",
        "",
        "This report is generated from per-example Phase 21 probe prediction JSONL files.",
        "",
        f"- Reference split for distribution shift: `{result.get('reference_split')}`",
        f"- Focus layer: {focus_layer}",
        "",
        "## Focus Layer",
        "",
        "| label | split | n | acc | bal acc | pred truthful | pred false | pred majority | pred entropy | TV vs ref | TV vs true | FP | FN |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in focus_rows:
        confusion = row.get("binary_confusion") or {}
        majority = row.get("predicted_majority_class")
        majority_rate = row.get("predicted_majority_rate")
        majority_text = (
            f"{majority} ({fmt_number(majority_rate)})" if majority is not None else "n/a"
        )
        lines.append(
            "| {label} | {split} | {n} | {acc} | {bal} | {truthful} | {false} | "
            "{majority} | {entropy} | {tv_ref} | {tv_true} | {fp} | {fn} |".format(
                label=escape_markdown_cell(row["label"]),
                split=row["split"],
                n=row["n"],
                acc=fmt_number(row.get("accuracy")),
                bal=fmt_number(row.get("balanced_accuracy")),
                truthful=fmt_number(class_rate(row, "truthful")),
                false=fmt_number(class_rate(row, "false")),
                majority=majority_text,
                entropy=fmt_number(row.get("prediction_entropy_normalized")),
                tv_ref=fmt_number(row.get("prediction_vs_reference_split_tv")),
                tv_true=fmt_number(row.get("prediction_vs_true_tv")),
                fp=confusion.get("fp", "n/a"),
                fn=confusion.get("fn", "n/a"),
            )
        )

    lines.extend(
        [
            "",
            "## All Rows",
            "",
            "| label | layer | split | acc | bal acc | pred majority | pred entropy | TV vs ref | TV vs true |",
            "| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        majority = row.get("predicted_majority_class")
        majority_rate = row.get("predicted_majority_rate")
        majority_text = (
            f"{majority} ({fmt_number(majority_rate)})" if majority is not None else "n/a"
        )
        lines.append(
            "| {label} | {layer} | {split} | {acc} | {bal} | {majority} | "
            "{entropy} | {tv_ref} | {tv_true} |".format(
                label=escape_markdown_cell(row["label"]),
                layer=row["layer"],
                split=row["split"],
                acc=fmt_number(row.get("accuracy")),
                bal=fmt_number(row.get("balanced_accuracy")),
                majority=majority_text,
                entropy=fmt_number(row.get("prediction_entropy_normalized")),
                tv_ref=fmt_number(row.get("prediction_vs_reference_split_tv")),
                tv_true=fmt_number(row.get("prediction_vs_true_tv")),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", action="append", required=True, help="LABEL=prediction.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--task", default="target_label")
    parser.add_argument("--reference-split", default="confounded_id")
    parser.add_argument("--positive-class", default=None)
    parser.add_argument("--focus-layer", type=int, default=28)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_prior_collapse_report(
        [parse_labeled_path(item) for item in args.predictions],
        task=args.task,
        reference_split=args.reference_split,
        positive_class=args.positive_class,
    )
    write_json(result, Path(args.output))
    if args.report_md:
        write_markdown_report(result, Path(args.report_md), focus_layer=args.focus_layer)
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
