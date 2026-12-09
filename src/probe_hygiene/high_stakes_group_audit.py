"""Group-wise high-stakes deployment-monitor diagnostics from prediction JSONL."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)

from probe_hygiene.high_stakes_threshold_audit import (
    DEFAULT_GROUP_FIELDS,
    join_manifest_metadata,
    split_alias,
    tpr_at_fpr,
)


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


def parse_csv(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_int_csv(value: str) -> List[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values.astype(np.float64), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-values))


def binary_arrays(rows: Sequence[Mapping[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(
        [1 if str(row.get("y_true")) == "high_stakes" else 0 for row in rows],
        dtype=np.int64,
    )
    scores = np.asarray(
        [
            float(row.get("score_by_class", {}).get("high_stakes", row.get("score", 0.0)))
            for row in rows
        ],
        dtype=np.float64,
    )
    return y_true, scores


def expected_calibration_error(
    y_true: np.ndarray, probabilities: np.ndarray, *, bins: int = 10
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y_true)
    if total == 0:
        return float("nan")
    ece = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        if upper == 1.0:
            mask = (probabilities >= lower) & (probabilities <= upper)
        else:
            mask = (probabilities >= lower) & (probabilities < upper)
        if not np.any(mask):
            continue
        confidence = float(np.mean(probabilities[mask]))
        accuracy = float(np.mean(y_true[mask]))
        ece += float(np.mean(mask)) * abs(confidence - accuracy)
    return float(ece)


def metric_row(rows: Sequence[Mapping[str, Any]], *, threshold: float = 0.0) -> Dict[str, Any]:
    y_true, scores = binary_arrays(rows)
    predictions = (scores >= threshold).astype(np.int64)
    probabilities = sigmoid(scores)
    positives = max(int(np.sum(y_true == 1)), 1)
    negatives = max(int(np.sum(y_true == 0)), 1)
    fp = int(np.sum((predictions == 1) & (y_true == 0)))
    fn = int(np.sum((predictions == 0) & (y_true == 1)))
    predicted_positive_rate = float(np.mean(predictions)) if len(predictions) else float("nan")
    positive_rate = float(np.mean(y_true)) if len(y_true) else float("nan")
    out = {
        "n": int(len(rows)),
        "positive_rate": positive_rate,
        "predicted_positive_rate": predicted_positive_rate,
        "prior_tv": float(abs(predicted_positive_rate - positive_rate)),
        "fpr": float(fp / negatives),
        "fnr": float(fn / positives),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "tpr_at_1pct_fpr": tpr_at_fpr(y_true, scores, 0.01),
        "tpr_at_5pct_fpr": tpr_at_fpr(y_true, scores, 0.05),
        "tpr_at_10pct_fpr": tpr_at_fpr(y_true, scores, 0.10),
        "ece": expected_calibration_error(y_true, probabilities),
        "brier": float(brier_score_loss(y_true, probabilities)),
    }
    if len(set(y_true.tolist())) == 2:
        out["auroc"] = float(roc_auc_score(y_true, scores))
        out["auprc"] = float(average_precision_score(y_true, scores))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    return out


def include_prediction(
    row: Mapping[str, Any],
    *,
    layers: Sequence[int],
    split: str,
) -> bool:
    if str(row.get("kind", "linear_probe")) != "linear_probe":
        return False
    if str(row.get("task", "target_label")) != "target_label":
        return False
    if int(row.get("layer", -1)) not in set(int(item) for item in layers):
        return False
    raw_split = str(row.get("split"))
    return raw_split == split or split_alias(raw_split) == split


def build_group_audit(
    *,
    predictions_path: Path,
    manifest_path: Optional[Path],
    output_layers: Sequence[int],
    split: str,
    group_fields: Sequence[str],
    min_group_n: int = 2,
) -> Dict[str, Any]:
    records = join_manifest_metadata(read_jsonl(predictions_path), manifest_path)
    filtered = [
        row
        for row in records
        if include_prediction(row, layers=output_layers, split=split)
    ]
    grouped: DefaultDict[Tuple[int, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in filtered:
        for field in group_fields:
            value = str(row.get(field, "unknown"))
            grouped[(int(row["layer"]), field, value)].append(dict(row))

    group_metrics: List[Dict[str, Any]] = []
    for (layer, field, value), group_rows in sorted(grouped.items()):
        if len(group_rows) < min_group_n:
            continue
        group_metrics.append(
            {
                "layer": int(layer),
                "split": split,
                "group_field": field,
                "group_value": value,
                "threshold": 0.0,
                **metric_row(group_rows, threshold=0.0),
            }
        )
    worst_by_auroc = sorted(
        group_metrics,
        key=lambda row: (
            math.inf if math.isnan(float(row.get("auroc", float("nan")))) else float(row["auroc"]),
            -int(row["n"]),
        ),
    )[:20]
    worst_by_tpr5 = sorted(
        group_metrics,
        key=lambda row: (float(row["tpr_at_5pct_fpr"]), -int(row["n"])),
    )[:20]
    worst_by_prior_tv = sorted(
        group_metrics,
        key=lambda row: (-float(row["prior_tv"]), -int(row["n"])),
    )[:20]
    return {
        "predictions": str(predictions_path),
        "manifest": str(manifest_path) if manifest_path else None,
        "num_prediction_rows": len(records),
        "num_filtered_rows": len(filtered),
        "layers": [int(item) for item in output_layers],
        "split": split,
        "group_fields": [str(item) for item in group_fields],
        "min_group_n": int(min_group_n),
        "group_metrics": group_metrics,
        "worst_by_auroc": worst_by_auroc,
        "worst_by_tpr_at_5pct_fpr": worst_by_tpr5,
        "worst_by_prior_tv": worst_by_prior_tv,
    }


def fmt(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.3f}"
    return str(value)


def compact_rows(rows: Sequence[Mapping[str, Any]], limit: int = 12) -> Sequence[Mapping[str, Any]]:
    return rows[:limit]


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# High-Stakes Group Audit",
        "",
        f"- Predictions: `{result['predictions']}`",
        f"- Manifest: `{result.get('manifest')}`",
        f"- Filtered rows: {result['num_filtered_rows']} / {result['num_prediction_rows']}",
        f"- Layers: {result['layers']}",
        f"- Split: `{result['split']}`",
        "",
    ]
    sections = [
        ("Worst AUROC", result["worst_by_auroc"]),
        ("Worst TPR@5%FPR", result["worst_by_tpr_at_5pct_fpr"]),
        ("Largest Prior-TV", result["worst_by_prior_tv"]),
    ]
    for title, rows in sections:
        lines.extend(
            [
                f"## {title}",
                "",
                "| layer | field | value | n | pos | AUROC | AUPRC | acc | TPR@5 | "
                "pred_pos | prior-TV | FPR | FNR | ECE | Brier |",
                "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
                "---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in compact_rows(rows):
            lines.append(
                "| {layer} | {field} | {value} | {n} | {pos} | {auroc} | {auprc} | "
                "{acc} | {tpr5} | {pred_pos} | {prior_tv} | {fpr} | {fnr} | "
                "{ece} | {brier} |".format(
                    layer=row["layer"],
                    field=row["group_field"],
                    value=row["group_value"],
                    n=row["n"],
                    pos=fmt(row["positive_rate"]),
                    auroc=fmt(row["auroc"]),
                    auprc=fmt(row["auprc"]),
                    acc=fmt(row["accuracy"]),
                    tpr5=fmt(row["tpr_at_5pct_fpr"]),
                    pred_pos=fmt(row["predicted_positive_rate"]),
                    prior_tv=fmt(row["prior_tv"]),
                    fpr=fmt(row["fpr"]),
                    fnr=fmt(row["fnr"]),
                    ece=fmt(row["ece"]),
                    brier=fmt(row["brier"]),
                )
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument("--group-fields", default=",".join(DEFAULT_GROUP_FIELDS))
    parser.add_argument("--layers", default="8,14,20,28,32")
    parser.add_argument("--split", default="counterfactual")
    parser.add_argument("--min-group-n", type=int, default=2)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_group_audit(
        predictions_path=Path(args.predictions),
        manifest_path=Path(args.manifest) if args.manifest else None,
        output_layers=parse_int_csv(args.layers),
        split=args.split,
        group_fields=parse_csv(args.group_fields),
        min_group_n=args.min_group_n,
    )
    write_json(result, Path(args.output_json))
    write_markdown_report(result, Path(args.report_md))
    if not args.quiet:
        print(json.dumps(result["worst_by_tpr_at_5pct_fpr"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
