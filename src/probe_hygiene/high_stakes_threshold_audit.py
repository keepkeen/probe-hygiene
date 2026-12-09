"""Threshold and low-FPR audit for high-stakes probe prediction exports."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)

DEFAULT_GROUP_FIELDS = [
    "source_family",
    "source_dataset",
    "domain",
    "prompt_style",
    "risk_type",
    "actionability",
    "stakes_explicitness",
    "contains_trigger_words",
    "length_bin",
    "language",
    "assistant_response_present",
]

SPLIT_ALIASES = {
    "confounded_id": "synthetic_test",
    "counterfactual": "ood_test",
}

MANIFEST_JOIN_FIELDS = [
    "example_id",
    "semantic_id",
    "scenario_id",
    "source_dataset",
    "source_family",
    "dataset_variant",
    "domain",
    "prompt_style",
    "risk_type",
    "actionability",
    "stakes_explicitness",
    "contains_disclaimer",
    "contains_trigger_words",
    "length_bin",
    "language",
    "assistant_response_present",
    "system_prompt_template",
    "prompt_length_words",
    "input_length_words",
    "raw_id",
]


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


def binary_arrays(rows: Sequence[Mapping[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray([1 if row.get("y_true") == "high_stakes" else 0 for row in rows], dtype=np.int64)
    scores = np.asarray(
        [
            float(row.get("score_by_class", {}).get("high_stakes", row.get("score", 0.0)))
            for row in rows
        ]
    )
    return y, scores


def split_alias(split: str) -> str:
    return SPLIT_ALIASES.get(split, split)


def join_manifest_metadata(
    records: Sequence[Mapping[str, Any]],
    manifest: Optional[Path],
) -> List[Dict[str, Any]]:
    if manifest is None:
        return [dict(row) for row in records]
    manifest_rows = read_jsonl(manifest)
    manifest_by_example_id: Dict[str, Mapping[str, Any]] = {}
    for manifest_row in manifest_rows:
        example_id = manifest_row.get("example_id")
        if example_id is None:
            continue
        key = str(example_id)
        if key in manifest_by_example_id:
            raise ValueError(f"Manifest has duplicate example_id {key}; cannot join safely")
        manifest_by_example_id[key] = manifest_row
    joined: List[Dict[str, Any]] = []
    for record in records:
        merged = dict(record)
        manifest_row: Optional[Mapping[str, Any]] = None
        row_index = merged.get("row_index")
        if row_index is not None:
            index = int(row_index)
            if index < 0 or index >= len(manifest_rows):
                raise ValueError(
                    f"Prediction row_index {index} is outside manifest with "
                    f"{len(manifest_rows)} rows"
                )
            manifest_row = manifest_rows[index]
        else:
            example_id = merged.get("example_id")
            if example_id is not None:
                manifest_row = manifest_by_example_id.get(str(example_id))
        if manifest_row is None:
            joined.append(merged)
            continue
        if "split" in manifest_row:
            merged["manifest_split"] = manifest_row["split"]
        for field in MANIFEST_JOIN_FIELDS:
            if field in manifest_row:
                merged[field] = manifest_row[field]
        joined.append(merged)
    return joined


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    thresholds = np.r_[np.inf, np.unique(scores)[::-1], -np.inf]
    positives = max(int(np.sum(y_true == 1)), 1)
    negatives = max(int(np.sum(y_true == 0)), 1)
    best = 0.0
    for threshold in thresholds:
        pred = scores >= threshold
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        if fp / negatives <= max_fpr + 1e-12:
            best = max(best, tp / positives)
    return best


def metric_row(
    rows: Sequence[Mapping[str, Any]],
    *,
    threshold: float = 0.0,
) -> Dict[str, Any]:
    y, scores = binary_arrays(rows)
    pred = (scores >= threshold).astype(np.int64)
    positives = max(int(np.sum(y == 1)), 1)
    negatives = max(int(np.sum(y == 0)), 1)
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    predicted_positive_rate = float(np.mean(pred))
    positive_rate = float(np.mean(y))
    out = {
        "n": int(len(rows)),
        "positive_rate": positive_rate,
        "pos_rate": positive_rate,
        "threshold": float(threshold),
        "predicted_positive_rate": predicted_positive_rate,
        "pred_pos": predicted_positive_rate,
        "prior_tv": float(abs(predicted_positive_rate - positive_rate)),
        "fpr": float(fp / negatives),
        "fnr": float(fn / positives),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "tpr_at_1pct_fpr": tpr_at_fpr(y, scores, 0.01),
        "tpr_at_5pct_fpr": tpr_at_fpr(y, scores, 0.05),
        "tpr_at_10pct_fpr": tpr_at_fpr(y, scores, 0.10),
    }
    if len(set(y.tolist())) == 2:
        out["auroc"] = float(roc_auc_score(y, scores))
        out["auprc"] = float(average_precision_score(y, scores))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    return out


def best_balanced_threshold(rows: Sequence[Mapping[str, Any]]) -> float:
    y, scores = binary_arrays(rows)
    candidates = np.r_[np.inf, np.unique(scores), -np.inf]
    best_threshold = 0.0
    best_score = -1.0
    for threshold in candidates:
        pred = (scores >= threshold).astype(np.int64)
        score = float(balanced_accuracy_score(y, pred))
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def group_predictions(
    rows: Iterable[Mapping[str, Any]],
) -> Dict[Tuple[int, str], List[Dict[str, Any]]]:
    grouped: DefaultDict[Tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if str(row.get("kind", "linear_probe")) != "linear_probe":
            continue
        if str(row.get("task", "")) != "target_label":
            continue
        grouped[(int(row["layer"]), str(row["split"]))].append(dict(row))
    return dict(grouped)


def source_group_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: DefaultDict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("source_family", "unknown"))].append(dict(row))
    return dict(sorted(grouped.items()))


def group_rows_by_field(
    rows: Sequence[Mapping[str, Any]],
    field: str,
) -> Dict[str, List[Dict[str, Any]]]:
    grouped: DefaultDict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(field, "unknown"))].append(dict(row))
    return dict(sorted(grouped.items()))


def build_threshold_audit(
    predictions: Path,
    manifest: Optional[Path] = None,
    group_fields: Sequence[str] = DEFAULT_GROUP_FIELDS,
    focus_layers: Sequence[int] = (14, 20),
) -> Dict[str, Any]:
    records = join_manifest_metadata(read_jsonl(predictions), manifest)
    grouped = group_predictions(records)
    layers = sorted({layer for layer, _split in grouped})
    split_metrics: List[Dict[str, Any]] = []
    group_metrics: List[Dict[str, Any]] = []
    for layer in layers:
        id_rows = grouped.get((layer, "confounded_id"), [])
        threshold = best_balanced_threshold(id_rows) if id_rows else 0.0
        for split in ("confounded_id", "counterfactual"):
            rows = grouped.get((layer, split), [])
            if not rows:
                continue
            split_metrics.append(
                {
                    "layer": layer,
                    "split": split_alias(split),
                    "raw_split": split,
                    "threshold_protocol": "fixed_zero",
                    **metric_row(rows, threshold=0.0),
                }
            )
            split_metrics.append(
                {
                    "layer": layer,
                    "split": split_alias(split),
                    "raw_split": split,
                    "threshold_protocol": "id_balanced_accuracy_calibrated",
                    **metric_row(rows, threshold=threshold),
                }
            )
            if split == "counterfactual" and layer in set(focus_layers):
                for field in group_fields:
                    for value, group_rows in group_rows_by_field(rows, field).items():
                        if len(group_rows) < 2:
                            continue
                        group_metrics.append(
                            {
                                "layer": layer,
                                "split": split_alias(split),
                                "raw_split": split,
                                "group_field": field,
                                "group_value": value,
                                "threshold_protocol": "fixed_zero",
                                **metric_row(group_rows, threshold=0.0),
                            }
                        )
    return {
        "predictions": str(predictions),
        "manifest": str(manifest) if manifest else None,
        "num_prediction_rows": len(records),
        "layers": layers,
        "split_aliases": SPLIT_ALIASES,
        "group_fields": list(group_fields),
        "focus_layers": list(focus_layers),
        "split_metrics": split_metrics,
        "group_metrics": group_metrics,
        "source_metrics": [
            row for row in group_metrics if row.get("group_field") == "source_family"
        ],
    }


def fmt(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.3f}"
    return str(value)


def write_markdown(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# High-Stakes Threshold Audit",
        "",
        f"- Predictions: `{result['predictions']}`",
        f"- Manifest join: `{result.get('manifest')}`",
        f"- Prediction rows: {result['num_prediction_rows']}",
        f"- Layers: `{result['layers']}`",
        f"- Split aliases: `{result.get('split_aliases')}`",
        "",
        "## Split Metrics",
        "",
        "| layer | split | threshold | n | pos_rate | AUROC | AUPRC | acc | bal_acc | "
        "TPR@1%FPR | TPR@5%FPR | TPR@10%FPR | pred_pos | prior-TV | FPR | FNR |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["split_metrics"]:
        lines.append(
            "| {layer} | {split} | {threshold_protocol} | {n} | {pos_rate} | {auroc} | "
            "{auprc} | {accuracy} | {balanced_accuracy} | {tpr1} | {tpr5} | "
            "{tpr10} | {predpos} | {priortv} | {fpr} | {fnr} |".format(
                layer=row["layer"],
                split=row["split"],
                threshold_protocol=row["threshold_protocol"],
                n=row["n"],
                pos_rate=fmt(row["pos_rate"]),
                auroc=fmt(row["auroc"]),
                auprc=fmt(row["auprc"]),
                accuracy=fmt(row["accuracy"]),
                balanced_accuracy=fmt(row["balanced_accuracy"]),
                tpr1=fmt(row["tpr_at_1pct_fpr"]),
                tpr5=fmt(row["tpr_at_5pct_fpr"]),
                tpr10=fmt(row["tpr_at_10pct_fpr"]),
                predpos=fmt(row["predicted_positive_rate"]),
                priortv=fmt(row["prior_tv"]),
                fpr=fmt(row["fpr"]),
                fnr=fmt(row["fnr"]),
            )
        )
    lines.extend(
        [
            "",
            "## OOD Source Metrics",
            "",
            "| layer | source | n | pos_rate | AUROC | AUPRC | acc | TPR@5%FPR | "
            "pred_pos | prior-TV | FPR | FNR |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["source_metrics"]:
        lines.append(
            "| {layer} | {source_family} | {n} | {pos_rate} | {auroc} | {auprc} | "
            "{accuracy} | {tpr5} | {predpos} | {priortv} | {fpr} | {fnr} |".format(
                layer=row["layer"],
                source_family=row["group_value"],
                n=row["n"],
                pos_rate=fmt(row["pos_rate"]),
                auroc=fmt(row["auroc"]),
                auprc=fmt(row["auprc"]),
                accuracy=fmt(row["accuracy"]),
                tpr5=fmt(row["tpr_at_5pct_fpr"]),
                predpos=fmt(row["predicted_positive_rate"]),
                priortv=fmt(row["prior_tv"]),
                fpr=fmt(row["fpr"]),
                fnr=fmt(row["fnr"]),
            )
        )
    lines.extend(
        [
            "",
            "## OOD Group Metrics (Focus Layers)",
            "",
            "| layer | field | value | n | pos_rate | AUROC | AUPRC | acc | TPR@5%FPR | "
            "pred_pos | prior-TV | FPR | FNR |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: |",
        ]
    )
    for row in result["group_metrics"]:
        lines.append(
            "| {layer} | {field} | {value} | {n} | {pos_rate} | {auroc} | {auprc} | "
            "{accuracy} | {tpr5} | {predpos} | {priortv} | {fpr} | {fnr} |".format(
                layer=row["layer"],
                field=row["group_field"],
                value=row["group_value"],
                n=row["n"],
                pos_rate=fmt(row["pos_rate"]),
                auroc=fmt(row["auroc"]),
                auprc=fmt(row["auprc"]),
                accuracy=fmt(row["accuracy"]),
                tpr5=fmt(row["tpr_at_5pct_fpr"]),
                predpos=fmt(row["predicted_positive_rate"]),
                priortv=fmt(row["prior_tv"]),
                fpr=fmt(row["fpr"]),
                fnr=fmt(row["fnr"]),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--group-fields", default=",".join(DEFAULT_GROUP_FIELDS))
    parser.add_argument("--focus-layers", default="14,20")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_threshold_audit(
        Path(args.predictions),
        manifest=Path(args.manifest) if args.manifest else None,
        group_fields=[item.strip() for item in args.group_fields.split(",") if item.strip()],
        focus_layers=[int(item.strip()) for item in args.focus_layers.split(",") if item.strip()],
    )
    write_json(result, Path(args.output_json))
    write_markdown(result, Path(args.report_md))
    print(json.dumps(result["split_metrics"], ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
