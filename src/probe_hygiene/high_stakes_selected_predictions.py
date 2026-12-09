"""Export per-example predictions for frozen high-stakes probe configurations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from probe_hygiene.high_stakes_restricted_validated import (
    EVAL_SPLITS,
    add_worst_group_metrics,
    group_metrics,
    threshold_metrics,
)
from probe_hygiene.high_stakes_validated_selection import (
    DEFAULT_DEV_FAMILIES,
    decision_scores,
    high_stakes_split_indices,
)
from probe_hygiene.probe import (
    DEFAULT_PREDICTION_METADATA_FIELDS,
    add_length_buckets,
    labels_for,
    read_jsonl,
)
from probe_hygiene.robustness_controls import build_classifier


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


def parse_csv(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def selected_rows_by_protocol(
    selection_result: Mapping[str, Any], protocols: Sequence[str]
) -> List[Dict[str, Any]]:
    by_protocol = {
        str(row.get("selection_protocol")): dict(row)
        for row in selection_result.get("selected_rows", [])
    }
    missing = [protocol for protocol in protocols if protocol not in by_protocol]
    if missing:
        raise ValueError(f"Selection result is missing protocols: {missing}")
    return [by_protocol[protocol] for protocol in protocols]


def binary_predictions(
    scores: np.ndarray,
    *,
    threshold: float,
    positive_label: str,
    negative_label: str,
) -> np.ndarray:
    return np.asarray(
        [positive_label if float(score) >= float(threshold) else negative_label for score in scores]
    )


def export_selected_predictions(
    *,
    activations_path: Path,
    metadata_path: Path,
    selection_json: Path,
    output_jsonl: Path,
    summary_json: Path,
    protocols: Sequence[str],
    target: str = "target_label",
    positive_label: str = "high_stakes",
    negative_label: str = "low_stakes",
    dev_families: Sequence[str] = DEFAULT_DEV_FAMILIES,
    seed: int = 13,
    metadata_fields: Sequence[str] = DEFAULT_PREDICTION_METADATA_FIELDS,
) -> Dict[str, Any]:
    arrays = np.load(activations_path)
    activations = arrays["activations"].astype(np.float32)
    available_layers = [int(item) for item in arrays["layers"].tolist()]
    layer_positions = {layer: pos for pos, layer in enumerate(available_layers)}
    rows = read_jsonl(metadata_path)
    add_length_buckets(rows)
    if len(rows) != activations.shape[0]:
        raise ValueError(
            f"Metadata rows ({len(rows)}) do not match activations ({activations.shape[0]})"
        )

    with selection_json.open("r", encoding="utf-8") as handle:
        selection_result = json.load(handle)
    selected_rows = selected_rows_by_protocol(selection_result, protocols)
    indices = high_stakes_split_indices(rows, dev_families=dev_families)
    train_indices = indices["train"]
    y_train = labels_for(rows, train_indices, target)
    records: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []

    for selected in selected_rows:
        protocol = str(selected["selection_protocol"])
        layer = int(selected["layer"])
        if layer not in layer_positions:
            raise ValueError(f"Layer {layer} is missing from activation cache {available_layers}")
        layer_pos = layer_positions[layer]
        config = dict(selected["config"])
        threshold = float(selected["threshold"])
        model = build_classifier(config, seed)
        model.fit(activations[train_indices, layer_pos, :], y_train)

        split_summaries: Dict[str, Any] = {}
        for split in EVAL_SPLITS:
            eval_indices = indices.get(split, np.asarray([], dtype=np.int64))
            if len(eval_indices) == 0:
                continue
            y_true = labels_for(rows, eval_indices, target)
            scores = decision_scores(
                model,
                activations[eval_indices, layer_pos, :],
                positive_label,
            )
            y_pred = binary_predictions(
                scores,
                threshold=threshold,
                positive_label=positive_label,
                negative_label=negative_label,
            )
            metrics = threshold_metrics(
                y_true,
                scores,
                threshold=threshold,
                positive_label=positive_label,
            )
            metrics["source_family"] = group_metrics(
                rows,
                eval_indices,
                y_true,
                scores,
                threshold=threshold,
                positive_label=positive_label,
            )
            add_worst_group_metrics(metrics)
            split_summaries[split] = metrics

            for local_pos, row_index in enumerate(eval_indices.tolist()):
                metadata = rows[int(row_index)]
                record: Dict[str, Any] = {
                    "kind": "high_stakes_frozen_probe",
                    "selection_protocol": protocol,
                    "config_id": protocol,
                    "config": config,
                    "layer": layer,
                    "layer_pos": layer_pos,
                    "pooling": selected.get("pooling", "mean_prompt"),
                    "threshold_protocol": selected["threshold_protocol"],
                    "threshold": threshold,
                    "split": split,
                    "row_index": int(row_index),
                    "y_true": str(y_true[local_pos]),
                    "y_true_binary": int(str(y_true[local_pos]) == positive_label),
                    "score": float(scores[local_pos]),
                    "score_semantics": f"margin_for_{positive_label}",
                    "y_pred": str(y_pred[local_pos]),
                    "y_pred_binary": int(str(y_pred[local_pos]) == positive_label),
                    "correct": bool(str(y_pred[local_pos]) == str(y_true[local_pos])),
                    "seed": int(seed),
                }
                for field in metadata_fields:
                    if metadata.get(field) is not None:
                        record[field] = metadata[field]
                records.append(record)

        summaries.append(
            {
                "selection_protocol": protocol,
                "layer": layer,
                "layer_pos": layer_pos,
                "config": config,
                "threshold_protocol": selected["threshold_protocol"],
                "threshold": threshold,
                "metrics": split_summaries,
            }
        )

    result = {
        "protocol": "high_stakes_frozen_selected_prediction_export",
        "activations": str(activations_path),
        "metadata": str(metadata_path),
        "selection_json": str(selection_json),
        "output_jsonl": str(output_jsonl),
        "target": target,
        "positive_label": positive_label,
        "negative_label": negative_label,
        "paired_unit": "example_id",
        "dev_families": list(dev_families),
        "seed": int(seed),
        "record_count": int(len(records)),
        "selected_rows": summaries,
    }
    write_jsonl(records, output_jsonl)
    write_json(result, summary_json)
    return result


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--selection-json", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument(
        "--protocols",
        default="default_fixed_zero,robust_rank_then_calibrate",
    )
    parser.add_argument("--target", default="target_label")
    parser.add_argument("--positive-label", default="high_stakes")
    parser.add_argument("--negative-label", default="low_stakes")
    parser.add_argument("--dev-families", default=",".join(DEFAULT_DEV_FAMILIES))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--metadata-fields",
        default=",".join(DEFAULT_PREDICTION_METADATA_FIELDS),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = export_selected_predictions(
        activations_path=Path(args.activations),
        metadata_path=Path(args.metadata),
        selection_json=Path(args.selection_json),
        output_jsonl=Path(args.output_jsonl),
        summary_json=Path(args.summary_json),
        protocols=parse_csv(args.protocols),
        target=args.target,
        positive_label=args.positive_label,
        negative_label=args.negative_label,
        dev_families=parse_csv(args.dev_families),
        seed=args.seed,
        metadata_fields=parse_csv(args.metadata_fields),
    )
    print(json.dumps(result["selected_rows"], ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
